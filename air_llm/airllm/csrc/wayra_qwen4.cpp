// WayraLLM native decode engine for Qwen4-35B-A3B (GGUF arch "qwen4exp") with MTP speculative decoding.
//
// Dense layers run on the GPU as static per-layer ggml graphs. Routed experts stay in the mmap'd file and are
// evaluated by a small CPU kernel; a bank of frequently used experts lives in VRAM and is evaluated by the GPU at the
// same time as the CPU works on the rest. Recurrent state keeps one snapshot per token of a short batch, so a rejected
// draft only selects an older snapshot.
//
// Limits: one sequence, text only, at most 2048 positions (sparse attention selection is the identity up to there).
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include "llama.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <immintrin.h>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <tuple>
#include <unistd.h>
#include <vector>

namespace wq4 {

constexpr int64_t N = 2048, HC = 4, HCD = N * HC, LR = 256, NFF = 512, NEXP = 256, NUSE = 8;
constexpr int64_t S = 128, HK = 16, HV = 32, CONV = 8192, NTRUNK = 40, MTP = 40;
constexpr int64_t HEAD = 256, NHEAD = 16, NKV = 2, VOCAB = 248320;
constexpr int64_t TMAX = 32, SNAP = 4, PLE_HIST = 9, PLE_HEADS = 16, CTX_LIMIT = 2048;
constexpr float   EPS = 1e-6f;

using clk = std::chrono::steady_clock;
static double since(clk::time_point t) { return std::chrono::duration<double>(clk::now() - t).count(); }

[[noreturn]] static void fail(const std::string & m) { throw std::runtime_error("wayra_qwen4: " + m); }

// ---------------------------------------------------------------- files
struct File {
    gguf_context * g = nullptr;
    ggml_context * meta = nullptr;
    uint8_t * base = nullptr;
    size_t size = 0;
    int fd = -1;

    explicit File(const char * path) {
        gguf_init_params p{true, &meta};
        g = gguf_init_from_file(path, p);
        if (!g) fail(std::string("cannot read ") + path);
        fd = open(path, O_RDONLY);
        struct stat st{};
        if (fd < 0 || fstat(fd, &st)) {
            if (fd >= 0) { close(fd); fd = -1; }
            fail(std::string("cannot open ") + path);
        }
        size = st.st_size;
        void * m = mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
        if (m == MAP_FAILED) {
            close(fd);
            fd = -1;
            fail("mmap failed");
        }
        base = static_cast<uint8_t *>(m);
    }
    ~File() {
        if (base) munmap(base, size);
        if (fd >= 0) close(fd);
        if (g) gguf_free(g);
        if (meta) ggml_free(meta);
    }
    const uint8_t * data(const char * name) const {
        const int64_t id = gguf_find_tensor(g, name);
        if (id < 0) fail(std::string("missing tensor ") + name);
        const size_t off = gguf_get_data_offset(g) + gguf_get_tensor_offset(g, id);
        if (off + gguf_get_tensor_size(g, id) > size) fail(std::string("truncated tensor ") + name);
        return base + off;
    }
    void drop_span(const void * ptr, size_t nb) const {
        if (!base || nb == 0) return;
        const long raw_pg = sysconf(_SC_PAGESIZE);
        const size_t pg = raw_pg > 0 ? size_t(raw_pg) : 4096;
        const uintptr_t base_u = reinterpret_cast<uintptr_t>(base);
        const uintptr_t p_u = reinterpret_cast<uintptr_t>(ptr);
        if (p_u < base_u || p_u + nb > base_u + size) return;
        const uintptr_t a = (p_u + pg - 1) & ~uintptr_t(pg - 1);
        const uintptr_t b = (p_u + nb) & ~uintptr_t(pg - 1);
        if (b > a) {
            madvise(reinterpret_cast<void *>(a), b - a, MADV_DONTNEED);
            if (fd >= 0) posix_fadvise(fd, off_t(a - base_u), off_t(b - a), POSIX_FADV_DONTNEED);
        }
    }
    void set_random() const {
        if (base && size) madvise(base, size, MADV_RANDOM);
    }
};

// ---------------------------------------------------------------- CPU workers
class Pool {
public:
    explicit Pool(int n) : n_(std::max(1, n)) {
        for (int i = 1; i < n_; ++i) th_.emplace_back([this] { loop(); });
    }
    ~Pool() {
        stop_ = true;
        { std::lock_guard<std::mutex> l(m_); gen_.fetch_add(1); }
        cv_.notify_all();
        for (auto & t : th_) t.join();
    }
    // runs fn(i) for i in [0, n); returns when all are done
    void run(int n, const std::function<void(int)> & fn) {
        if (n <= 0) return;
        fn_ = &fn; total_ = n;
        next_.store(0, std::memory_order_relaxed);
        active_.store(n_ - 1, std::memory_order_relaxed);
        { std::lock_guard<std::mutex> l(m_); gen_.fetch_add(1, std::memory_order_release); }
        if (sleepers_.load()) cv_.notify_all();
        work();
        while (active_.load(std::memory_order_acquire)) _mm_pause();
    }
private:
    void work() {
        for (int i; (i = next_.fetch_add(1, std::memory_order_relaxed)) < total_;) (*fn_)(i);
    }
    void loop() {
        uint64_t seen = 0;
        while (true) {
            auto t0 = clk::now();
            int spins = 0;
            while (gen_.load(std::memory_order_acquire) == seen) {
                _mm_pause();
                if (++spins % 4096 == 0 && since(t0) > 0.005) {   // idle: stop burning the core
                    std::unique_lock<std::mutex> l(m_);
                    sleepers_.fetch_add(1);
                    cv_.wait(l, [&] { return gen_.load() != seen; });
                    sleepers_.fetch_sub(1);
                }
            }
            seen = gen_.load(std::memory_order_acquire);
            if (stop_) return;
            work();
            active_.fetch_sub(1, std::memory_order_release);
        }
    }
    int n_;
    std::vector<std::thread> th_;
    std::atomic<uint64_t> gen_{0};
    std::atomic<int> next_{0}, active_{0}, sleepers_{0};
    std::atomic<bool> stop_{false};
    int total_ = 0;
    const std::function<void(int)> * fn_ = nullptr;
    std::mutex m_;
    std::condition_variable cv_;
};

// one layer's experts in the mapped file
struct Bank {
    struct W { const uint8_t * p; ggml_type type; size_t row; ggml_vec_dot_t dot; } gate, up, down;
    size_t expert_bytes = 0;
};

struct Pair { int t, e; float w; };

struct Stats {
    double cpu_moe = 0, gpu_wait = 0, trunk = 0, mtp = 0, hot_upload = 0;
    int64_t steps = 0, drafted = 0, accepted = 0, pairs = 0, hot = 0, hot_swaps = 0;
};

// ---------------------------------------------------------------- engine
struct Seg { ggml_context * ctx = nullptr; ggml_cgraph * g = nullptr; };
struct Plan {                          // static graphs for one batch shape
    std::vector<Seg> main, side;
    Seg head;
    ~Plan() {
        for (auto * v : {&main, &side}) for (auto & s : *v) if (s.ctx) ggml_free(s.ctx);
        if (head.ctx) ggml_free(head.ctx);
    }
};

struct Engine {
    std::unique_ptr<File> f, fp;
    ggml_backend_t gpu = nullptr;
    ggml_context * wctx = nullptr, * sctx = nullptr, * hctx = nullptr;
    ggml_backend_buffer_t wbuf = nullptr, sbuf = nullptr, hbuf = nullptr, pinned = nullptr;
    ggml_gallocr_t galloc = nullptr;
    size_t galloc_size = 0;
    std::map<std::string, ggml_tensor *> w;
    std::unique_ptr<Pool> pool;
    Bank bank[NTRUNK + 1];
    bool recr[NTRUNK + 1]{};
    uint64_t ple_mul[3]{}, ple_off[PLE_HEADS]{}, ple_voc[PLE_HEADS]{};
    int64_t ple_eos = 0, ple_rows = 0;
    int n_ctx = 0, n_threads = 6;
    ggml_vec_dot_t unused = nullptr;

    // persistent GPU tensors
    ggml_tensor * res, * mres, * hchain, * inj, * cur_p, * sh, * moe_in, * hot_ids, * hot_w, * hot_out, * rb;
    ggml_tensor * emb, * ple, * pos, * mask, * ids_out, * logits_out;
    ggml_tensor * conv[NTRUNK + 1]{}, * ssm[NTRUNK + 1]{}, * kc[NTRUNK + 1]{}, * vc[NTRUNK + 1]{}, * ple_conv = nullptr;
    // hot bank
    ggml_tensor * hg[NTRUNK + 1]{}, * hu[NTRUNK + 1]{}, * hd[NTRUNK + 1]{};
    int16_t hot_slot[NTRUNK + 1][NEXP];
    std::vector<int> slot_exp[NTRUNK + 1];
    float hot_prior[NTRUNK + 1][NEXP]{};
    float hot_score[NTRUNK + 1][NEXP]{};
    bool hot_seeded_from_prior = false;
    int adapt_interval = 0, adapt_max_swaps = 24;
    float adapt_decay = 0.82f, adapt_min_gain = 1.5f;
    int64_t n_hot = 0, hot_bytes = 0;
    int64_t counts[NTRUNK + 1][NEXP]{};

    // host staging (pinned)
    float * h_rb, * h_moe, * h_emb, * h_ple, * h_hotw;
    int32_t * h_hotid, * h_pos, * h_ids;
    ggml_fp16_t * h_mask;

    std::map<std::tuple<int, int, int, int>, std::unique_ptr<Plan>> plans;

    std::vector<int32_t> hist;      // tokens behind n_past, for the n-gram table
    int slot = 0, valid = 1;        // state snapshot to read next, and how many are valid
    Stats st;
    std::vector<float> logits;

    // ---- load
    Engine(const char * trunk, const char * plep, const char * plugins, int ctx, int threads,
           int64_t hot_budget, const int64_t * hot_counts) : n_ctx(ctx), n_threads(threads) {
        if (ctx < 1 || ctx > CTX_LIMIT) fail("context must be 1..2048");
        ggml_backend_load_all_from_path(plugins);
        ggml_cpu_init();
        f = std::make_unique<File>(trunk);
        fp = std::make_unique<File>(plep);
        fp->set_random();
        check_meta();
        gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
        if (!gpu) fail("no GPU backend");
        pool = std::make_unique<Pool>(threads);
        load_weights();
        make_state();
        load_hot(hot_budget, hot_counts);
        galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(gpu));
        reserve();
        reset();
    }
    ~Engine() {
        if (gpu) ggml_backend_synchronize(gpu);
        plans.clear();
        if (galloc) ggml_gallocr_free(galloc);
        for (auto b : {wbuf, sbuf, hbuf, pinned}) if (b) ggml_backend_buffer_free(b);
        for (auto c : {wctx, sctx, hctx}) if (c) ggml_free(c);
        if (gpu) ggml_backend_free(gpu);
    }

    template <class T> std::vector<T> arr(const char * k) {
        const int64_t id = gguf_find_key(f->g, k);
        if (id < 0) fail(std::string("missing key ") + k);
        const auto type = gguf_get_arr_type(f->g, id);
        const size_t n = gguf_get_arr_n(f->g, id);
        const void * d = gguf_get_arr_data(f->g, id);
        std::vector<T> o(n);
        for (size_t i = 0; i < n; ++i) switch (type) {
            case GGUF_TYPE_BOOL: case GGUF_TYPE_UINT8: o[i] = static_cast<const uint8_t *>(d)[i]; break;
            case GGUF_TYPE_INT32: case GGUF_TYPE_UINT32: o[i] = static_cast<const uint32_t *>(d)[i]; break;
            case GGUF_TYPE_INT64: case GGUF_TYPE_UINT64: o[i] = static_cast<const uint64_t *>(d)[i]; break;
            default: fail(std::string("unsupported array type for ") + k);
        }
        return o;
    }
    uint32_t u32(const char * k) {
        const int64_t id = gguf_find_key(f->g, k);
        if (id < 0 || gguf_get_kv_type(f->g, id) != GGUF_TYPE_UINT32) fail(std::string("missing key ") + k);
        return gguf_get_val_u32(f->g, id);
    }
    void check_meta() {
        const int64_t a = gguf_find_key(f->g, "general.architecture");
        if (a < 0 || std::string(gguf_get_val_str(f->g, a)) != "qwen4exp") fail("expected a qwen4exp GGUF");
        const std::pair<const char *, int64_t> want[] = {
            {"qwen4exp.block_count", NTRUNK + 1}, {"qwen4exp.nextn_predict_layers", 1}, {"qwen4exp.embedding_length", N},
            {"qwen4exp.expert_count", NEXP}, {"qwen4exp.expert_used_count", NUSE},
            {"qwen4exp.expert_feed_forward_length", NFF}, {"qwen4exp.hyper_connection.count", HC},
            {"qwen4exp.hyper_connection.low_rank", LR}, {"qwen4exp.ssm.state_size", S}, {"qwen4exp.ssm.group_count", HK},
            {"qwen4exp.ssm.time_step_rank", HV}, {"qwen4exp.ssm.conv_kernel", 4}, {"qwen4exp.attention.head_count", NHEAD},
            {"qwen4exp.attention.head_count_kv", NKV}, {"qwen4exp.attention.key_length", HEAD},
            {"qwen4exp.rope.dimension_count", 64}, {"qwen4exp.attention.indexer.top_k", CTX_LIMIT},
            {"qwen4exp.ple.ngram_size", 3}, {"qwen4exp.ple.heads_per_ngram", 8}, {"qwen4exp.ple.conv_kernel", 4},
        };
        for (auto & [k, v] : want) if (u32(k) != v) fail(std::string("unsupported value for ") + k);
        auto r = arr<int64_t>("qwen4exp.attention.recurrent_layers");
        if (r.size() != NTRUNK + 1) fail("bad recurrent_layers");
        for (int i = 0; i <= NTRUNK; ++i) recr[i] = r[i];
        if (arr<int64_t>("qwen4exp.ple.layers") != std::vector<int64_t>{1}) fail("unsupported PLE layers");
        auto m = arr<uint64_t>("qwen4exp.ple.layer_multipliers"), o = arr<uint64_t>("qwen4exp.ple.head_offsets"),
             v = arr<uint64_t>("qwen4exp.ple.head_vocab_sizes");
        if (m.size() != 3 || o.size() != PLE_HEADS || v.size() != PLE_HEADS) fail("bad PLE tables");
        std::copy(m.begin(), m.end(), ple_mul); std::copy(o.begin(), o.end(), ple_off); std::copy(v.begin(), v.end(), ple_voc);
        ple_eos = u32("qwen4exp.ple.eos_token_id");
        auto * t = ggml_get_tensor(fp->meta, "per_layer_token_embd.weight");
        if (!t || t->ne[0] != 128 || t->ne[1] < int64_t(ple_off[15] + ple_voc[15])) fail("bad PLE table");
    }
    void load_weights() {
        const int n = gguf_get_n_tensors(f->g);
        wctx = ggml_init({ggml_tensor_overhead() * (n + 1), nullptr, true});
        for (int i = 0; i < n; ++i) {
            const std::string name = gguf_get_tensor_name(f->g, i);
            if (name.find("_exps.") != std::string::npos || name == "token_embd.weight" || name.find("indexer") != std::string::npos) continue;
            auto * t = ggml_dup_tensor(wctx, ggml_get_tensor(f->meta, name.c_str()));
            ggml_set_name(t, name.c_str());
            w[name] = t;
        }
        wbuf = ggml_backend_alloc_ctx_tensors(wctx, gpu);
        if (!wbuf) fail("not enough VRAM for the dense weights");
        ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for (auto & [name, t] : w) {
            const uint8_t * ptr = f->data(name.c_str());
            const size_t nb = ggml_nbytes(t);
            ggml_backend_tensor_set(t, ptr, 0, nb);
            f->drop_span(ptr, nb);
        }
        for (int i = 0; i < n; ++i) {
            const std::string name = gguf_get_tensor_name(f->g, i);
            if (name.find("indexer") != std::string::npos) {
                if (auto * it = ggml_get_tensor(f->meta, name.c_str())) {
                    f->drop_span(f->data(name.c_str()), ggml_nbytes(it));
                }
            }
        }

        auto expert = [&](const std::string & name, int64_t in) {
            auto * t = ggml_get_tensor(f->meta, name.c_str());
            if (!t || t->ne[0] != in || t->ne[2] != NEXP) fail("bad tensor " + name);
            const auto * tr = ggml_get_type_traits_cpu(t->type);
            if (!tr->vec_dot || tr->vec_dot_type != GGML_TYPE_Q8_K) fail("unsupported expert type in " + name);
            return Bank::W{f->data(name.c_str()), t->type, ggml_row_size(t->type, in), tr->vec_dot};
        };
        for (int l = 0; l <= NTRUNK; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".ffn_";
            bank[l].gate = expert(p + "gate_exps.weight", N);
            bank[l].up   = expert(p + "up_exps.weight", N);
            bank[l].down = expert(p + "down_exps.weight", NFF);
            bank[l].expert_bytes = NFF * (bank[l].gate.row + bank[l].up.row) + N * bank[l].down.row;
        }
    }
    void make_state() {
        sctx = ggml_init({ggml_tensor_overhead() * 300, nullptr, true});
        auto c = sctx;
        const auto F = GGML_TYPE_F32;
        res  = ggml_new_tensor_3d(c, F, N, HC, TMAX);
        mres = ggml_new_tensor_3d(c, F, N, HC, TMAX);
        hchain = ggml_new_tensor_3d(c, F, N, HC, 1);
        inj = ggml_new_tensor_2d(c, F, HC, TMAX);
        for (auto ** t : {&cur_p, &sh, &moe_in, &hot_out, &emb, &ple}) *t = ggml_new_tensor_2d(c, F, N, TMAX);
        hot_ids = ggml_new_tensor_2d(c, GGML_TYPE_I32, NUSE, TMAX);
        hot_w   = ggml_new_tensor_3d(c, F, 1, NUSE, TMAX);
        rb = ggml_new_tensor_2d(c, F, N + NEXP, TMAX);
        pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, TMAX);
        ids_out = ggml_new_tensor_1d(c, GGML_TYPE_I32, TMAX);
        mask = ggml_new_tensor_1d(c, GGML_TYPE_F16, pad_kv(n_ctx) * TMAX);
        logits_out = ggml_new_tensor_2d(c, F, VOCAB, SNAP);
        for (int l = 0; l <= NTRUNK; ++l) {
            if (recr[l]) {
                conv[l] = ggml_new_tensor_2d(c, F, 2 + SNAP, CONV);
                ssm[l]  = ggml_new_tensor_4d(c, F, S, S, HV, SNAP);
            } else {
                kc[l] = ggml_new_tensor_2d(c, GGML_TYPE_F16, HEAD * NKV, pad_kv(n_ctx));
                vc[l] = ggml_new_tensor_2d(c, GGML_TYPE_F16, HEAD * NKV, pad_kv(n_ctx));
            }
        }
        ple_conv = ggml_new_tensor_2d(c, F, PLE_HIST - 1 + SNAP, HCD);
        sbuf = ggml_backend_alloc_ctx_tensors(sctx, gpu);
        if (!sbuf) fail("not enough VRAM for the decode state");

        auto * hb = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(gpu));
        if (!hb) fail("no host buffer type");
        const size_t row = sizeof(float) * TMAX;
        const size_t sizes[] = {row * (N + NEXP), row * N, row * N, row * N, row * NUSE, row * NUSE, row, row,
                                sizeof(ggml_fp16_t) * size_t(pad_kv(n_ctx)) * TMAX};
        size_t total = 0;
        for (size_t s : sizes) total += (s + 255) & ~size_t(255);
        pinned = ggml_backend_buft_alloc_buffer(hb, total);
        if (!pinned) fail("cannot allocate staging memory");
        auto * p = static_cast<uint8_t *>(ggml_backend_buffer_get_base(pinned));
        void ** out[] = {(void **) &h_rb, (void **) &h_moe, (void **) &h_emb, (void **) &h_ple, (void **) &h_hotw,
                         (void **) &h_hotid, (void **) &h_pos, (void **) &h_ids, (void **) &h_mask};
        for (int i = 0; i < 9; ++i) { *out[i] = p; p += (sizes[i] + 255) & ~size_t(255); }
    }
    int64_t pad_kv(int64_t n) const { return std::min<int64_t>((n + 255) / 256 * 256, CTX_LIMIT); }

    void put_hot_slot(int l, int slot_idx, int e, bool async_copy) {
        auto put = [&](ggml_tensor * t, const Bank::W & b, int64_t rows) {
            const size_t nbytes = size_t(rows) * b.row;
            const void * src = b.p + size_t(e) * nbytes;
            const size_t dst_off = size_t(slot_idx) * nbytes;
            if (async_copy) ggml_backend_tensor_set_async(gpu, t, src, dst_off, nbytes);
            else            ggml_backend_tensor_set(t, src, dst_off, nbytes);
        };
        const int old_e = slot_exp[l][slot_idx];
        if (old_e >= 0) hot_slot[l][old_e] = -1;
        put(hg[l], bank[l].gate, NFF);
        put(hu[l], bank[l].up,   NFF);
        put(hd[l], bank[l].down, N);
        slot_exp[l][slot_idx] = e;
        hot_slot[l][e] = int16_t(slot_idx);
    }

    void load_hot(int64_t budget, const int64_t * cnt) {
        std::fill(&hot_slot[0][0], &hot_slot[0][0] + (NTRUNK + 1) * NEXP, int16_t(-1));
        std::fill(&hot_prior[0][0], &hot_prior[0][0] + (NTRUNK + 1) * NEXP, 0.0f);
        std::fill(&hot_score[0][0], &hot_score[0][0] + (NTRUNK + 1) * NEXP, 0.0f);
        if (budget <= 0) return;
        std::vector<int> pick[NTRUNK + 1];
        if (cnt) {
            hot_seeded_from_prior = true;
            struct C { double v; int l, e; };
            std::vector<C> c;
            for (int l = 0; l <= NTRUNK; ++l) {
                double lsum = 0.0;
                for (int e = 0; e < NEXP; ++e) {
                    if (cnt[l * NEXP + e] > 0) {
                        c.push_back({double(cnt[l * NEXP + e]) / bank[l].expert_bytes, l, e});
                        lsum += double(cnt[l * NEXP + e]);
                    }
                }
                if (lsum > 0.0) {
                    for (int e = 0; e < NEXP; ++e) {
                        if (cnt[l * NEXP + e] > 0) {
                            hot_prior[l][e] = float(double(cnt[l * NEXP + e]) / lsum * (NUSE * 96.0));
                        }
                    }
                }
            }
            std::sort(c.begin(), c.end(), [](const C & a, const C & b) { return a.v > b.v; });
            int64_t used = 0;
            for (auto & x : c) {
                if (used + int64_t(bank[x.l].expert_bytes) > budget) continue;
                used += bank[x.l].expert_bytes;
                pick[x.l].push_back(x.e);
            }
        } else {
            hot_seeded_from_prior = false;
            int64_t one_round = 0;
            for (int l = 0; l <= NTRUNK; ++l) one_round += int64_t(bank[l].expert_bytes);
            const int64_t base_slots = one_round > 0 ? std::min<int64_t>(NEXP, budget / one_round) : 0;
            int64_t used = 0;
            std::vector<int> counts_per_layer(NTRUNK + 1, int(base_slots));
            for (int l = 0; l <= NTRUNK; ++l) used += base_slots * int64_t(bank[l].expert_bytes);
            for (int l = 0; l <= NTRUNK; ++l) {
                if (counts_per_layer[l] < NEXP && used + int64_t(bank[l].expert_bytes) <= budget) {
                    ++counts_per_layer[l];
                    used += int64_t(bank[l].expert_bytes);
                }
                if (counts_per_layer[l] >= NUSE) {
                    pick[l].resize(counts_per_layer[l]);
                    for (int i = 0; i < counts_per_layer[l]; ++i) pick[l][i] = i;
                }
            }
        }
        hctx = ggml_init({ggml_tensor_overhead() * 3 * (NTRUNK + 1) + 1024, nullptr, true});
        for (int l = 0; l <= NTRUNK; ++l) {
            const int64_t n = pick[l].size();
            if (n < NUSE) { pick[l].clear(); continue; }
            hg[l] = ggml_new_tensor_3d(hctx, bank[l].gate.type, N, NFF, n);
            hu[l] = ggml_new_tensor_3d(hctx, bank[l].up.type,   N, NFF, n);
            hd[l] = ggml_new_tensor_3d(hctx, bank[l].down.type, NFF, N, n);
        }
        if (!ggml_get_first_tensor(hctx)) return;
        hbuf = ggml_backend_alloc_ctx_tensors(hctx, gpu);
        if (!hbuf) fail("not enough VRAM for the hot expert bank");
        ggml_backend_buffer_set_usage(hbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for (int l = 0; l <= NTRUNK; ++l) {
            slot_exp[l].assign(pick[l].size(), -1);
            for (size_t i = 0; i < pick[l].size(); ++i) {
                put_hot_slot(l, int(i), pick[l][i], false);
                ++n_hot; hot_bytes += bank[l].expert_bytes;
            }
        }
        std::copy(&hot_prior[0][0], &hot_prior[0][0] + (NTRUNK + 1) * NEXP, &hot_score[0][0]);
    }

    int refresh_hot(int max_swaps, float decay, float min_gain) {
        if (!hbuf) return 0;
        struct Swap { double gain; int l, slot, new_e; };
        std::vector<Swap> cands;
        if (max_swaps > 0) {
            for (int l = 0; l <= NTRUNK; ++l) {
                const int n_slots = int(slot_exp[l].size());
                if (!hg[l] || n_slots < NUSE) continue;
                std::vector<std::pair<float, int>> res;
                res.reserve(n_slots);
                for (int s = 0; s < n_slots; ++s) {
                    const int e = slot_exp[l][s];
                    res.emplace_back(e >= 0 ? hot_score[l][e] : -1.0f, s);
                }
                std::sort(res.begin(), res.end(), [](const auto & a, const auto & b) { return a.first < b.first; });

                std::vector<std::pair<float, int>> nonres;
                nonres.reserve(NEXP - n_slots);
                for (int e = 0; e < NEXP; ++e) {
                    if (hot_slot[l][e] < 0 && hot_score[l][e] > 0.0f) {
                        nonres.emplace_back(hot_score[l][e], e);
                    }
                }
                std::sort(nonres.begin(), nonres.end(), [](const auto & a, const auto & b) { return a.first > b.first; });

                const int lim = int(std::min(res.size(), nonres.size()));
                for (int j = 0; j < lim; ++j) {
                    const float diff = nonres[j].first - res[j].first;
                    if (diff < min_gain) break;
                    cands.push_back({double(diff) / double(bank[l].expert_bytes), l, res[j].second, nonres[j].second});
                }
            }
        }
        int swapped = 0;
        if (!cands.empty() && max_swaps > 0) {
            swapped = std::min<int>(max_swaps, int(cands.size()));
            std::partial_sort(cands.begin(), cands.begin() + swapped, cands.end(),
                              [](const Swap & a, const Swap & b) { return a.gain > b.gain; });
            auto t0 = clk::now();
            ggml_backend_synchronize(gpu);
            for (int i = 0; i < swapped; ++i) {
                put_hot_slot(cands[i].l, cands[i].slot, cands[i].new_e, true);
            }
            ggml_backend_synchronize(gpu);
            st.hot_upload += since(t0);
            st.hot_swaps += swapped;
        }
        if (decay >= 0.0f && decay < 1.0f) {
            for (int l = 0; l <= NTRUNK; ++l) {
                for (int e = 0; e < NEXP; ++e) hot_score[l][e] *= decay;
            }
        }
        return swapped;
    }

    void reset() {
        ggml_backend_synchronize(gpu);
        for (int l = 0; l <= NTRUNK; ++l) if (recr[l]) {
            ggml_backend_tensor_memset(conv[l], 0, 0, ggml_nbytes(conv[l]));
            ggml_backend_tensor_memset(ssm[l], 0, 0, ggml_nbytes(ssm[l]));
        }
        ggml_backend_tensor_memset(ple_conv, 0, 0, ggml_nbytes(ple_conv));
        hist.clear(); slot = 0; valid = 1;
    }

    // ---- graph building
    ggml_context * c = nullptr;     // context of the segment being built
    ggml_cgraph * g = nullptr;
    int T = 0;

    ggml_tensor * W(const std::string & n) { auto it = w.find(n); if (it == w.end()) fail("missing tensor " + n); return it->second; }
    ggml_tensor * B(int l, const char * n) { return W("blk." + std::to_string(l) + "." + n); }
    ggml_tensor * v2(ggml_tensor * t, int64_t n) { return ggml_view_2d(c, t, t->ne[0], n, t->nb[1], 0); }
    ggml_tensor * v3(ggml_tensor * t, int64_t n) { return ggml_view_3d(c, t, t->ne[0], t->ne[1], n, t->nb[1], t->nb[2], 0); }
    ggml_tensor * mm(ggml_tensor * a, ggml_tensor * b) { return ggml_mul_mat(c, a, b); }
    void store(ggml_tensor * src, ggml_tensor * dst) { ggml_build_forward_expand(g, ggml_cpy(c, src, dst)); }
    void begin(Seg & s) {
        s.ctx = ggml_init({ggml_tensor_overhead() * 512 + ggml_graph_overhead_custom(512, false), nullptr, true});
        s.g = ggml_new_graph_custom(s.ctx, 512, false);
        c = s.ctx; g = s.g;
    }
    void finish(Seg & s) {
        if (!ggml_gallocr_alloc_graph(galloc, s.g)) fail("graph allocation failed");
        const size_t now = ggml_gallocr_get_buffer_size(galloc, 0);
        if (galloc_size && now != galloc_size) fail("scratch buffer moved");
    }

    struct Mix { ggml_tensor * cur, * inj; };
    Mix hc_mix(ggml_tensor * x, ggml_tensor * norm, ggml_tensor * down, ggml_tensor * up, bool inject) {
        const int64_t n = x->ne[2];
        auto * xn = ggml_mul(c, ggml_rms_norm(c, x, EPS), ggml_reshape_2d(c, norm, N, HC));
        xn = ggml_reshape_2d(c, xn, HCD, n);
        auto * lo = ggml_scale(c, mm(down, xn), 1.0f / HC);
        ggml_tensor * in = nullptr;
        if (inject) {
            in = ggml_view_2d(c, lo, HC, n, lo->nb[1], LR * sizeof(float));
            lo = ggml_view_2d(c, lo, LR, n, lo->nb[1], 0);
        }
        auto * gate = mm(up, ggml_silu(c, lo));
        auto * cur = ggml_dsv4_hc_pre_gated(c, ggml_reshape_3d(c, xn, N, HC, n), ggml_reshape_3d(c, gate, N, HC, n), 1.0f / HC);
        return {cur, in};
    }
    ggml_tensor * combine(ggml_tensor * r, ggml_tensor * x, ggml_tensor * in) {
        return ggml_dsv4_hc_post(c, x, r, ggml_scale(c, ggml_sigmoid(c, in), 2.0f), nullptr);
    }
    ggml_tensor * l2(ggml_tensor * x) { return ggml_scale(c, ggml_rms_norm(c, x, EPS / S), 1.0f / std::sqrt(float(S))); }

    // [hist + T, ch] convolution input: kept columns then the new ones; stores the tail for the next SNAP rollbacks
    ggml_tensor * conv_in(ggml_tensor * st, ggml_tensor * x, int64_t h, int sl) {
        const int64_t ch = st->ne[1], cols = st->ne[0];
        auto * old = ggml_view_2d(c, st, h, ch, st->nb[1], (cols - h - sl) * sizeof(float));
        auto * in = ggml_concat(c, old, ggml_transpose(c, x), 0);
        const int64_t keep = h - 1 + std::min<int64_t>(T, SNAP);
        store(ggml_view_2d(c, in, keep, ch, in->nb[1], (h + T - keep) * sizeof(float)),
              ggml_view_2d(c, st, keep, ch, st->nb[1], (cols - keep) * sizeof(float)));
        return in;
    }
    ggml_tensor * delta(int l, ggml_tensor * cur, int sl) {
        auto * qkvz = mm(B(l, "attn_qkv_gate.weight"), cur);
        auto * qkv = ggml_view_2d(c, qkvz, CONV, T, qkvz->nb[1], 0);
        auto * z   = ggml_view_3d(c, qkvz, S, HV, T, S * sizeof(float), qkvz->nb[1], CONV * sizeof(float));
        auto * ba = mm(B(l, "ssm_beta_alpha.weight"), cur);
        auto * beta = ggml_sigmoid(c, ggml_view_4d(c, ba, 1, HV, T, 1, sizeof(float), ba->nb[1], ba->nb[1] * T, 0));
        auto * al = ggml_view_2d(c, ba, HV, T, ba->nb[1], HV * sizeof(float));
        auto * gate = ggml_mul(c, ggml_softplus(c, ggml_add(c, al, B(l, "ssm_dt.bias"))), B(l, "ssm_a"));
        gate = ggml_reshape_4d(c, gate, 1, HV, T, 1);

        auto * cv = ggml_silu(c, ggml_ssm_conv(c, conv_in(conv[l], qkv, 3, sl), B(l, "ssm_conv1d.weight")));
        const size_t fs = sizeof(float), nb1 = CONV * fs;
        auto * q = l2(ggml_view_4d(c, cv, S, HK, T, 1, S * fs, nb1, nb1 * T, 0));
        auto * k = l2(ggml_view_4d(c, cv, S, HK, T, 1, S * fs, nb1, nb1 * T, S * HK * fs));
        auto * v = ggml_view_4d(c, cv, S, HV, T, 1, S * fs, nb1, nb1 * T, 2 * S * HK * fs);

        const int64_t K = T <= SNAP ? T : 1;
        auto * s0 = ggml_view_4d(c, ssm[l], S, S, HV, 1, ssm[l]->nb[1], ssm[l]->nb[2], ssm[l]->nb[3], sl * ssm[l]->nb[3]);
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
        auto * r = ggml_gated_delta_net(c, q, k, v, gate, beta, s0, K);
#pragma GCC diagnostic pop
        auto * y = ggml_view_3d(c, r, S, HV, T, S * fs, S * HV * fs, 0);
        store(ggml_view_1d(c, r, S * S * HV * K, S * HV * T * fs), ggml_view_1d(c, ssm[l], S * S * HV * K, 0));
        y = ggml_mul(c, ggml_mul(c, ggml_rms_norm(c, y, EPS), B(l, "ssm_norm.weight")), ggml_sigmoid(c, z));
        return mm(B(l, "ssm_out.weight"), ggml_reshape_2d(c, y, S * HV, T));
    }
    ggml_tensor * attention(int l, ggml_tensor * cur, int64_t nkv) {
        auto * qf = mm(B(l, "attn_q.weight"), cur);
        const size_t fs = sizeof(float);
        auto * q = ggml_view_3d(c, qf, HEAD, NHEAD, T, 2 * HEAD * fs, qf->nb[1], 0);
        auto * gt = ggml_cont_2d(c, ggml_view_3d(c, qf, HEAD, NHEAD, T, 2 * HEAD * fs, qf->nb[1], HEAD * fs), HEAD * NHEAD, T);
        auto * k = ggml_reshape_3d(c, mm(B(l, "attn_k.weight"), cur), HEAD, NKV, T);
        auto * v = mm(B(l, "attn_v.weight"), cur);
        auto * p = ggml_view_1d(c, pos, T, 0);
        auto rope = [&](ggml_tensor * x) {
            return ggml_rope_ext(c, x, p, nullptr, 64, GGML_ROPE_TYPE_NEOX, 0, 1e7f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        };
        q = rope(ggml_mul(c, ggml_rms_norm(c, q, EPS), B(l, "attn_q_norm.weight")));
        k = rope(ggml_mul(c, ggml_rms_norm(c, k, EPS), B(l, "attn_k_norm.weight")));
        ggml_build_forward_expand(g, ggml_set_rows(c, kc[l], ggml_reshape_2d(c, k, HEAD * NKV, T), p));
        ggml_build_forward_expand(g, ggml_set_rows(c, vc[l], v, p));
        auto kv = [&](ggml_tensor * t) {
            const size_t e = ggml_type_size(t->type);
            return ggml_permute(c, ggml_view_3d(c, t, HEAD, NKV, nkv, HEAD * e, t->nb[1], 0), 0, 2, 1, 3);
        };
        auto * m = ggml_view_2d(c, mask, nkv, T, nkv * sizeof(ggml_fp16_t), 0);
        auto * y = ggml_flash_attn_ext(c, ggml_permute(c, q, 0, 2, 1, 3), kv(kc[l]), kv(vc[l]), m, 1.0f / 16, 0.0f, 0.0f);
        if (!ggml_backend_supports_op(gpu, y)) fail("flash attention is not supported by the GPU backend");
        y = ggml_mul(c, ggml_reshape_2d(c, y, HEAD * NHEAD, T), ggml_sigmoid(c, gt));
        return mm(B(l, "attn_output.weight"), y);
    }
    ggml_tensor * build_ple(ggml_tensor * h, int sl) {
        auto gn = [&](ggml_tensor * x, const char * n) {
            return ggml_mul(c, ggml_rms_norm(c, ggml_reshape_3d(c, x, N, HC, T), EPS), ggml_reshape_2d(c, B(1, n), N, HC));
        };
        auto * e = v2(ple, T);
        auto * key = gn(mm(B(1, "ple_key.weight"), e), "ple_norm_key.weight");
        auto * val = mm(B(1, "ple_value.weight"), e);
        auto * s = ggml_scale(c, ggml_sum_rows(c, ggml_mul(c, key, gn(h, "ple_norm_query.weight"))), 1.0f / std::sqrt(float(N)));
        auto * mag = ggml_sqrt(c, ggml_clamp(c, ggml_abs(c, s), 1e-6f, INFINITY));
        auto * gate = ggml_sigmoid(c, ggml_mul(c, ggml_sgn(c, s), mag));
        auto * gated = ggml_mul(c, ggml_repeat_4d(c, ggml_reshape_3d(c, val, N, 1, T), N, HC, T, 1), gate);
        auto * nm = ggml_reshape_2d(c, gn(gated, "ple_norm_conv.weight"), HCD, T);
        auto * in = conv_in(ple_conv, nm, PLE_HIST, sl);
        auto * y = ggml_conv_2d_dw_direct(c, ggml_reshape_4d(c, B(1, "ple_conv1d.weight"), 4, 1, 1, HCD),
                                          ggml_reshape_4d(c, in, in->ne[0], 1, HCD, 1), 1, 1, 0, 0, 3, 1);
        y = ggml_silu(c, ggml_cont(c, ggml_transpose(c, ggml_reshape_2d(c, y, T, HCD))));
        return ggml_add(c, h, ggml_add(c, gated, ggml_reshape_3d(c, y, N, HC, T)));
    }
    ggml_tensor * moe_sum(int l) {                   // CPU part + GPU part + shared expert of layer l
        auto * m = ggml_add(c, v2(moe_in, T), v2(sh, T));
        return hg[l] ? ggml_add(c, m, v2(hot_out, T)) : m;
    }
    void layer_body(int l, ggml_tensor * r, ggml_tensor * store_res, int64_t nkv, int sl) {
        auto a = hc_mix(r, B(l, "hc_attn_norm.weight"), B(l, "hc_attn_down_inject.weight"), B(l, "hc_attn_up.weight"), true);
        r = combine(r, recr[l] ? delta(l, a.cur, sl) : attention(l, a.cur, nkv), a.inj);
        auto m = hc_mix(r, B(l, "hc_ffn_norm.weight"), B(l, "hc_ffn_down_inject.weight"), B(l, "hc_ffn_up.weight"), true);
        store(ggml_concat(c, m.cur, mm(B(l, "ffn_gate_inp.weight"), m.cur), 0), v2(rb, T));
        store(m.cur, v2(cur_p, T));
        store(m.inj, v2(inj, T));
        store(r, v3(store_res, T));
    }
    void build_side(Seg & s, int l) {                // runs on the GPU while the CPU evaluates its experts
        begin(s);
        auto * x = v2(cur_p, T);
        auto * y = mm(B(l, "ffn_down_shexp.weight"), ggml_mul(c, ggml_silu(c, mm(B(l, "ffn_gate_shexp.weight"), x)),
                                                                mm(B(l, "ffn_up_shexp.weight"), x)));
        auto * gi = ggml_reshape_2d(c, B(l, "ffn_gate_inp_shexp.weight"), N, 1);
        store(ggml_mul(c, y, ggml_sigmoid(c, mm(gi, x))), v2(sh, T));
        if (hg[l]) {
            auto * ids = v2(hot_ids, T);
            auto * x3 = ggml_reshape_3d(c, x, N, 1, T);
            auto * act = ggml_mul(c, ggml_mul_mat_id(c, hu[l], x3, ids), ggml_silu(c, ggml_mul_mat_id(c, hg[l], x3, ids)));
            auto * e = ggml_mul(c, ggml_mul_mat_id(c, hd[l], act, ids), v3(hot_w, T));
            ggml_tensor * o = nullptr;
            for (int i = 0; i < NUSE; ++i) {
                auto * v = ggml_view_2d(c, e, N, T, e->nb[2], i * e->nb[1]);
                o = o ? ggml_add(c, o, v) : v;
            }
            store(o, v2(hot_out, T));
        }
        finish(s);
    }
    void build_head(Seg & s, int l, ggml_tensor * rstore, const std::string & p, int rows, bool chain) {
        begin(s);
        auto * r = combine(v3(rstore, T), moe_sum(l), v2(inj, T));
        store(r, v3(rstore, T));
        if (rows) {
            auto * last = ggml_view_3d(c, r, N, HC, rows, r->nb[1], r->nb[2], (T - rows) * r->nb[2]);
            if (chain) store(ggml_view_3d(c, r, N, HC, 1, r->nb[1], r->nb[2], (T - 1) * r->nb[2]), hchain);
            auto * lg = mm(W("output.weight"), hc_mix(last, W(p + "norm.weight"), W(p + "down.weight"), W(p + "up.weight"), false).cur);
            store(ggml_argmax(c, lg), ggml_view_1d(c, ids_out, rows, 0));
            if (rows <= SNAP) store(lg, v2(logits_out, rows));
        }
        finish(s);
    }
    // kind: 0 trunk, 1 MTP on trunk residuals, 2 MTP on its own last residual, 3 MTP on a zero residual
    Plan & plan(int kind, int n, int sl, int64_t nkv, int rows) {
        auto key = std::make_tuple(kind * 64 + n, sl, int(nkv), rows);
        auto it = plans.find(key);
        if (it != plans.end()) return *it->second;
        auto p = std::make_unique<Plan>();
        T = n;
        if (kind == 0) {
            p->main.resize(NTRUNK); p->side.resize(NTRUNK);
            for (int l = 0; l < NTRUNK; ++l) {
                begin(p->main[l]);
                ggml_tensor * r;
                if (l == 0) r = ggml_repeat_4d(c, ggml_reshape_3d(c, v2(emb, T), N, 1, T), N, HC, T, 1);
                else        r = combine(v3(res, T), moe_sum(l - 1), v2(inj, T));
                if (l == 1) r = build_ple(r, sl);
                layer_body(l, r, res, nkv, sl);
                finish(p->main[l]);
                build_side(p->side[l], l);
            }
            build_head(p->head, NTRUNK - 1, res, "output_hc_", rows, false);
        } else {
            p->main.resize(1); p->side.resize(1);
            begin(p->main[0]);
            auto * h = kind == 1 ? v3(res, T) : hchain;
            auto * hn = ggml_mul(c, ggml_rms_norm(c, ggml_reshape_2d(c, h, HCD, T), EPS), B(MTP, "nextn.hnorm.weight"));
            auto * en = ggml_mul(c, ggml_rms_norm(c, v2(emb, T), EPS), B(MTP, "nextn.enorm.weight"));
            en = ggml_repeat_4d(c, ggml_reshape_3d(c, en, N, 1, T), N, HC, T, 1);
            auto * eh = ggml_concat(c, en, ggml_reshape_3d(c, hn, N, HC, T), 0);
            auto * r = mm(B(MTP, "nextn.eh_proj.weight"), ggml_reshape_2d(c, eh, 2 * N, HC * T));
            layer_body(MTP, ggml_reshape_3d(c, r, N, HC, T), mres, nkv, 0);
            finish(p->main[0]);
            build_side(p->side[0], MTP);
            build_head(p->head, MTP, mres, "blk.40.nextn.hc_head_", rows, rows > 0);
        }
        return *(plans[key] = std::move(p));
    }
    void reserve() {           // size the shared scratch buffer for the largest shape before any static graph exists
        plan(0, TMAX, 0, pad_kv(n_ctx), 1);
        plan(0, SNAP, 0, pad_kv(n_ctx), SNAP);
        plan(1, TMAX, 0, pad_kv(n_ctx), 1);
        galloc_size = ggml_gallocr_get_buffer_size(galloc, 0);
        plans.clear();         // pointers may predate the last growth
    }

    // ---- execution
    void go(Seg & s) {
        if (ggml_backend_graph_compute_async(gpu, s.g) != GGML_STATUS_SUCCESS) fail("GPU graph failed");
    }
    void up(ggml_tensor * t, const void * d, size_t n) { ggml_backend_tensor_set_async(gpu, t, d, 0, n); }

    // evaluates the listed (token, expert) pairs; out is [N, n_tok]
    void cpu_experts(const Bank & b, const std::vector<Pair> & ps, const float * x, size_t stride, int n_tok, float * out) {
        static const auto q8k = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float;
        const size_t qx = ggml_row_size(GGML_TYPE_Q8_K, N), qa = ggml_row_size(GGML_TYPE_Q8_K, NFF);
        const int np = ps.size();
        thread_local std::vector<uint8_t> xq, aq;
        thread_local std::vector<float> act;
        xq.resize(qx * n_tok); aq.resize(qa * np); act.resize(NFF * np);
        uint8_t * xqp = xq.data(), * aqp = aq.data(); float * ap = act.data();
        if (np) for (int t = 0; t < n_tok; ++t) q8k(reinterpret_cast<const float *>(reinterpret_cast<const uint8_t *>(x) + t * stride), xqp + t * qx, N);

        constexpr int C1 = 64, C2 = 64;
        const int per = NFF / C1;
        pool->run(np * per, [&](int i) {
            const Pair & p = ps[i / per];
            const int r0 = (i % per) * C1;
            const uint8_t * g0 = b.gate.p + size_t(p.e) * NFF * b.gate.row, * u0 = b.up.p + size_t(p.e) * NFF * b.up.row;
            float * a = ap + size_t(i / per) * NFF;
            for (int r = r0; r < r0 + C1; ++r) {
                float gv, uv;
                b.gate.dot(N, &gv, 0, g0 + r * b.gate.row, 0, xqp + p.t * qx, 0, 1);
                b.up.dot(N, &uv, 0, u0 + r * b.up.row, 0, xqp + p.t * qx, 0, 1);
                a[r] = gv / (1.0f + std::exp(-gv)) * uv;
            }
        });
        for (int i = 0; i < np; ++i) q8k(ap + size_t(i) * NFF, aqp + i * qa, NFF);
        memset(out, 0, sizeof(float) * N * n_tok);
        if (!np) return;
        pool->run(N / C2, [&](int i) {
            for (int j = 0; j < np; ++j) {
                const Pair & p = ps[j];
                const uint8_t * d0 = b.down.p + size_t(p.e) * N * b.down.row;
                float * o = out + size_t(p.t) * N;
                for (int r = i * C2; r < (i + 1) * C2; ++r) {
                    float v;
                    b.down.dot(NFF, &v, 0, d0 + r * b.down.row, 0, aqp + j * qa, 0, 1);
                    o[r] += p.w * v;
                }
            }
        });
    }
    void run_layer(Plan & p, int i, int l, int n) {
        go(p.main[i]);
        const size_t stride = (N + NEXP) * sizeof(float);
        ggml_backend_tensor_get_async(gpu, rb, h_rb, 0, stride * n);
        auto t0 = clk::now();
        ggml_backend_synchronize(gpu);
        st.gpu_wait += since(t0);

        std::vector<Pair> miss;
        for (int t = 0; t < n; ++t) {
            const float * lg = h_rb + t * (N + NEXP) + N;
            int id[NEXP];
            for (int e = 0; e < NEXP; ++e) id[e] = e;
            std::partial_sort(id, id + NUSE, id + NEXP, [&](int a, int b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); });
            float wt[NUSE], sum = 0;
            for (int k = 0; k < NUSE; ++k) sum += wt[k] = std::exp(lg[id[k]] - lg[id[0]]);
            if (!std::isfinite(sum)) fail("nonfinite router output in layer " + std::to_string(l));
            for (int k = 0; k < NUSE; ++k) {
                const int hs = hot_slot[l][id[k]];
                ++counts[l][id[k]]; hot_score[l][id[k]] += 1.0f; ++st.pairs; st.hot += hs >= 0;
                h_hotid[t * NUSE + k] = std::max(hs, 0);
                h_hotw[t * NUSE + k] = hs >= 0 ? wt[k] / sum : 0.0f;
                if (hs < 0) miss.push_back({t, id[k], wt[k] / sum});
            }
        }
        if (hg[l]) {
            up(hot_ids, h_hotid, sizeof(int32_t) * NUSE * n);
            up(hot_w, h_hotw, sizeof(float) * NUSE * n);
        }
        go(p.side[i]);
        t0 = clk::now();
        cpu_experts(bank[l], miss, h_rb, stride, n, h_moe);
        st.cpu_moe += since(t0);
        up(moe_in, h_moe, sizeof(float) * N * n);
    }
    void positions(int p0, int n, int64_t nkv) {
        const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f), inf = ggml_fp32_to_fp16(-INFINITY);
        for (int t = 0; t < n; ++t) {
            h_pos[t] = p0 + t;
            for (int64_t k = 0; k < nkv; ++k) h_mask[t * nkv + k] = k <= p0 + t ? zero : inf;
        }
        up(pos, h_pos, sizeof(int32_t) * n);
        up(mask, h_mask, sizeof(ggml_fp16_t) * nkv * n);
    }
    void embed(const int32_t * tok, int n) {
        auto * t = ggml_get_tensor(f->meta, "token_embd.weight");
        const auto to = ggml_get_type_traits(t->type)->to_float;
        const uint8_t * d = f->data("token_embd.weight");
        const size_t row = ggml_row_size(t->type, N);
        for (int i = 0; i < n; ++i) {
            if (tok[i] < 0 || tok[i] >= VOCAB) fail("token id out of range");
            to(d + tok[i] * row, h_emb + i * N, N);
        }
        up(emb, h_emb, sizeof(float) * N * n);
    }
    void embed_ple(int p0, int n) {
        auto * t = ggml_get_tensor(fp->meta, "per_layer_token_embd.weight");
        const auto to = ggml_get_type_traits(t->type)->to_float;
        const uint8_t * d = fp->data("per_layer_token_embd.weight");
        const size_t row = ggml_row_size(t->type, 128);
        for (int i = 0; i < n; ++i) {
            const int p = p0 + i;
            uint64_t x[3] = {uint64_t(hist[p]), uint64_t(ple_eos), uint64_t(ple_eos)};
            for (int s = 1; s < 3 && p - s >= 0 && hist[p - s] != ple_eos; ++s) x[s] = hist[p - s];
            uint64_t mix = x[0] * ple_mul[0];
            for (int gram = 1; gram < 3; ++gram) {
                mix ^= x[gram] * ple_mul[gram];
                for (int h = (gram - 1) * 8; h < gram * 8; ++h)
                    to(d + (mix % ple_voc[h] + ple_off[h]) * row, h_ple + i * N + h * 128, 128);
            }
        }
        up(ple, h_ple, sizeof(float) * N * n);
    }
    void finish_head(Plan & p, int rows, int32_t * ids, bool want_logits) {
        go(p.head);
        if (rows) ggml_backend_tensor_get_async(gpu, ids_out, h_ids, 0, sizeof(int32_t) * rows);
        auto t0 = clk::now();
        ggml_backend_synchronize(gpu);
        st.gpu_wait += since(t0);
        if (rows && ids) std::copy(h_ids, h_ids + rows, ids);
        if (want_logits) {
            logits.resize(VOCAB * rows);
            ggml_backend_tensor_get(logits_out, logits.data(), 0, logits.size() * sizeof(float));
        }
    }
    // runs n tokens through the trunk; returns the greedy ids of the last `rows` positions
    void decode(const int32_t * tok, int n, int rows, int32_t * ids, bool want_logits = false) {
        const int p0 = hist.size();
        if (n < 1 || n > TMAX || rows < 0 || rows > n || rows > SNAP) fail("bad batch");
        if (p0 + n > n_ctx) fail("context is full");
        auto t0 = clk::now();
        const int64_t nkv = pad_kv(p0 + n);
        auto & p = plan(0, n, slot, nkv, rows);
        hist.insert(hist.end(), tok, tok + n);
        embed(tok, n); embed_ple(p0, n); positions(p0, n, nkv);
        for (int l = 0; l < NTRUNK; ++l) run_layer(p, l, l, n);
        finish_head(p, rows, ids, want_logits);
        slot = 0; valid = std::min<int>(n, SNAP);
        if (n > SNAP) valid = 1;
        st.trunk += since(t0);
        prune();
    }
    void rollback(int n) {
        if (n < 0 || slot + n >= valid + (n == 0)) fail("rollback beyond the kept snapshots");
        slot += n;
        hist.resize(hist.size() - n);
    }
    // MTP block: tokens at positions p0.., each paired with the residual of the previous position
    int32_t mtp(int kind, const int32_t * tok, int n, int p0, bool head) {
        auto t0 = clk::now();
        const int64_t nkv = pad_kv(p0 + n);
        auto & p = plan(kind == 3 ? 2 : kind, n, 0, nkv, head);
        if (kind == 3) ggml_backend_tensor_memset(hchain, 0, 0, ggml_nbytes(hchain));
        embed(tok, n); positions(p0, n, nkv);
        run_layer(p, 0, MTP, n);
        int32_t id = -1;
        finish_head(p, head, &id, false);
        st.mtp += since(t0);
        return id;
    }
    void prune() {              // prefill shapes are built on demand and not kept
        for (auto it = plans.begin(); it != plans.end();)
            it = (std::get<0>(it->first) % 64) > SNAP ? plans.erase(it) : std::next(it);
    }

    using TokenCb = int (*)(int32_t tok, void * arg);

    int generate(const int32_t * prompt, int n, int max_new, int n_draft, const int32_t * eos, int n_eos,
                 int32_t * out, double * t_prefill, double * t_decode, TokenCb cb = nullptr, void * cb_arg = nullptr) {
        if (n < 1 || max_new < 1 || n_draft < 0 || n_draft >= SNAP) fail("bad generation arguments");
        if (n + max_new + n_draft > n_ctx) fail("generation would exceed the context");
        reset(); st = Stats{};
        if (adapt_interval > 0 && hbuf) {
            std::copy(&hot_prior[0][0], &hot_prior[0][0] + (NTRUNK + 1) * NEXP, &hot_score[0][0]);
            for (int l = 0; l <= NTRUNK; ++l) {
                for (int e : slot_exp[l]) if (e >= 0) hot_score[l][e] = std::max(hot_score[l][e], 0.5f);
            }
        }
        auto is_eos = [&](int32_t t) { return std::find(eos, eos + n_eos, t) != eos + n_eos; };
        auto t0 = clk::now();
        int32_t next = -1, draft = -1;
        if (n_draft) mtp(3, prompt, 1, 0, false);
        for (int p = 0; p < n; p += TMAX) {
            const int k = std::min<int>(TMAX, n - p);
            const bool last = p + k == n;
            decode(prompt + p, k, last, &next);
            if (n_draft) {
                std::vector<int32_t> nt(prompt + p + 1, prompt + p + k + !last);
                if (last) nt.push_back(next);
                draft = mtp(1, nt.data(), k, p + 1, last);
                prune();
            }
        }
        if (adapt_interval > 0 && hbuf && !hot_seeded_from_prior) {
            refresh_hot(std::max(adapt_max_swaps * 4, 96), adapt_decay, 0.9f);
        }
        *t_prefill = since(t0);
        int made = 0;
        out[made++] = next;
        t0 = clk::now();
        st = Stats{};
        if (cb && cb(next, cb_arg) != 0) {
            *t_decode = since(t0);
            return made;
        }
        while (made < max_new && !is_eos(out[made - 1])) {
            if (adapt_interval > 0 && hbuf && st.steps > 0 && (st.steps % adapt_interval == 0)) {
                refresh_hot(adapt_max_swaps, adapt_decay, adapt_min_gain);
            }
            ++st.steps;
            if (!n_draft) {
                decode(&out[made - 1], 1, 1, &next);
                out[made++] = next;
                if (cb && cb(next, cb_arg) != 0) break;
                continue;
            }
            const int p0 = hist.size();
            int32_t b[SNAP] = {out[made - 1], draft}, y[SNAP];
            for (int d = 1; d < n_draft; ++d) b[d + 1] = mtp(2, &b[d], 1, p0 + 1 + d - 1 + 0, true);
            decode(b, n_draft + 1, n_draft + 1, y);
            int m = 0;
            while (m < n_draft && b[m + 1] == y[m]) ++m;
            st.drafted += n_draft; st.accepted += m;
            rollback(n_draft - m);
            bool stop = false;
            for (int i = 0; i <= m && !stop; ++i) {
                out[made++] = y[i];
                const bool aborted = cb && cb(y[i], cb_arg) != 0;
                stop = aborted || made >= max_new || is_eos(y[i]);
            }
            if (stop) break;
            draft = mtp(1, y, m + 1, p0 + 1, true);
        }
        *t_decode = since(t0);
        return made;
    }
};

struct VocabOnly {
    llama_model * model = nullptr;
    const llama_vocab * vocab = nullptr;

    explicit VocabOnly(const char * path) {
        static std::once_flag log_once;
        std::call_once(log_once, [] {
            llama_log_set([](enum ggml_log_level level, const char * text, void *) {
                if (level == GGML_LOG_LEVEL_ERROR) std::fputs(text, stderr);
            }, nullptr);
        });
        auto mp = llama_model_default_params();
        mp.vocab_only = true;
        mp.n_gpu_layers = 0;
        const char * paths[1] = {path};
        model = llama_model_load_from_splits(paths, 1, mp);
        if (!model) model = llama_model_load_from_file(path, mp);
        if (!model) fail(std::string("cannot load vocab from ") + path);
        vocab = llama_model_get_vocab(model);
        if (!vocab) {
            llama_model_free(model);
            fail("missing vocab in GGUF");
        }
    }
    ~VocabOnly() {
        if (model) llama_model_free(model);
    }
};

} // namespace wq4

static thread_local std::string g_err;
#define GUARD(bad, ...) try { __VA_ARGS__ } catch (const std::exception & e) { g_err = e.what(); return bad; }

extern "C" {
const char * wq4_error() { return g_err.c_str(); }
void * wq4_open(const char * trunk, const char * ple, const char * plugins, int n_ctx, int n_threads, int64_t hot_bytes, const int64_t * counts) {
    GUARD(nullptr, return new wq4::Engine(trunk, ple, plugins, n_ctx, n_threads, hot_bytes, counts);)
}
void wq4_close(void * h) { delete static_cast<wq4::Engine *>(h); }
int wq4_reset(void * h) { GUARD(1, static_cast<wq4::Engine *>(h)->reset(); return 0;) }
int wq4_decode(void * h, const int32_t * tok, int n, int rows, int32_t * ids, float * logits) {
    GUARD(1,
        auto * e = static_cast<wq4::Engine *>(h);
        e->decode(tok, n, rows, ids, logits != nullptr);
        if (logits) std::copy(e->logits.begin(), e->logits.end(), logits);
        return 0;)
}
int wq4_rollback(void * h, int n) { GUARD(1, static_cast<wq4::Engine *>(h)->rollback(n); return 0;) }
int wq4_generate_cb(void * h, const int32_t * prompt, int n, int max_new, int n_draft, const int32_t * eos, int n_eos,
                    int32_t * out, double * stats, wq4::Engine::TokenCb cb, void * cb_arg) {
    GUARD(-1,
        auto * e = static_cast<wq4::Engine *>(h);
        const int made = e->generate(prompt, n, max_new, n_draft, eos, n_eos, out, &stats[0], &stats[1], cb, cb_arg);
        const auto & s = e->st;
        const double v[] = {double(s.steps), double(s.drafted), double(s.accepted), s.trunk, s.mtp, s.cpu_moe, s.gpu_wait,
                            double(s.pairs), double(s.hot), double(e->n_hot), double(e->hot_bytes),
                            double(s.hot_swaps), s.hot_upload};
        std::copy(std::begin(v), std::end(v), stats + 2);
        return made;)
}
int wq4_generate(void * h, const int32_t * prompt, int n, int max_new, int n_draft, const int32_t * eos, int n_eos,
                 int32_t * out, double * stats) {
    return wq4_generate_cb(h, prompt, n, max_new, n_draft, eos, n_eos, out, stats, nullptr, nullptr);
}
int wq4_set_hot_adapt(void * h, int interval, int max_swaps, float decay, float min_gain) {
    GUARD(1,
        if (interval < 0 || max_swaps < 0 || !(decay >= 0.0f && decay <= 1.0f) || min_gain < 0.0f) {
            wq4::fail("invalid hot adaptation parameters");
        }
        auto * e = static_cast<wq4::Engine *>(h);
        e->adapt_interval = interval;
        e->adapt_max_swaps = max_swaps;
        e->adapt_decay = decay;
        e->adapt_min_gain = min_gain;
        return 0;)
}
int wq4_refresh_hot(void * h, int max_swaps, float decay, float min_gain) {
    GUARD(-1, return static_cast<wq4::Engine *>(h)->refresh_hot(max_swaps, decay, min_gain);)
}
void wq4_counts(void * h, int64_t * out) {
    auto * e = static_cast<wq4::Engine *>(h);
    std::copy(&e->counts[0][0], &e->counts[0][0] + (wq4::NTRUNK + 1) * wq4::NEXP, out);
}

void * wq4_vocab_open(const char * path) {
    GUARD(nullptr, return new wq4::VocabOnly(path);)
}
void wq4_vocab_close(void * v) {
    delete static_cast<wq4::VocabOnly *>(v);
}
int wq4_vocab_tokenize(void * v, const char * text, int text_len, int add_special, int parse_special,
                       int32_t * out, int cap) {
    if (!v || (!text && text_len > 0) || cap < 0) {
        g_err = "wayra_qwen4: invalid tokenize arguments";
        return INT32_MIN;
    }
    auto * vo = static_cast<wq4::VocabOnly *>(v);
    return llama_tokenize(vo->vocab, text ? text : "", text_len, out, cap, add_special != 0, parse_special != 0);
}
int wq4_vocab_token_to_piece(void * v, int32_t token, int special, char * buf, int cap) {
    if (!v || cap < 0) {
        g_err = "wayra_qwen4: invalid token_to_piece arguments";
        return INT32_MIN;
    }
    auto * vo = static_cast<wq4::VocabOnly *>(v);
    return llama_token_to_piece(vo->vocab, token, buf, cap, 0, special != 0);
}
int wq4_vocab_eog_ids(void * v, int32_t * out, int cap) {
    if (!v || cap < 0) return -1;
    auto * vo = static_cast<wq4::VocabOnly *>(v);
    const int32_t n_tok = llama_vocab_n_tokens(vo->vocab);
    int found = 0;
    for (int32_t id = 0; id < n_tok; ++id) {
        if (llama_vocab_is_eog(vo->vocab, id)) {
            if (out && found < cap) out[found] = id;
            ++found;
        }
    }
    return found;
}
}
