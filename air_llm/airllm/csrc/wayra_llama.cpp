// WayraLLM accelerated libllama 4 GB-class inference shim:
// - Partial GPU offload (-ngl), host-side MoE (-cmoe + moe_cache), compact n_ubatch + Q8_0 KV cache
// - Instant zero-replay Gated DeltaNet SSM rollback via n_rs_seq (rs_replay)
// - Two-tier lossless greedy speculative decoding:
//     Tier 1: Zero-VRAM copy-span / n-gram suffix matcher (up to 12 tokens)
//     Tier 2: On-GPU built-in MTP draft head (blk.64 pinned to CUDA, dlsym-resolved for stock + PrismML builds)
#include "llama.h"
#include "ggml-backend.h"
#include "wayra_llama_load_policy.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <mutex>
#include <string>
#include <type_traits>
#include <vector>

namespace {

thread_local std::string g_err;
std::once_flag g_backend_once;

void set_err(const std::string & msg) {
    g_err = msg;
}

double now_s() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

void init_backends_once(const char * plugins_dir) {
    std::call_once(g_backend_once, [plugins_dir]() {
        if (plugins_dir && plugins_dir[0] != '\0') {
            ggml_backend_load_all_from_path(plugins_dir);
        }
        llama_backend_init();
    });
}

template <typename T, typename = void>
struct has_moe_cache_cpu_share : std::false_type {};

template <typename T>
struct has_moe_cache_cpu_share<T, std::void_t<decltype(std::declval<T &>().moe_cache_cpu_share)>> : std::true_type {};

template <typename T>
void set_moe_cache_cpu_share_if_supported(T & cparams, float share) {
    if constexpr (has_moe_cache_cpu_share<T>::value) {
        cparams.moe_cache_cpu_share = share;
    } else {
        (void) cparams;
        (void) share;
    }
}

ggml_backend_dev_t find_gpu_device() {
    const size_t n = ggml_backend_dev_count();
    for (size_t i = 0; i < n; ++i) {
        const auto dev = ggml_backend_dev_get(i);
        const auto kind = ggml_backend_dev_type(dev);
        if (kind == GGML_BACKEND_DEVICE_TYPE_GPU || kind == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            return dev;
        }
    }
    return nullptr;
}

// Optional MTP symbols resolved dynamically so libwayra_llama.so links cleanly
// against both upstream llama.cpp (b13040/b13729) and PrismML's fork (prism-b12397).
using fn_set_embd_nextn_t = void (*)(llama_context *, bool, bool);
using fn_get_embd_nextn_t = float * (*)(llama_context *);
using fn_get_embd_nextn_ith_t = float * (*)(llama_context *, int32_t);
using fn_n_layer_nextn_t = int32_t (*)(const llama_model *);
using fn_n_embd_out_t = int32_t (*)(const llama_model *);

struct MtpApi {
    fn_set_embd_nextn_t set_embd_nextn = nullptr;
    fn_get_embd_nextn_t get_embd_nextn = nullptr;
    fn_get_embd_nextn_ith_t get_embd_nextn_ith = nullptr;
    fn_n_layer_nextn_t n_layer_nextn = nullptr;
    fn_n_embd_out_t n_embd_out = nullptr;

    void resolve() {
        void * h = dlopen("libllama.so", RTLD_NOLOAD | RTLD_LAZY);
        auto sym = [h](const char * plain, const char * mangled) -> void * {
            void * p = h ? dlsym(h, plain) : nullptr;
            if (!p) p = dlsym(RTLD_DEFAULT, plain);
            if (!p && mangled && h) p = dlsym(h, mangled);
            if (!p && mangled) p = dlsym(RTLD_DEFAULT, mangled);
            return p;
        };
        set_embd_nextn = reinterpret_cast<fn_set_embd_nextn_t>(
            sym("llama_set_embeddings_nextn", "_Z26llama_set_embeddings_nextnP13llama_contextbb"));
        get_embd_nextn = reinterpret_cast<fn_get_embd_nextn_t>(
            sym("llama_get_embeddings_nextn", "_Z26llama_get_embeddings_nextnP13llama_context"));
        get_embd_nextn_ith = reinterpret_cast<fn_get_embd_nextn_ith_t>(
            sym("llama_get_embeddings_nextn_ith", "_Z30llama_get_embeddings_nextn_ithP13llama_contexti"));
        n_layer_nextn = reinterpret_cast<fn_n_layer_nextn_t>(sym("llama_model_n_layer_nextn", nullptr));
        n_embd_out = reinterpret_cast<fn_n_embd_out_t>(sym("llama_model_n_embd_out", nullptr));
    }

    bool ready() const {
        return set_embd_nextn && get_embd_nextn && get_embd_nextn_ith && n_layer_nextn && n_embd_out;
    }
};

struct WllSession {
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    llama_context * ctx_dft = nullptr;
    const llama_vocab * vocab = nullptr;
    llama_batch_ext * batch = nullptr;
    llama_batch_ext * batch_dft = nullptr;
    MtpApi mtp;
    int32_t n_ctx = 0;
    int32_t n_batch = 0;
    int32_t n_ubatch = 0;
    int32_t n_vocab = 0;
    int32_t n_embd_out = 0;
    int32_t n_rs_seq = 0;
    int32_t default_n_draft = 0;
    int32_t last_verify_steps = 0;
    bool copy_spans = true;
    bool has_mtp = false;
    std::vector<llama_token> cached;
    std::vector<float> pending_h;
    bool dirty = false;

    ~WllSession() {
        if (batch_dft) {
            llama_batch_ext_free(batch_dft);
            batch_dft = nullptr;
        }
        if (batch) {
            llama_batch_ext_free(batch);
            batch = nullptr;
        }
        if (ctx_dft) {
            llama_free(ctx_dft);
            ctx_dft = nullptr;
        }
        if (ctx) {
            llama_free(ctx);
            ctx = nullptr;
        }
        if (model) {
            llama_model_free(model);
            model = nullptr;
        }
    }
};

bool argmax_logits(const float * logits, int32_t n_vocab, int32_t & out_best, float * out_max_prob = nullptr) {
    if (!logits || n_vocab <= 0) {
        set_err("wayra_llama: null logits pointer");
        return false;
    }
    int32_t best = 0;
    float best_val = logits[0];
    if (!std::isfinite(best_val)) {
        set_err("wayra_llama: non-finite logit encountered");
        return false;
    }
    for (int32_t i = 1; i < n_vocab; ++i) {
        const float v = logits[i];
        if (!std::isfinite(v)) {
            set_err("wayra_llama: non-finite logit encountered");
            return false;
        }
        if (v > best_val) {
            best_val = v;
            best = i;
        }
    }
    out_best = best;
    if (out_max_prob) {
        double sum_exp = 0.0;
        for (int32_t i = 0; i < n_vocab; ++i) {
            const float d = logits[i] - best_val;
            if (d > -20.0f) {
                sum_exp += std::exp(static_cast<double>(d));
            }
        }
        *out_max_prob = static_cast<float>(1.0 / std::max(sum_exp, 1.0));
    }
    return true;
}

int eval_chunk(
    WllSession * s,
    const llama_token * toks,
    int32_t n,
    llama_pos pos0,
    bool want_last_logits,
    bool want_all_logits = false
) {
    if (n <= 0) {
        return 0;
    }
    llama_batch_ext_clear(s->batch);
    for (int32_t i = 0; i < n; ++i) {
        const int32_t idx = llama_batch_ext_add_token(s->batch, 0, toks[i]);
        if (idx < 0) {
            s->dirty = true;
            set_err("wayra_llama: llama_batch_ext_add_token failed");
            return -1;
        }
        const llama_pos pos = pos0 + i;
        if (!llama_batch_ext_set_pos(s->batch, idx, &pos)) {
            s->dirty = true;
            set_err("wayra_llama: llama_batch_ext_set_pos failed");
            return -1;
        }
        if (want_all_logits || (want_last_logits && i == n - 1)) {
            if (!llama_batch_ext_set_output_logits(s->batch, idx, true)) {
                s->dirty = true;
                set_err("wayra_llama: llama_batch_ext_set_output_logits failed");
                return -1;
            }
        }
    }
    const int32_t rc = llama_process(s->ctx, LLAMA_PROCESS_TYPE_DECODE, s->batch);
    if (rc != 0) {
        s->dirty = true;
        set_err("wayra_llama: llama_process failed with rc=" + std::to_string(rc));
        return -1;
    }
    return 0;
}

int mtp_catchup_chunk(
    WllSession * s,
    const llama_token * toks,
    int32_t n,
    llama_pos pos0,
    const float * h_rows,
    bool h_is_contiguous
) {
    if (!s->has_mtp || !s->ctx_dft || n <= 0) {
        return 0;
    }
    llama_batch_ext_clear(s->batch_dft);
    for (int32_t k = 0; k < n; ++k) {
        const int32_t idx = llama_batch_ext_add_token(s->batch_dft, 0, toks[k]);
        if (idx < 0) {
            s->dirty = true;
            set_err("wayra_llama: mtp add_token failed");
            return -1;
        }
        const llama_pos pos = pos0 + k;
        if (!llama_batch_ext_set_pos(s->batch_dft, idx, &pos)) {
            s->dirty = true;
            set_err("wayra_llama: mtp set_pos failed");
            return -1;
        }
        const float * h_in = (k == 0)
            ? s->pending_h.data()
            : (h_is_contiguous
                ? h_rows + static_cast<size_t>(k - 1) * static_cast<size_t>(s->n_embd_out)
                : s->mtp.get_embd_nextn_ith(s->ctx, k - 1));
        if (!h_in) {
            s->dirty = true;
            set_err("wayra_llama: null target hidden state for MTP catch-up");
            return -1;
        }
        llama_embd embd = { h_in, 1, static_cast<size_t>(s->n_embd_out) };
        if (!llama_batch_ext_set_embd_state(s->batch_dft, idx, embd)) {
            s->dirty = true;
            set_err("wayra_llama: llama_batch_ext_set_embd_state failed");
            return -1;
        }
    }
    const int32_t rc = llama_process(s->ctx_dft, LLAMA_PROCESS_TYPE_DECODE, s->batch_dft);
    if (rc != 0) {
        s->dirty = true;
        set_err("wayra_llama: MTP catch-up llama_process failed rc=" + std::to_string(rc));
        return -1;
    }
    const float * h_last = h_is_contiguous
        ? h_rows + static_cast<size_t>(n - 1) * static_cast<size_t>(s->n_embd_out)
        : s->mtp.get_embd_nextn_ith(s->ctx, n - 1);
    if (!h_last) {
        s->dirty = true;
        set_err("wayra_llama: null last target hidden state for MTP pending_h");
        return -1;
    }
    std::memcpy(s->pending_h.data(), h_last, static_cast<size_t>(s->n_embd_out) * sizeof(float));
    return 0;
}

void clear_session_memory(WllSession * s) {
    llama_memory_t mem = llama_get_memory(s->ctx);
    if (mem) {
        llama_memory_clear(mem, true);
    }
    if (s->ctx_dft) {
        llama_memory_t mem_dft = llama_get_memory(s->ctx_dft);
        if (mem_dft) {
            llama_memory_clear(mem_dft, true);
        }
    }
    s->cached.clear();
    if (!s->pending_h.empty()) {
        std::fill(s->pending_h.begin(), s->pending_h.end(), 0.0f);
    }
    s->dirty = false;
}

// Tier 1: Zero-VRAM copy-span / n-gram suffix matcher (matches 5->4->3-gram in recent history).
void draft_copy_span(
    const WllSession * s,
    const std::vector<llama_token> & hist,
    int32_t max_k,
    std::vector<llama_token> & out
) {
    out.clear();
    if (!s->copy_spans || max_k <= 0) {
        return;
    }
    const int32_t n = static_cast<int32_t>(hist.size());
    if (n < 6) {
        return;
    }
    for (int32_t gram = 5; gram >= 3; --gram) {
        if (n < gram + 2) {
            continue;
        }
        const int32_t search_end = n - gram - 1;
        // 3-grams only match within recent 512 tokens to avoid spurious hits overriding MTP.
        const int32_t window = (gram == 3) ? 512 : 4096;
        const int32_t search_beg = std::max(0, search_end - window);
        for (int32_t i = search_end; i >= search_beg; --i) {
            bool match = true;
            for (int32_t g = 0; g < gram; ++g) {
                if (hist[i + g] != hist[n - gram + g]) {
                    match = false;
                    break;
                }
            }
            if (match) {
                const int32_t start = i + gram;
                const int32_t avail = std::min(max_k, n - start);
                for (int32_t k = 0; k < avail; ++k) {
                    const llama_token t = hist[start + k];
                    if (llama_vocab_is_eog(s->vocab, t)) {
                        break;
                    }
                    out.push_back(t);
                }
                const int32_t min_accept = (gram >= 4) ? 3 : 4;
                if (static_cast<int32_t>(out.size()) >= min_accept) {
                    return;
                }
                out.clear();
            }
        }
    }
}

// Tier 2: On-GPU MTP draft loop using target's pending_h + built-in blk.64 MTP layer.
void draft_mtp_tokens(
    WllSession * s,
    llama_token tok_cur,
    llama_pos pos_cur,
    int32_t max_k,
    float p_min,
    std::vector<llama_token> & out
) {
    out.clear();
    if (!s->has_mtp || !s->ctx_dft || max_k <= 0) {
        return;
    }
    llama_memory_t mem_dft = llama_get_memory(s->ctx_dft);
    if (mem_dft) {
        llama_memory_seq_rm(mem_dft, 0, pos_cur, -1);
    }

    std::vector<float> cur_h = s->pending_h;
    llama_token cur_tok = tok_cur;

    for (int32_t step = 0; step < max_k; ++step) {
        llama_batch_ext_clear(s->batch_dft);
        const int32_t idx = llama_batch_ext_add_token(s->batch_dft, 0, cur_tok);
        if (idx < 0) {
            break;
        }
        const llama_pos pos = pos_cur + step;
        if (!llama_batch_ext_set_pos(s->batch_dft, idx, &pos)) {
            break;
        }
        if (!llama_batch_ext_set_output_logits(s->batch_dft, idx, true)) {
            break;
        }
        llama_embd embd = { cur_h.data(), 1, static_cast<size_t>(s->n_embd_out) };
        if (!llama_batch_ext_set_embd_state(s->batch_dft, idx, embd)) {
            break;
        }
        if (llama_process(s->ctx_dft, LLAMA_PROCESS_TYPE_DECODE, s->batch_dft) != 0) {
            break;
        }
        const float * d_logits = llama_get_logits_ith(s->ctx_dft, -1);
        int32_t next_tok = 0;
        float max_p = 1.0f;
        if (!argmax_logits(d_logits, s->n_vocab, next_tok, p_min > 0.0f ? &max_p : nullptr)) {
            break;
        }
        if (p_min > 0.0f && max_p < p_min) {
            break;
        }
        out.push_back(next_tok);
        if (llama_vocab_is_eog(s->vocab, next_tok)) {
            break;
        }
        const float * h_next = s->mtp.get_embd_nextn_ith(s->ctx_dft, -1);
        if (!h_next) {
            break;
        }
        std::memcpy(cur_h.data(), h_next, static_cast<size_t>(s->n_embd_out) * sizeof(float));
        cur_tok = next_tok;
    }
}

} // namespace

extern "C" {

typedef int (*wll_token_cb)(int32_t token_id, void * user_data);

const char * wll_error(void) {
    return g_err.c_str();
}

void * wll_cancel_create(void) {
    return new std::atomic<int32_t>(0);
}

void wll_cancel_set(void * cancel_tok) {
    if (cancel_tok) {
        static_cast<std::atomic<int32_t> *>(cancel_tok)->store(1, std::memory_order_release);
    }
}

void wll_cancel_destroy(void * cancel_tok) {
    delete static_cast<std::atomic<int32_t> *>(cancel_tok);
}

void * wll_open_ex(
    const char * model_path,
    const char * plugins_dir,
    int32_t n_ctx,
    int32_t n_batch,
    int32_t n_ubatch,
    int32_t threads,
    int32_t n_gpu_layers,
    int32_t cpu_moe,
    int64_t moe_cache_bytes,
    float moe_cache_cpu_share,
    int32_t kv_q8,
    int32_t n_draft,
    int32_t copy_spans
) {
    if (!model_path || model_path[0] == '\0') {
        set_err("wayra_llama: model_path must be non-empty");
        return nullptr;
    }
    if (n_ctx < 1 || n_batch < 1 || n_ubatch < 1 || threads < 1) {
        set_err("wayra_llama: n_ctx, n_batch, n_ubatch, and threads must be >= 1");
        return nullptr;
    }
    if (moe_cache_bytes < 0 || n_draft < 0 || n_draft > 16) {
        set_err("wayra_llama: invalid moe_cache_bytes or n_draft (0..16)");
        return nullptr;
    }
    if (!std::isfinite(moe_cache_cpu_share) || moe_cache_cpu_share < 0.0f || moe_cache_cpu_share > 1.0f) {
        set_err("wayra_llama: moe_cache_cpu_share must be in [0.0, 1.0]");
        return nullptr;
    }

    llama_model_params mparams = llama_model_default_params();
    if (const char * err = wayra_llama_load::use_pageable_host(mparams)) {
        set_err(std::string("wayra_llama: ") + err);
        return nullptr;
    }
    init_backends_once(plugins_dir);

    ggml_backend_dev_t gpu_dev = find_gpu_device();
    if (n_gpu_layers != 0 && !gpu_dev) {
        set_err("wayra_llama: GPU offload requested (n_gpu_layers != 0) but no GPU backend plugin loaded");
        return nullptr;
    }

    auto * s = new WllSession();
    s->mtp.resolve();
    s->default_n_draft = n_draft;
    s->copy_spans = (copy_spans != 0);

    mparams.n_gpu_layers = n_gpu_layers;
    mparams.load_mtp = (n_draft > 0);

    // Build tensor_buft_overrides:
    // - cpu_moe: force MoE expert tensors onto CPU host buffer
    // - dense partial offload: Zero-Split Matrix-Only Host Streaming — keep ALL layers'
    //   tiny norms, DeltaNet conv/scalars, KV, and RS on CUDA0 (collapsing ~709 CPU<->CUDA
    //   sync splits down to ~1-2!) and stream ONLY the large 2D projection matrices of
    //   host layers + token_embd.weight from pageable CPU-backed storage.
    std::vector<llama_model_tensor_buft_override> overrides;
    std::string host_mat_pattern;
    if (cpu_moe != 0) {
        overrides.push_back({ "\\.ffn_(up|down|gate|gate_up)_(ch|)exps", ggml_backend_cpu_buffer_type() });
    }
    const char * zs_env = std::getenv("WAYRA_ZERO_SPLIT_HOST");
    const bool zero_split = (!zs_env || std::atoi(zs_env) != 0);
    bool applied_zero_split = false;
    if (zero_split && cpu_moe == 0 && n_gpu_layers > 0 && n_gpu_layers < 999 && gpu_dev != nullptr) {
        const int32_t n_repeat = wayra_llama_load::peek_repeat_layers(model_path);
        if (n_repeat < 0) {
            set_err("wayra_llama: invalid GGUF block_count/nextn metadata for Zero-Split");
            delete s;
            return nullptr;
        }
        if (n_gpu_layers < n_repeat) {
            const int32_t n_host = n_repeat - n_gpu_layers;
            host_mat_pattern = wayra_llama_load::host_matrix_pattern(n_host);
            mparams.n_gpu_layers = 999;
            overrides.push_back({ "^token_embd\\.weight$", ggml_backend_cpu_buffer_type() });
            overrides.push_back({ host_mat_pattern.c_str(), ggml_backend_cpu_buffer_type() });
            applied_zero_split = true;
            std::fprintf(stderr, "wayra_llama: zero_split_host active (n_repeat=%d, n_gpu=%d, n_host=%d)\n",
                         n_repeat, n_gpu_layers, n_host);
        }
    }
    if (!applied_zero_split && n_draft > 0 && n_gpu_layers > 0 && gpu_dev != nullptr) {
        ggml_backend_buffer_type_t gpu_buft = ggml_backend_dev_buffer_type(gpu_dev);
        if (gpu_buft) {
            // Pin MTP layer (blk.64.*) and shared lm_head (output.weight) to GPU so
            // drafting and multi-token verification logits never stall on the 1-core host CPU.
            overrides.push_back({ "^blk\\.64\\.", gpu_buft });
            overrides.push_back({ "^output\\.weight$", gpu_buft });
        }
    }
    if (!overrides.empty()) {
        overrides.push_back({ nullptr, nullptr });
        mparams.tensor_buft_overrides = overrides.data();
    }

    s->model = llama_model_load_from_file(model_path, mparams);
    if (!s->model) {
        set_err(std::string("wayra_llama: failed to load model ") + model_path);
        delete s;
        return nullptr;
    }

    s->vocab = llama_model_get_vocab(s->model);
    if (!s->vocab) {
        set_err("wayra_llama: llama_model_get_vocab returned null");
        delete s;
        return nullptr;
    }
    s->n_vocab = llama_vocab_n_tokens(s->vocab);
    if (s->n_vocab <= 0) {
        set_err("wayra_llama: invalid vocab size");
        delete s;
        return nullptr;
    }

    const int32_t eff_batch = std::min(n_batch, n_ctx);
    const int32_t eff_ubatch = std::min(n_ubatch, eff_batch);
    const bool want_spec = (n_draft > 0 || s->copy_spans);
    // Keep recurrent snapshot ring buffer tight (n_draft, or 4 for copy-span-only) so
    // non-rs_replay builds do not waste ~1 GiB of VRAM on oversized snapshot rings.
    const uint32_t max_spec_k = want_spec ? static_cast<uint32_t>(n_draft > 0 ? n_draft : 4) : 0;

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = static_cast<uint32_t>(n_ctx);
    cparams.n_batch = static_cast<uint32_t>(eff_batch);
    cparams.n_ubatch = static_cast<uint32_t>(eff_ubatch);
    cparams.n_seq_max = 1;
    cparams.n_threads = threads;
    cparams.n_threads_batch = threads;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
    cparams.offload_kqv = (n_gpu_layers != 0);
    if (kv_q8 == 2) {
        cparams.type_k = GGML_TYPE_Q4_0;
        cparams.type_v = GGML_TYPE_Q4_0;
    } else if (kv_q8 != 0) {
        cparams.type_k = GGML_TYPE_Q8_0;
        cparams.type_v = GGML_TYPE_Q8_0;
    }
    if (max_spec_k > 0 && static_cast<uint32_t>(eff_ubatch) > max_spec_k + 1) {
        cparams.n_rs_seq = max_spec_k;
    }
    cparams.moe_cache_size = static_cast<size_t>(moe_cache_bytes);
    set_moe_cache_cpu_share_if_supported(cparams, moe_cache_cpu_share);

    s->ctx = llama_init_from_model(s->model, cparams);
    if (!s->ctx) {
        set_err("wayra_llama: llama_init_from_model failed");
        delete s;
        return nullptr;
    }

    s->batch = llama_batch_ext_init(s->ctx);
    if (!s->batch) {
        set_err("wayra_llama: llama_batch_ext_init failed");
        delete s;
        return nullptr;
    }

    s->n_ctx = static_cast<int32_t>(cparams.n_ctx);
    s->n_batch = static_cast<int32_t>(cparams.n_batch);
    s->n_ubatch = static_cast<int32_t>(cparams.n_ubatch);
    s->n_rs_seq = static_cast<int32_t>(llama_n_rs_seq(s->ctx));

    // Initialize shared-model MTP context if requested and supported by model + libllama build
    if (n_draft > 0 && s->mtp.ready() && s->mtp.n_layer_nextn(s->model) > 0) {
        llama_context_params dparams = llama_context_default_params();
        dparams.n_ctx = static_cast<uint32_t>(n_ctx);
        dparams.n_batch = static_cast<uint32_t>(eff_batch);
        dparams.n_ubatch = static_cast<uint32_t>(std::min<int32_t>(16, eff_ubatch));
        dparams.n_seq_max = 1;
        dparams.n_threads = threads;
        dparams.n_threads_batch = threads;
        dparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
        dparams.offload_kqv = (n_gpu_layers != 0);
        if (kv_q8 == 2) {
            dparams.type_k = GGML_TYPE_Q4_0;
            dparams.type_v = GGML_TYPE_Q4_0;
        } else if (kv_q8 != 0) {
            dparams.type_k = GGML_TYPE_Q8_0;
            dparams.type_v = GGML_TYPE_Q8_0;
        }
        dparams.ctx_type = LLAMA_CONTEXT_TYPE_MTP;

        s->ctx_dft = llama_init_from_model(s->model, dparams);
        if (s->ctx_dft) {
            s->batch_dft = llama_batch_ext_init(s->ctx_dft);
            if (s->batch_dft) {
                s->n_embd_out = s->mtp.n_embd_out(s->model);
                s->pending_h.assign(static_cast<size_t>(s->n_embd_out), 0.0f);
                s->mtp.set_embd_nextn(s->ctx, true, false);
                s->mtp.set_embd_nextn(s->ctx_dft, true, true);
                s->has_mtp = true;
            } else {
                llama_free(s->ctx_dft);
                s->ctx_dft = nullptr;
            }
        }
    }

    return s;
}

// Backward-compatible 9-argument entry point
void * wll_open(
    const char * model_path,
    const char * plugins_dir,
    int32_t n_ctx,
    int32_t n_batch,
    int32_t threads,
    int32_t n_gpu_layers,
    int32_t cpu_moe,
    int64_t moe_cache_bytes,
    float moe_cache_cpu_share
) {
    return wll_open_ex(
        model_path, plugins_dir, n_ctx, n_batch, std::min(128, n_batch), threads,
        n_gpu_layers, cpu_moe, moe_cache_bytes, moe_cache_cpu_share,
        /*kv_q8=*/0, /*n_draft=*/0, /*copy_spans=*/0
    );
}

void wll_close(void * handle) {
    delete static_cast<WllSession *>(handle);
}

int32_t wll_n_vocab(void * handle) {
    auto * s = static_cast<WllSession *>(handle);
    return s ? s->n_vocab : 0;
}

int32_t wll_n_ctx(void * handle) {
    auto * s = static_cast<WllSession *>(handle);
    return s ? s->n_ctx : 0;
}

int32_t wll_has_mtp(void * handle) {
    auto * s = static_cast<WllSession *>(handle);
    return (s && s->has_mtp) ? 1 : 0;
}

int32_t wll_n_rs_seq(void * handle) {
    auto * s = static_cast<WllSession *>(handle);
    return s ? s->n_rs_seq : 0;
}

int32_t wll_last_verify_steps(void * handle) {
    auto * s = static_cast<WllSession *>(handle);
    return s ? s->last_verify_steps : 0;
}

int32_t wll_add_bos(void * handle) {
    auto * s = static_cast<WllSession *>(handle);
    return (s && s->vocab && llama_vocab_get_add_bos(s->vocab)) ? 1 : 0;
}

int32_t wll_bos_id(void * handle) {
    auto * s = static_cast<WllSession *>(handle);
    return (s && s->vocab) ? llama_vocab_bos(s->vocab) : -1;
}

int32_t wll_is_eog(void * handle, int32_t token_id) {
    auto * s = static_cast<WllSession *>(handle);
    if (!s || !s->vocab) {
        return 0;
    }
    return llama_vocab_is_eog(s->vocab, token_id) ? 1 : 0;
}

const char * wll_chat_template(void * handle) {
    auto * s = static_cast<WllSession *>(handle);
    if (!s || !s->model) {
        return "";
    }
    const char * tmpl = llama_model_chat_template(s->model, nullptr);
    return tmpl ? tmpl : "";
}

int32_t wll_tokenize(
    void * handle,
    const char * text,
    int32_t text_len,
    int32_t add_special,
    int32_t parse_special,
    int32_t * out_tokens,
    int32_t cap
) {
    auto * s = static_cast<WllSession *>(handle);
    if (!s || !s->vocab || !text || text_len < 0) {
        set_err("wayra_llama: invalid arguments to wll_tokenize");
        return -2147483648;
    }
    return llama_tokenize(
        s->vocab, text, text_len, out_tokens, cap, add_special != 0, parse_special != 0
    );
}

int32_t wll_token_to_piece(
    void * handle,
    int32_t token_id,
    int32_t special,
    char * buf,
    int32_t cap
) {
    auto * s = static_cast<WllSession *>(handle);
    if (!s || !s->vocab || !buf || cap < 0) {
        set_err("wayra_llama: invalid arguments to wll_token_to_piece");
        return -2147483648;
    }
    return llama_token_to_piece(s->vocab, token_id, buf, cap, 0, special != 0);
}

int32_t wll_reset(void * handle) {
    auto * s = static_cast<WllSession *>(handle);
    if (!s || !s->ctx) {
        set_err("wayra_llama: null session");
        return -1;
    }
    clear_session_memory(s);
    return 0;
}

int32_t wll_eval_logits(
    void * handle,
    const int32_t * tokens,
    int32_t n_tokens,
    int32_t pos0,
    float * out_logits
) {
    auto * s = static_cast<WllSession *>(handle);
    if (!s || !s->ctx || !tokens || n_tokens < 1 || pos0 < 0 || pos0 + n_tokens > s->n_ctx) {
        set_err("wayra_llama: invalid arguments to wll_eval_logits");
        return -1;
    }
    if (pos0 == 0 || s->dirty || static_cast<int32_t>(s->cached.size()) != pos0) {
        clear_session_memory(s);
        if (pos0 != 0) {
            set_err("wayra_llama: non-contiguous pos0 in wll_eval_logits");
            return -1;
        }
    }
    int32_t offset = 0;
    while (offset < n_tokens) {
        const int32_t chunk = std::min(s->n_batch, n_tokens - offset);
        const bool is_last = (offset + chunk == n_tokens);
        if (eval_chunk(s, tokens + offset, chunk, pos0 + offset, is_last) != 0) {
            return -1;
        }
        offset += chunk;
    }
    s->cached.insert(s->cached.end(), tokens, tokens + n_tokens);
    if (out_logits) {
        const float * logits = llama_get_logits_ith(s->ctx, -1);
        if (!logits) {
            s->dirty = true;
            set_err("wayra_llama: llama_get_logits_ith returned null");
            return -1;
        }
        std::memcpy(out_logits, logits, static_cast<size_t>(s->n_vocab) * sizeof(float));
    }
    return 0;
}

int32_t wll_generate_cb(
    void * handle,
    const int32_t * prompt,
    int32_t n_prompt,
    int32_t max_new,
    int32_t reuse_cache,
    void * cancel_tok,
    double * out_stats,
    wll_token_cb cb,
    void * cb_ctx
) {
    auto * s = static_cast<WllSession *>(handle);
    if (!s || !s->ctx || !prompt || n_prompt < 1 || max_new < 1) {
        set_err("wayra_llama: invalid arguments to wll_generate_cb");
        return -1;
    }
    if (n_prompt >= s->n_ctx) {
        set_err("wayra_llama: prompt length leaves no room in n_ctx");
        return -1;
    }
    const int32_t budget = std::min(max_new, s->n_ctx - n_prompt);

    int32_t lcp = 0;
    if (reuse_cache != 0 && !s->dirty && !s->cached.empty() && !s->has_mtp) {
        const int32_t max_lcp = std::min(static_cast<int32_t>(s->cached.size()), n_prompt - 1);
        while (lcp < max_lcp && s->cached[lcp] == prompt[lcp]) {
            ++lcp;
        }
        if (lcp > 0) {
            llama_memory_t mem = llama_get_memory(s->ctx);
            if (!mem || !llama_memory_seq_rm(mem, 0, lcp, -1)) {
                clear_session_memory(s);
                lcp = 0;
            } else {
                s->cached.resize(static_cast<size_t>(lcp));
            }
        } else {
            clear_session_memory(s);
        }
    } else {
        clear_session_memory(s);
    }

    auto * cancel_atom = static_cast<std::atomic<int32_t> *>(cancel_tok);
    const double t0 = now_s();
    int32_t offset = lcp;
    while (offset < n_prompt) {
        if (cancel_atom && cancel_atom->load(std::memory_order_acquire) != 0) {
            s->dirty = true;
            break;
        }
        const int32_t chunk = std::min(s->n_batch, n_prompt - offset);
        const bool is_last = (offset + chunk == n_prompt);
        if (eval_chunk(s, prompt + offset, chunk, offset, is_last) != 0) {
            return -1;
        }
        if (s->has_mtp) {
            const float * h_tgt = s->mtp.get_embd_nextn(s->ctx);
            if (!h_tgt) {
                s->dirty = true;
                set_err("wayra_llama: null target hidden states during MTP prefill");
                return -1;
            }
            if (mtp_catchup_chunk(s, prompt + offset, chunk, offset, h_tgt, true) != 0) {
                return -1;
            }
        }
        offset += chunk;
    }
    if (offset < n_prompt) {
        s->last_verify_steps = 0;
        if (out_stats) {
            out_stats[0] = now_s() - t0;
            out_stats[1] = 0.0;
            out_stats[2] = static_cast<double>(lcp);
            out_stats[3] = static_cast<double>(offset - lcp);
            out_stats[4] = 0.0;
            out_stats[5] = 0.0;
        }
        return 0;
    }
    s->cached.insert(s->cached.end(), prompt + lcp, prompt + n_prompt);
    const double t1 = now_s();

    // Sample the very first token from prefill logits
    int32_t tok_cur = 0;
    if (!argmax_logits(llama_get_logits_ith(s->ctx, -1), s->n_vocab, tok_cur)) {
        s->dirty = true;
        return -1;
    }

    const bool can_spec = (s->has_mtp || s->copy_spans) && (s->n_rs_seq > 0 || !llama_model_is_hybrid(s->model));
    const int32_t max_rollback = (s->n_rs_seq > 0) ? s->n_rs_seq : 12;

    int32_t n_gen = 0;
    int32_t n_verify_steps = 0;
    int32_t n_total_accepted = 0;
    std::vector<llama_token> drafts;
    std::vector<llama_token> verify_toks;
    std::vector<float> verify_h;

    while (n_gen < budget) {
        if (cancel_atom && cancel_atom->load(std::memory_order_acquire) != 0) {
            break;
        }
        // Emit tok_cur
        ++n_gen;
        if (cb && cb(tok_cur, cb_ctx) != 0) {
            break;
        }
        if (llama_vocab_is_eog(s->vocab, tok_cur) || n_gen >= budget) {
            break;
        }
        const int32_t pos_cur = static_cast<int32_t>(s->cached.size());
        const int32_t room_after_cur = std::min(budget - n_gen, s->n_ctx - pos_cur - 1);
        if (pos_cur >= s->n_ctx || room_after_cur <= 0) {
            break;
        }

        // Plain single-token step if speculation is disabled or only 1 token left
        if (!can_spec || room_after_cur < 2) {
            if (eval_chunk(s, &tok_cur, 1, pos_cur, true) != 0) {
                return -1;
            }
            if (s->has_mtp) {
                const float * h_tgt = s->mtp.get_embd_nextn(s->ctx);
                if (mtp_catchup_chunk(s, &tok_cur, 1, pos_cur, h_tgt, true) != 0) {
                    return -1;
                }
            }
            s->cached.push_back(tok_cur);
            if (!argmax_logits(llama_get_logits_ith(s->ctx, -1), s->n_vocab, tok_cur)) {
                s->dirty = true;
                return -1;
            }
            ++n_verify_steps;
            continue;
        }

        // Speculative drafting: Tier 1 (Zero-VRAM copy-span) -> Tier 2 (On-GPU MTP)
        const int32_t k_limit = std::min({ room_after_cur, max_rollback, s->n_ubatch - 2 });
        drafts.clear();
        if (s->copy_spans && k_limit >= 2) {
            // Build temporary history view ending with tok_cur
            s->cached.push_back(tok_cur);
            draft_copy_span(s, s->cached, std::min(k_limit, 12), drafts);
            s->cached.pop_back();
        }
        if (static_cast<int32_t>(drafts.size()) < 2 && s->has_mtp && s->default_n_draft > 0) {
            const int32_t k_mtp = std::min(k_limit, s->default_n_draft);
            draft_mtp_tokens(s, tok_cur, pos_cur, k_mtp, /*p_min=*/0.0f, drafts);
        }

        const int32_t k_draft = static_cast<int32_t>(drafts.size());
        if (k_draft <= 0) {
            if (eval_chunk(s, &tok_cur, 1, pos_cur, true) != 0) {
                return -1;
            }
            if (s->has_mtp) {
                const float * h_tgt = s->mtp.get_embd_nextn(s->ctx);
                if (mtp_catchup_chunk(s, &tok_cur, 1, pos_cur, h_tgt, true) != 0) {
                    return -1;
                }
            }
            s->cached.push_back(tok_cur);
            if (!argmax_logits(llama_get_logits_ith(s->ctx, -1), s->n_vocab, tok_cur)) {
                s->dirty = true;
                return -1;
            }
            ++n_verify_steps;
            continue;
        }

        // Single target verification pass over [tok_cur, draft[0], ..., draft[k_draft - 1]]
        verify_toks.resize(static_cast<size_t>(1 + k_draft));
        verify_toks[0] = tok_cur;
        for (int32_t j = 0; j < k_draft; ++j) {
            verify_toks[static_cast<size_t>(1 + j)] = drafts[static_cast<size_t>(j)];
        }

        if (eval_chunk(s, verify_toks.data(), 1 + k_draft, pos_cur, false, /*want_all_logits=*/true) != 0) {
            return -1;
        }

        // Stash target hidden states before any rollback or next decode overwrites them
        if (s->has_mtp) {
            verify_h.resize(static_cast<size_t>(1 + k_draft) * static_cast<size_t>(s->n_embd_out));
            for (int32_t j = 0; j < 1 + k_draft; ++j) {
                const float * h_j = s->mtp.get_embd_nextn_ith(s->ctx, j);
                if (!h_j) {
                    s->dirty = true;
                    set_err("wayra_llama: null verify hidden state row");
                    return -1;
                }
                std::memcpy(
                    verify_h.data() + static_cast<size_t>(j) * static_cast<size_t>(s->n_embd_out),
                    h_j,
                    static_cast<size_t>(s->n_embd_out) * sizeof(float)
                );
            }
        }

        // Greedy-verify prefix
        int32_t n_accepted = 0;
        int32_t bonus_tok = 0;
        for (int32_t j = 0; j <= k_draft; ++j) {
            int32_t tgt_tok = 0;
            if (!argmax_logits(llama_get_logits_ith(s->ctx, j), s->n_vocab, tgt_tok)) {
                s->dirty = true;
                return -1;
            }
            if (j < k_draft && tgt_tok == drafts[static_cast<size_t>(j)]) {
                ++n_accepted;
            } else {
                bonus_tok = tgt_tok;
                break;
            }
        }

        const int32_t n_keep = 1 + n_accepted;
        if (n_accepted < k_draft) {
            llama_memory_t mem = llama_get_memory(s->ctx);
            if (!mem || !llama_memory_seq_rm(mem, 0, pos_cur + n_keep, -1)) {
                s->dirty = true;
                set_err("wayra_llama: target rollback llama_memory_seq_rm failed (increase n_rs_seq)");
                return -1;
            }
        }

        // Synchronize MTP context on ONLY the kept tokens [tok_cur, accepted...]
        if (s->has_mtp) {
            llama_memory_t mem_dft = llama_get_memory(s->ctx_dft);
            if (mem_dft) {
                llama_memory_seq_rm(mem_dft, 0, pos_cur, -1);
            }
            if (mtp_catchup_chunk(s, verify_toks.data(), n_keep, pos_cur, verify_h.data(), true) != 0) {
                return -1;
            }
        }

        // Record kept tokens in s->cached
        s->cached.insert(s->cached.end(), verify_toks.begin(), verify_toks.begin() + n_keep);
        ++n_verify_steps;
        n_total_accepted += n_accepted;

        // Emit accepted draft tokens via callback (honoring EOG, budget, cancellation)
        bool stopped = false;
        for (int32_t j = 0; j < n_accepted; ++j) {
            if (n_gen >= budget || (cancel_atom && cancel_atom->load(std::memory_order_acquire) != 0)) {
                stopped = true;
                break;
            }
            const llama_token acc = drafts[static_cast<size_t>(j)];
            ++n_gen;
            if (cb && cb(acc, cb_ctx) != 0) {
                stopped = true;
                break;
            }
            if (llama_vocab_is_eog(s->vocab, acc)) {
                stopped = true;
                break;
            }
        }
        if (stopped) {
            break;
        }
        tok_cur = bonus_tok;
    }
    const double t2 = now_s();

    s->last_verify_steps = n_verify_steps;
    if (out_stats) {
        out_stats[0] = t1 - t0;
        out_stats[1] = t2 - t1;
        out_stats[2] = static_cast<double>(lcp);
        out_stats[3] = static_cast<double>(n_prompt - lcp);
        out_stats[4] = static_cast<double>(n_gen);
        out_stats[5] = n_verify_steps > 0
            ? static_cast<double>(n_total_accepted) / static_cast<double>(n_verify_steps)
            : 0.0;
    }
    return n_gen;
}

} // extern "C"
