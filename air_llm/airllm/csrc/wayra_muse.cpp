// WayraLLM native engine for Muse Glimmer 1.5 30B (GGUF arch "muse-glimmer") with its DFlash-2 drafter.
//
// With `cpu_layers` 0 the free GPU memory is shared out by itself (see Engine::place): first a second copy of the history
// of the layers that look back over the whole chat, then as many layers as still fit. As a chat grows, layers move to the
// CPU. The host keeps the exact copy of the history; the one on the GPU has 8 bits and follows it.
// The first `n_cpu` layers run on the CPU straight from the mapped file; the rest, the output head and the drafter run
// on the GPU. Several tokens are verified per pass, so the CPU kernels unpack each weight block once for up to four
// tokens and each K/V cell once for all of them. KV caches are rings indexed by position: a rejected token is masked by
// position and overwritten later, which makes rollback free. Rows that leave a sliding ring are kept in ordinary memory,
// so that a later request can also cut the cache back further than the ring reaches.
//
// Prompt batches take another path: the GPU also evaluates the CPU layers, with their weights copied into a small
// staging area one part of a layer at a time.
//
// Limits: one sequence, text only, batches of at most 224 tokens.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include "llama.h"
#include "muse_attention.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <fcntl.h>
#include <fstream>
#include <future>
#include <immintrin.h>
#include <map>
#include <memory>
#include <pthread.h>
#include <sched.h>
#include <set>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <tuple>
#include <unistd.h>
#include <utility>
#include <vector>

namespace wmg {
// Many CPUs show each real core as two or more. Two of our threads on one core slow down all of them, because every step
// waits for the slowest. Picks one CPU per real core out of `cpus`; empty if the system does not tell.
static std::vector<int> real_cores(const std::string & root, const std::vector<int> & cpus) {
    std::set<std::string> seen;
    std::vector<int> out;
    for (int cpu : cpus) {
        std::string same;                      // the CPUs on this core, such as "0,6"
        if (!std::getline(std::ifstream(root + "/cpu" + std::to_string(cpu) + "/topology/thread_siblings_list"), same) || same.empty()) return {};
        if (seen.insert(same).second) out.push_back(cpu);
    }
    return out;
}
// How many CPUs' worth of time a container may use, from its cpu.max ("200000 100000" is 2); 0 for no limit.
static int cpu_quota(const std::string & file) {
    double quota, period;
    std::ifstream in(file);
    return in >> quota >> period && quota > 0 && period > 0 ? std::max(1, int(quota / period)) : 0;
}
// Memory the system could give to programs without swapping, in bytes; 0 if unknown.
static size_t available_memory() {
    std::ifstream in("/proc/meminfo");
    std::string key, rest;
    for (size_t kib; in >> key >> kib; std::getline(in, rest)) if (key == "MemAvailable:") return kib << 10;
    return 0;
}
static std::vector<int> allowed_cpus() {       // containers and taskset can limit them
    cpu_set_t set;
    std::vector<int> out;
    if (!pthread_getaffinity_np(pthread_self(), sizeof set, &set))
        for (int i = 0; i < CPU_SETSIZE; ++i) if (CPU_ISSET(i, &set)) out.push_back(i);
    return out;
}
// Restores where the calling thread may run. ggml ties it to a CPU, and threads it starts later would inherit that.
struct OnCpu {
    cpu_set_t old;
    const bool known = !pthread_getaffinity_np(pthread_self(), sizeof old, &old);
    explicit OnCpu(int cpu = -1) {
        cpu_set_t one;
        CPU_ZERO(&one);
        if (known && cpu >= 0) { CPU_SET(cpu, &one); pthread_setaffinity_np(pthread_self(), sizeof one, &one); }
    }
    ~OnCpu() { if (known) pthread_setaffinity_np(pthread_self(), sizeof old, &old); }
    OnCpu(const OnCpu &) = delete;
};


constexpr int64_t N = 6656, NFF = 19968, HEAD = 128, NHEAD = 32, NKV = 2, VOCAB = 202048, NLAYER = 52;
constexpr int64_t WINDOW = 2048, TMAX = 224;
constexpr int64_t DLAYER = 5, DKV = 8, NTAP = 5, GROUP = 16, NGROUP = N / GROUP, RANK = 256, TOPK = 16, DMAX = 16;
constexpr int     STREAM_MIN = 24;      // below this many tokens the CPU is faster than copying its layers to the GPU
constexpr int64_t HISTORY = 8192;       // positions kept after they leave the sliding rings: 59 KiB each with the drafter
constexpr int     TAPS[NTAP] = {2, 14, 26, 38, 50};
constexpr int32_t MASK_TOKEN = 201818;
constexpr float   EPS = 1e-5f, POST_EPS = 1e-8f, ROPE = 500000.0f, LOGIT_SCALE = 0.1961161345243454f, SOFTCAP = 20.0f;

using clk = std::chrono::steady_clock;
static double since(clk::time_point t) { return std::chrono::duration<double>(clk::now() - t).count(); }
[[noreturn]] static void fail(const std::string & m) { throw std::runtime_error("wayra_muse: " + m); }
static bool sliding(int l) { return l % 4 != 3; }

// ---------------------------------------------------------------- files
struct File {
    gguf_context * g = nullptr;
    ggml_context * meta = nullptr;
    uint8_t * base = nullptr;
    size_t size = 0;
    int fd = -1;

    // Delegate so ~File also runs on a partial load (including mmap failure).
    File() = default;
    explicit File(const char * path) : File() {
        gguf_init_params p{true, &meta};
        g = gguf_init_from_file(path, p);
        if (!g) fail(std::string("cannot read ") + path);
        fd = open(path, O_RDONLY);
        struct stat st{};
        if (fd < 0) fail(std::string("cannot open ") + path);
        if (fstat(fd, &st)) fail(std::string("cannot stat ") + path);
        size = st.st_size;
        void * m = mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
        if (m == MAP_FAILED) fail("mmap failed");
        base = static_cast<uint8_t *>(m);
    }
    ~File() {
        if (base) munmap(base, size);
        if (fd >= 0) close(fd);
        if (g) gguf_free(g);
        if (meta) ggml_free(meta);
    }
    ggml_tensor * info(const std::string & n) const {
        auto * t = ggml_get_tensor(meta, n.c_str());
        if (!t) fail("missing tensor " + n);
        return t;
    }
    uint8_t * data(const std::string & n) const {
        const int64_t id = gguf_find_tensor(g, n.c_str());
        if (id < 0) fail("missing tensor " + n);
        const size_t off = gguf_get_data_offset(g) + gguf_get_tensor_offset(g, id);
        if (off + gguf_get_tensor_size(g, id) > size) fail("truncated tensor " + n);
        return base + off;
    }
    void expect(const std::string & k, double want) const {
        const int64_t id = gguf_find_key(g, k.c_str());
        double v = NAN;
        if (id >= 0) switch (gguf_get_kv_type(g, id)) {
            case GGUF_TYPE_UINT32:  v = gguf_get_val_u32(g, id); break;
            case GGUF_TYPE_INT32:   v = gguf_get_val_i32(g, id); break;
            case GGUF_TYPE_FLOAT32: v = gguf_get_val_f32(g, id); break;
            default: break;
        }
        if (!(std::fabs(v - want) <= 1e-6 * std::fabs(want))) fail("unsupported value for " + k);
    }
    void expect_arch(const char * want) const {
        const int64_t id = gguf_find_key(g, "general.architecture");
        if (id < 0 || std::string(gguf_get_val_str(g, id)) != want) fail(std::string("expected a GGUF of type ") + want);
    }
};

// Gives the whole pages inside [p, p+n) back to the system and returns their range as offsets (0, 0 if none). File pages are
// read again when needed; anonymous pages read as zero.
static std::pair<size_t, size_t> drop_pages(const void * p, size_t n) {
    const uintptr_t page = sysconf(_SC_PAGESIZE), a = uintptr_t(p), i = (a + page - 1) / page * page, j = (a + n) / page * page;
    if (j <= i || madvise(reinterpret_cast<void *>(i), j - i, MADV_DONTNEED)) return {0, 0};
    return {i - a, j - a};
}

// ---------------------------------------------------------------- Q4_K x Q8_K for several right-hand sides
struct BlockQ4K { uint16_t d, dmin; uint8_t scales[12]; uint8_t qs[128]; };
struct BlockQ8K { float d; int8_t qs[256]; int16_t bsums[16]; };
static_assert(sizeof(BlockQ4K) == 144 && sizeof(BlockQ8K) == 292, "GGUF block layout");

static inline float half(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h))); }
static inline float hsum(__m256 x) {
    __m128 r = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    return _mm_cvtss_f32(_mm_add_ss(r, _mm_movehdup_ps(r)));
}

// same integer arithmetic as ggml's vec_dot; the nibbles and scales of a block are unpacked once for all R inputs
template <int R> static void dot_q4k(int64_t nb, const BlockQ4K * x, const BlockQ8K * const * y, float * out) {
    const __m256i low = _mm256_set1_epi8(0xF);
    __m256 acc[R];
    __m128 accm[R];
    for (int r = 0; r < R; ++r) { acc[r] = _mm256_setzero_ps(); accm[r] = _mm_setzero_ps(); }
    for (int64_t i = 0; i < nb; ++i) {
        uint32_t u[4];
        memcpy(u, x[i].scales, 12);
        u[3] = ((u[2] >> 4) & 0x0f0f0f0f) | (((u[1] >> 6) & 0x03030303) << 4);
        const uint32_t t = u[1] & 0x3f3f3f3f;
        u[1] = (u[2] & 0x0f0f0f0f) | (((u[0] >> 6) & 0x03030303) << 4);
        u[2] = t;
        u[0] &= 0x3f3f3f3f;
        const uint8_t * sc = reinterpret_cast<const uint8_t *>(u);
        const __m128i mins = _mm_cvtepu8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(sc + 8)));
        const float d = half(x[i].d), dmin = half(x[i].dmin);
        __m256i sum[R];
        for (int r = 0; r < R; ++r) sum[r] = _mm256_setzero_si256();
        for (int j = 0; j < 4; ++j) {
            const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x[i].qs + 32 * j));
            const __m256i ql = _mm256_and_si256(q, low), qh = _mm256_and_si256(_mm256_srli_epi16(q, 4), low);
            const __m256i sl = _mm256_set1_epi16(sc[2 * j]), sh = _mm256_set1_epi16(sc[2 * j + 1]);
            for (int r = 0; r < R; ++r) {
                const __m256i * p = reinterpret_cast<const __m256i *>(y[r][i].qs + 64 * j);
                const __m256i a = _mm256_madd_epi16(sl, _mm256_maddubs_epi16(ql, _mm256_loadu_si256(p)));
                const __m256i b = _mm256_madd_epi16(sh, _mm256_maddubs_epi16(qh, _mm256_loadu_si256(p + 1)));
                sum[r] = _mm256_add_epi32(sum[r], _mm256_add_epi32(a, b));
            }
        }
        for (int r = 0; r < R; ++r) {
            const __m256i bs = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(y[r][i].bsums));
            const __m128i hs = _mm_hadd_epi16(_mm256_castsi256_si128(bs), _mm256_extracti128_si256(bs, 1));
            accm[r] = _mm_fmadd_ps(_mm_set1_ps(-y[r][i].d * dmin), _mm_cvtepi32_ps(_mm_madd_epi16(mins, hs)), accm[r]);
            acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(y[r][i].d * d), _mm256_cvtepi32_ps(sum[r]), acc[r]);
        }
    }
    for (int r = 0; r < R; ++r) {
        __m128 m = _mm_add_ps(accm[r], _mm_movehl_ps(accm[r], accm[r]));
        m = _mm_add_ss(m, _mm_movehdup_ps(m));
        out[r] = hsum(acc[r]) + _mm_cvtss_f32(m);
    }
}

// 6-bit scales (bytes 0..7) and mins (bytes 8..15) of one block, as ggml unpacks them
static inline void unpack_scales(const uint8_t * s12, uint8_t * out16) {
    uint32_t u[4];
    memcpy(u, s12, 12);
    u[3] = ((u[2] >> 4) & 0x0f0f0f0f) | (((u[1] >> 6) & 0x03030303) << 4);
    const uint32_t t = u[1] & 0x3f3f3f3f;
    u[1] = (u[2] & 0x0f0f0f0f) | (((u[0] >> 6) & 0x03030303) << 4);
    u[2] = t;
    u[0] &= 0x3f3f3f3f;
    memcpy(out16, u, 16);
}

// 8x8 transpose of int32: in[k] holds row k's 8 groups; out[g] holds group g of rows 0..7
static inline void transpose8(const __m256i * in, __m256i * out) {
    const __m256i t0 = _mm256_unpacklo_epi32(in[0], in[1]), t1 = _mm256_unpackhi_epi32(in[0], in[1]);
    const __m256i t2 = _mm256_unpacklo_epi32(in[2], in[3]), t3 = _mm256_unpackhi_epi32(in[2], in[3]);
    const __m256i t4 = _mm256_unpacklo_epi32(in[4], in[5]), t5 = _mm256_unpackhi_epi32(in[4], in[5]);
    const __m256i t6 = _mm256_unpacklo_epi32(in[6], in[7]), t7 = _mm256_unpackhi_epi32(in[6], in[7]);
    const __m256i u0 = _mm256_unpacklo_epi64(t0, t2), u1 = _mm256_unpackhi_epi64(t0, t2);
    const __m256i u2 = _mm256_unpacklo_epi64(t1, t3), u3 = _mm256_unpackhi_epi64(t1, t3);
    const __m256i u4 = _mm256_unpacklo_epi64(t4, t6), u5 = _mm256_unpackhi_epi64(t4, t6);
    const __m256i u6 = _mm256_unpacklo_epi64(t5, t7), u7 = _mm256_unpackhi_epi64(t5, t7);
    out[0] = _mm256_permute2x128_si256(u0, u4, 0x20); out[4] = _mm256_permute2x128_si256(u0, u4, 0x31);
    out[1] = _mm256_permute2x128_si256(u1, u5, 0x20); out[5] = _mm256_permute2x128_si256(u1, u5, 0x31);
    out[2] = _mm256_permute2x128_si256(u2, u6, 0x20); out[6] = _mm256_permute2x128_si256(u2, u6, 0x31);
    out[3] = _mm256_permute2x128_si256(u3, u7, 0x20); out[7] = _mm256_permute2x128_si256(u3, u7, 0x31);
}

// 8 consecutive weight rows (row k at w + k*rs bytes) x NT tokens, straight from the GGUF layout.
// out[t*os + k] = row k . token t. Integer totals per block equal dot_q4k's; only the float summation order differs.
template <int NT>
static void tile8(int64_t nb, const uint8_t * w, size_t rs, const BlockQ8K * const * y, float * out, int64_t os) {
    const __m256i low = _mm256_set1_epi8(0xF);
    __m256 acc[NT], accm[NT];
    for (int t = 0; t < NT; ++t) { acc[t] = _mm256_setzero_ps(); accm[t] = _mm256_setzero_ps(); }
    for (int64_t i = 0; i < nb; ++i) {
        const BlockQ4K * x[8];
        for (int k = 0; k < 8; ++k) x[k] = reinterpret_cast<const BlockQ4K *>(w + k * rs) + i;
        alignas(16) uint8_t sm[8][16];
        alignas(16) uint16_t dd[8], dm[8];
        for (int k = 0; k < 8; ++k) { unpack_scales(x[k]->scales, sm[k]); dd[k] = x[k]->d; dm[k] = x[k]->dmin; }
        // scales transposed to [sub-block][row], each duplicated into an int16 pair to match maddubs' output
        const __m128i r01 = _mm_unpacklo_epi8(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(sm[0])), _mm_loadl_epi64(reinterpret_cast<const __m128i *>(sm[1])));
        const __m128i r23 = _mm_unpacklo_epi8(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(sm[2])), _mm_loadl_epi64(reinterpret_cast<const __m128i *>(sm[3])));
        const __m128i r45 = _mm_unpacklo_epi8(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(sm[4])), _mm_loadl_epi64(reinterpret_cast<const __m128i *>(sm[5])));
        const __m128i r67 = _mm_unpacklo_epi8(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(sm[6])), _mm_loadl_epi64(reinterpret_cast<const __m128i *>(sm[7])));
        const __m128i a0 = _mm_unpacklo_epi16(r01, r23), a1 = _mm_unpackhi_epi16(r01, r23);
        const __m128i b0 = _mm_unpacklo_epi16(r45, r67), b1 = _mm_unpackhi_epi16(r45, r67);
        const __m128i z[4] = {_mm_unpacklo_epi32(a0, b0), _mm_unpackhi_epi32(a0, b0), _mm_unpacklo_epi32(a1, b1), _mm_unpackhi_epi32(a1, b1)};
        __m256i scl[8];
        for (int s = 0; s < 8; ++s) {
            const __m128i v = (s & 1) ? _mm_srli_si128(z[s >> 1], 8) : z[s >> 1];
            scl[s] = _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(v, v));
        }
        // mins as int16: mn[k] = [row k | row k+4]
        __m256i mn[4];
        for (int k = 0; k < 4; ++k)
            mn[k] = _mm256_set_m128i(_mm_cvtepu8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(sm[k + 4] + 8))),
                                     _mm_cvtepu8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(sm[k] + 8))));
        const __m256 d8 = _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i *>(dd)));
        const __m256 m8 = _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i *>(dm)));

        __m256i tot[NT];
        for (int t = 0; t < NT; ++t) tot[t] = _mm256_setzero_si256();
        for (int j = 0; j < 4; ++j) {
            __m256i g[8];
            {
                __m256i r[8];
                for (int k = 0; k < 8; ++k) r[k] = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x[k]->qs + 32 * j));
                transpose8(r, g);
            }
            for (int h = 0; h < 2; ++h) {      // h = 0: low nibbles, sub-block 2j; h = 1: high nibbles, sub-block 2j+1
                __m256i a[NT];
                for (int t = 0; t < NT; ++t) a[t] = _mm256_setzero_si256();
#pragma GCC unroll 1
                for (int q = 0; q < 8; ++q) {
                    const __m256i wq = h ? _mm256_and_si256(_mm256_srli_epi16(g[q], 4), low) : _mm256_and_si256(g[q], low);
                    for (int t = 0; t < NT; ++t) {
                        int32_t xv;
                        memcpy(&xv, y[t][i].qs + 64 * j + 32 * h + 4 * q, 4);
                        // |lane| <= 2*15*128 per step, <= 30720 after 8 steps: fits int16
                        a[t] = _mm256_add_epi16(a[t], _mm256_maddubs_epi16(wq, _mm256_set1_epi32(xv)));
                    }
                }
                for (int t = 0; t < NT; ++t) tot[t] = _mm256_add_epi32(tot[t], _mm256_madd_epi16(a[t], scl[2 * j + h]));
            }
        }
        for (int t = 0; t < NT; ++t) {
            const float yd = y[t][i].d;
            const __m256i bs = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(y[t][i].bsums));
            const __m256i hb = _mm256_broadcastsi128_si256(_mm_hadd_epi16(_mm256_castsi256_si128(bs), _mm256_extracti128_si256(bs, 1)));
            const __m256i m = _mm256_hadd_epi32(_mm256_hadd_epi32(_mm256_madd_epi16(mn[0], hb), _mm256_madd_epi16(mn[1], hb)),
                                                _mm256_hadd_epi32(_mm256_madd_epi16(mn[2], hb), _mm256_madd_epi16(mn[3], hb)));
            acc[t] = _mm256_fmadd_ps(_mm256_mul_ps(d8, _mm256_set1_ps(yd)), _mm256_cvtepi32_ps(tot[t]), acc[t]);
            accm[t] = _mm256_fmadd_ps(_mm256_mul_ps(m8, _mm256_set1_ps(-yd)), _mm256_cvtepi32_ps(m), accm[t]);
        }
    }
    for (int t = 0; t < NT; ++t) _mm256_storeu_ps(out + t * os, _mm256_add_ps(acc[t], accm[t]));
}

// Muse's Q4_K blocks have eight scales of 1 and eight equal offsets, so 133 of the 144 bytes hold everything. Less memory to
// read is what makes this faster on the CPU; the GPU gets the original bytes back.
#pragma pack(push, 1)
struct SmallBlock { uint16_t d, dmin; uint8_t offset, qs[128]; };
#pragma pack(pop)
static_assert(sizeof(SmallBlock) == 133, "small block layout");

static void shrink(const BlockQ4K & x, SmallBlock & s) {
    s.d = x.d; s.dmin = x.dmin; s.offset = x.scales[4] & 63;
    memcpy(s.qs, x.qs, sizeof s.qs);
}
static inline void expand(const SmallBlock & s, BlockQ4K & x) {
    x.d = s.d; x.dmin = s.dmin;
    memset(x.scales, 1, 4);
    memset(x.scales + 4, s.offset | (s.offset >> 4) << 6, 4);
    memset(x.scales + 8, 1 | (s.offset & 15) << 4, 4);
    memcpy(x.qs, s.qs, sizeof s.qs);
}

// dot_q4k for small blocks: with scales of 1 the products of a block can be summed in 16 bits (at most 8 x 2 x 15 x 128 = 30720)
template <int R> static void dot_small(int64_t nb, const SmallBlock * x, const BlockQ8K * const * y, float * out) {
    const __m256i low = _mm256_set1_epi8(0xF), one = _mm256_set1_epi16(1);
    __m256 acc[R];
    __m128 accm[R];
    for (int r = 0; r < R; ++r) { acc[r] = _mm256_setzero_ps(); accm[r] = _mm_setzero_ps(); }
    for (int64_t i = 0; i < nb; ++i) {
        const __m128i mins = _mm_set1_epi16(x[i].offset);
        const float d = half(x[i].d), dmin = half(x[i].dmin);
        __m256i sum[R];
        for (int r = 0; r < R; ++r) sum[r] = _mm256_setzero_si256();
        for (int j = 0; j < 4; ++j) {
            const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x[i].qs + 32 * j));
            const __m256i ql = _mm256_and_si256(q, low), qh = _mm256_and_si256(_mm256_srli_epi16(q, 4), low);
            for (int r = 0; r < R; ++r) {
                const __m256i * p = reinterpret_cast<const __m256i *>(y[r][i].qs + 64 * j);
                sum[r] = _mm256_add_epi16(sum[r], _mm256_add_epi16(_mm256_maddubs_epi16(ql, _mm256_loadu_si256(p)),
                                                                   _mm256_maddubs_epi16(qh, _mm256_loadu_si256(p + 1))));
            }
        }
        for (int r = 0; r < R; ++r) {
            const __m256i bs = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(y[r][i].bsums));
            const __m128i hs = _mm_hadd_epi16(_mm256_castsi256_si128(bs), _mm256_extracti128_si256(bs, 1));
            accm[r] = _mm_fmadd_ps(_mm_set1_ps(-y[r][i].d * dmin), _mm_cvtepi32_ps(_mm_madd_epi16(mins, hs)), accm[r]);
            acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(y[r][i].d * d), _mm256_cvtepi32_ps(_mm256_madd_epi16(sum[r], one)), acc[r]);
        }
    }
    for (int r = 0; r < R; ++r) {
        __m128 m = _mm_add_ps(accm[r], _mm_movehl_ps(accm[r], accm[r]));
        m = _mm_add_ss(m, _mm_movehdup_ps(m));
        out[r] = hsum(acc[r]) + _mm_cvtss_f32(m);
    }
}

// tile8 for small blocks
template <int NT>
static void tile8_small(int64_t nb, const uint8_t * w, size_t rs, const BlockQ8K * const * y, float * out, int64_t os) {
    const __m256i low = _mm256_set1_epi8(0xF), one = _mm256_set1_epi16(1);
    __m256 acc[NT], accm[NT];
    for (int t = 0; t < NT; ++t) { acc[t] = _mm256_setzero_ps(); accm[t] = _mm256_setzero_ps(); }
    for (int64_t i = 0; i < nb; ++i) {
        const SmallBlock * x[8];
        alignas(16) uint16_t dd[8], dm[8];
        alignas(32) int32_t offset[8];
        for (int k = 0; k < 8; ++k) {
            x[k] = reinterpret_cast<const SmallBlock *>(w + k * rs) + i;
            dd[k] = x[k]->d; dm[k] = x[k]->dmin; offset[k] = x[k]->offset;
        }
        const __m256 d8 = _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i *>(dd)));
        const __m256 m8 = _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i *>(dm)));
        const __m256i mins = _mm256_load_si256(reinterpret_cast<const __m256i *>(offset));
        __m256i tot[NT];
        for (int t = 0; t < NT; ++t) tot[t] = _mm256_setzero_si256();
        for (int j = 0; j < 4; ++j) {
            __m256i g[8], r[8];
            for (int k = 0; k < 8; ++k) r[k] = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x[k]->qs + 32 * j));
            transpose8(r, g);
            for (int h = 0; h < 2; ++h) {
                __m256i a[NT];
                for (int t = 0; t < NT; ++t) a[t] = _mm256_setzero_si256();
#pragma GCC unroll 1
                for (int q = 0; q < 8; ++q) {
                    const __m256i wq = h ? _mm256_and_si256(_mm256_srli_epi16(g[q], 4), low) : _mm256_and_si256(g[q], low);
                    for (int t = 0; t < NT; ++t) {
                        int32_t xv;
                        memcpy(&xv, y[t][i].qs + 64 * j + 32 * h + 4 * q, 4);
                        a[t] = _mm256_add_epi16(a[t], _mm256_maddubs_epi16(wq, _mm256_set1_epi32(xv)));
                    }
                }
                for (int t = 0; t < NT; ++t) tot[t] = _mm256_add_epi32(tot[t], _mm256_madd_epi16(a[t], one));
            }
        }
        for (int t = 0; t < NT; ++t) {
            int32_t sum = 0;
            for (int k = 0; k < 16; ++k) sum += y[t][i].bsums[k];
            const float yd = y[t][i].d;
            acc[t] = _mm256_fmadd_ps(_mm256_mul_ps(d8, _mm256_set1_ps(yd)), _mm256_cvtepi32_ps(tot[t]), acc[t]);
            accm[t] = _mm256_fmadd_ps(_mm256_mul_ps(m8, _mm256_set1_ps(-yd)), _mm256_cvtepi32_ps(_mm256_mullo_epi32(mins, _mm256_set1_epi32(sum))), accm[t]);
        }
    }
    for (int t = 0; t < NT; ++t) _mm256_storeu_ps(out + t * os, _mm256_add_ps(acc[t], accm[t]));
}
template <int R> static void dot_any(int64_t nb, const uint8_t * x, bool small, const BlockQ8K * const * y, float * out) {
    if (small) dot_small<R>(nb, reinterpret_cast<const SmallBlock *>(x), y, out);
    else       dot_q4k<R>(nb, reinterpret_cast<const BlockQ4K *>(x), y, out);
}

struct Mul {                           // one CPU matmul; rows are handed out in chunks
    const uint8_t * w;
    bool small;
    int64_t cols, rows;
    std::atomic<int64_t> next{0};
    std::atomic<int> done{0};
    Mul(const uint8_t * w, bool small, int64_t cols, int64_t rows) : w(w), small(small), cols(cols), rows(rows) {}
};

static void op_quantize(ggml_tensor * dst, int ith, int nth, void *) {
    static const auto q8k = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float;
    const auto * x = dst->src[0];
    for (int64_t t = ith; t < x->ne[1]; t += nth)
        q8k(reinterpret_cast<const float *>(static_cast<const uint8_t *>(x->data) + t * x->nb[1]),
            static_cast<uint8_t *>(dst->data) + t * dst->nb[1], x->ne[0]);
}

static void op_mul(ggml_tensor * dst, int, int nth, void * ud) {
    auto & m = *static_cast<Mul *>(ud);
    const auto * xq = dst->src[0];
    const int64_t nt = dst->ne[1], nb = m.cols / 256, chunk = 32;
    const size_t row = nb * (m.small ? sizeof(SmallBlock) : sizeof(BlockQ4K));
    const auto tile = m.small ? tile8_small<8> : tile8<8>;
    const BlockQ8K * y[TMAX];
    for (int64_t t = 0; t < nt; ++t) y[t] = reinterpret_cast<const BlockQ8K *>(static_cast<const uint8_t *>(xq->data) + t * xq->nb[1]);
    // full groups of 8 tokens go through the 8-row tile; the rest through dot_q4k as before
    const int64_t full = m.rows % 8 == 0 ? nt / 8 * 8 : 0;
    float * out = static_cast<float *>(dst->data);
    for (int64_t r0; (r0 = m.next.fetch_add(chunk, std::memory_order_relaxed)) < m.rows;) {
        for (int64_t r = r0; r < std::min(r0 + chunk, m.rows); r += 8)
            for (int64_t t = 0; t < full; t += 8) tile(nb, m.w + r * row, row, y + t, out + t * m.rows + r, m.rows);
        for (int64_t r = r0; r < std::min(r0 + chunk, m.rows); ++r) {
            const auto * x = m.w + r * row;
            float v[4];
            for (int64_t t = full; t < nt; t += 4) {
                const int k = std::min<int64_t>(4, nt - t);
                switch (k) {
                    case 1: dot_any<1>(nb, x, m.small, y + t, v); break;
                    case 2: dot_any<2>(nb, x, m.small, y + t, v); break;
                    case 3: dot_any<3>(nb, x, m.small, y + t, v); break;
                    default: dot_any<4>(nb, x, m.small, y + t, v); break;
                }
                for (int i = 0; i < k; ++i) static_cast<float *>(dst->data)[(t + i) * m.rows + r] = v[i];
            }
        }
    }
    // ggml puts a barrier after every op, so the last thread out can rearm the counter for the next pass
    if (m.done.fetch_add(1) == nth - 1) { m.done.store(0); m.next.store(0); }
}

// CPU attention: one op computes a share per thread, the next merges them (ggml waits for all threads between ops).
static void op_attn_share(ggml_tensor * dst, int ith, int nth, void *) {
    const auto * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * m = dst->src[3];
    GGML_ASSERT(nth <= dst->ne[3] && m->ne[1] <= gqa::MAX_ROWS);
    gqa::partial(static_cast<const float *>(q->data), static_cast<const uint16_t *>(k->data), static_cast<const uint16_t *>(v->data),
                 static_cast<const uint16_t *>(m->data), nullptr, m->ne[0], int(m->ne[1]), 1.0f / std::sqrt(float(HEAD)), ith, nth,
                 reinterpret_cast<float *>(static_cast<char *>(dst->data) + ith * dst->nb[3]));
}
static void op_attn_merge(ggml_tensor * dst, int ith, int nth, void *) {
    const auto * p = dst->src[0];
    const int64_t n = p->ne[1] * p->ne[2];
    gqa::merge(static_cast<const float *>(p->data), nth, n, n * ith / nth, n * (ith + 1) / nth, static_cast<float *>(dst->data));
}

// ---------------------------------------------------------------- engine
struct Seg { ggml_context * ctx = nullptr; ggml_cgraph * g = nullptr; };
struct Plan {
    Seg cpu, gpu;
    std::map<int, Seg> back, read;     // attention over the GPU's copy of the history, by layer: called by the CPU graph; while streaming
    Seg attn[2], ffn[3], tap[NTAP];    // streamed layers: attention (global, sliding), FFN gate, up, down
    std::deque<Mul> muls;
    ~Plan() {
        for (auto & s : {cpu, gpu}) if (s.ctx) ggml_free(s.ctx);
        for (auto & s : attn) if (s.ctx) ggml_free(s.ctx);
        for (auto * m : {&back, &read}) for (auto & [l, s] : *m) if (s.ctx) ggml_free(s.ctx);
        for (auto & s : ffn) if (s.ctx) ggml_free(s.ctx);
        for (auto & s : tap) if (s.ctx) ggml_free(s.ctx);
    }
};
struct Stats { double cpu = 0, gpu = 0, draft = 0, stream = 0; int64_t passes = 0, tokens = 0, drafts = 0; };

struct Side {                          // per-device inputs and KV
    ggml_tensor * pos, * ring, * cell, * mask_ring, * mask_full;
    ggml_tensor * k[NLAYER]{}, * v[NLAYER]{};
};

// Rows of sliding caches, saved before their cells are overwritten. Slot q % cap holds position q if pos says so.
struct History {
    std::vector<ggml_tensor *> caches;
    std::vector<int64_t> pos;
    std::unique_ptr<uint8_t[]> data;    // left uninitialized: pages are only used once rows are saved
    int64_t cap = 0;
    void open(std::vector<ggml_tensor *> t, int64_t n) {
        size_t bytes = 0;
        for (auto * x : t) bytes += x->nb[1] * n;
        caches = std::move(t); cap = n;
        data.reset(new uint8_t[bytes]);
        clear();
    }
    void clear() { pos.assign(cap, -1); }
    bool has(int64_t q) const { return cap && pos[q % cap] == q; }
    void drop_from(int64_t q) { for (auto & p : pos) if (p >= q) p = -1; }
    // copies positions q .. q+n-1 between their cells (from `cell` on, no wrap) and their slots
    void copy(int64_t q, int64_t cell, int64_t n, bool save) {
        while (n > 0) {
            const int64_t slot = q % cap, k = std::min(n, cap - slot);
            uint8_t * d = data.get();
            for (auto * t : caches) {
                const size_t row = t->nb[1];
                if (save) ggml_backend_tensor_get(t, d + slot * row, cell * row, k * row);
                else      ggml_backend_tensor_set(t, d + slot * row, cell * row, k * row);
                d += cap * row;
            }
            if (save) for (int64_t i = 0; i < k; ++i) pos[slot + i] = q + i;
            q += k; cell += k; n -= k;
        }
    }
    // the row of slot q % cap in cache i
    uint8_t * at(size_t i, int64_t q) {
        uint8_t * d = data.get();
        for (size_t j = 0; j < i; ++j) d += cap * caches[j]->nb[1];
        return d + (q % cap) * caches[i]->nb[1];
    }
};

// Lossless compression of half floats, one tensor at a time. The low byte of a value is noise and stored as it is. The high
// byte (sign, exponent, two bits) is entropy coded: channels are sorted into 16 groups by sign and size, each with its own table.
// rANS with 8 interleaved 32-bit states, 16-bit words and 11-bit frequencies.
struct Pack {
    static constexpr int GROUPS = 16, BITS = 11, WAYS = 8;
    static constexpr uint32_t ONE = 1u << BITS, LOW = 1u << 16;
    struct Sym { uint16_t f, c; };

    static void put(std::vector<uint8_t> & o, const void * p, size_t n) { o.insert(o.end(), (const uint8_t *) p, (const uint8_t *) p + n); }

    static void normalize(const uint32_t * count, Sym * t) {
        uint64_t sum = 0;
        for (int i = 0; i < 256; ++i) sum += count[i];
        int64_t left = ONE;
        int best = 0;
        for (int i = 0; i < 256; ++i) {
            t[i].f = count[i] ? std::max<uint64_t>(1, count[i] * (uint64_t) ONE / sum) : 0;
            left -= t[i].f;
            if (count[i] > count[best]) best = i;
        }
        while (left < 0) {                      // too many symbols rounded up to 1: take from the largest
            int m = 0;
            for (int i = 1; i < 256; ++i) if (t[i].f > t[m].f) m = i;
            const int64_t k = std::min<int64_t>(-left, std::max(1, t[m].f / 4));
            t[m].f -= k; left += k;
        }
        t[best].f += left;
        uint16_t c = 0;
        for (int i = 0; i < 256; ++i) { t[i].c = c; c += t[i].f; }
    }

    static void tensor(const uint8_t * s, int64_t n, int w, std::vector<uint8_t> & o) {
        const int64_t N = n * w;
        const size_t start = o.size();
        std::vector<uint32_t> size(w), neg(w);
        for (int64_t i = 0; i < n; ++i) {
            uint16_t r[1024];
            std::memcpy(r, s + 2 * i * w, 2 * w);
            for (int c = 0; c < w; ++c) { size[c] += r[c] >> 8 & 127; neg[c] += r[c] >> 15; }
        }
        std::vector<int> order(w);
        std::vector<uint8_t> group(w);
        for (int c = 0; c < w; ++c) order[c] = c;
        auto sign = [&](int c) { return neg[c] * 10ll > n * 7ll ? 2 : neg[c] * 10ll < n * 3ll ? 0 : 1; };
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return std::make_pair(sign(a), size[a]) < std::make_pair(sign(b), size[b]); });
        for (int i = 0; i < w; ++i) group[order[i]] = i * GROUPS / w;
        std::vector<uint32_t> count(GROUPS * 256), more(GROUPS * 256);
        for (int64_t i = 0; i < n; ++i) for (int c = 0; c < w; c += 2) {      // two tables: equal neighbours do not wait for each other
            ++count[group[c] * 256 + s[2 * (i * w + c) + 1]];
            ++more[group[c + 1] * 256 + s[2 * (i * w + c) + 3]];
        }
        for (size_t i = 0; i < count.size(); ++i) count[i] += more[i];
        std::vector<Sym> sym(GROUPS * 256);
        o.push_back(1);
        for (int c = 0; c < w; c += 2) o.push_back(group[c] | group[c + 1] << 4);
        for (int g = 0; g < GROUPS; ++g) {
            Sym * t = &sym[g * 256];
            normalize(&count[g * 256], t);
            uint8_t used[32] = {};
            for (int i = 0; i < 256; ++i) if (t[i].f) used[i / 8] |= 1 << i % 8;
            put(o, used, 32);
            for (int i = 0; i < 256; ++i) if (t[i].f) {
                if (t[i].f >= 128) o.push_back(128 | t[i].f >> 7);
                o.push_back(t[i].f & 127);
            }
        }
        struct Enc { uint64_t inv; uint32_t max, one; uint16_t f, c; };
        std::vector<Enc> enc(GROUPS * 256);
        for (int i = 0; i < GROUPS * 256; ++i) if (const uint32_t f = sym[i].f)
            enc[i] = {f > 1 ? ~0ull / f + 1 : 0, (uint32_t) (((uint64_t) f << (32 - BITS)) - 1), f > 1 ? 0 : ~0u, sym[i].f, sym[i].c};
        static thread_local std::vector<uint16_t> words;
        words.resize(N + 1);
        uint16_t * p = words.data() + words.size();
        uint32_t x[WAYS];
        const Enc * table[1024];
        for (int c = 0; c < w; ++c) table[c] = &enc[group[c] * 256];
        for (auto & v : x) v = LOW;
        for (int64_t i = n - 1; i >= 0; --i) for (int c = w - WAYS; c >= 0; c -= WAYS) {      // w is a multiple of WAYS
            uint64_t a, b;                                                                      // this row's next 8 high bytes
            std::memcpy(&a, s + 2 * (i * w + c), 8); std::memcpy(&b, s + 2 * (i * w + c) + 8, 8);
            #pragma GCC unroll 8
            for (int k = WAYS - 1; k >= 0; --k) {
                const Enc & t = table[c + k][(k < 4 ? a : b) >> (16 * (k & 3) + 8) & 255];
                const uint32_t v = x[k], out = v > t.max, y = v >> (16 * out);
                p[-1] = v;
                p -= out;
                const uint32_t q = (uint32_t) ((unsigned __int128) t.inv * y >> 64) + (y & t.one);      // y / f
                x[k] = y + t.c + q * (ONE - t.f);
            }
        }
        const uint32_t nw = words.data() + words.size() - p;
        if (o.size() - start + 4 + sizeof x + 2 * (size_t) nw + N >= 1 + 2 * (size_t) N) {
            o.resize(start);
            o.push_back(0);
            put(o, s, 2 * N);
            return;
        }
        put(o, &nw, 4); put(o, x, sizeof x); put(o, p, 2 * (size_t) nw);
        const size_t at = o.size();
        o.resize(at + N);
        for (int64_t i = 0; i < N; ++i) o[at + i] = s[2 * i];
    }

    static int64_t pack(const uint8_t * s, int64_t n, int small, int big, uint8_t * d, int64_t cap) {
        static thread_local std::vector<uint8_t> o;
        int64_t at = 0;
        for (int i = 0; i < small + big; ++i) {
            const int w = i < small ? 256 : 1024;
            o.clear();
            tensor(s, n, w, o);
            s += 2 * n * w;
            if (at + (int64_t) o.size() > cap) return -1;
            std::memcpy(d + at, o.data(), o.size());
            at += o.size();
        }
        return at;
    }

    static bool unpack(const uint8_t * s, int64_t size, int64_t n, int small, int big, uint8_t * d) {
        const uint8_t * end = s + size;
        std::vector<int32_t> slot(GROUPS * ONE);         // frequency: 12 bits, offset: 11, byte: 8
        static const auto order = [] {                   // where the next words go, by the set of states that need one
            std::array<std::array<int32_t, 8>, 256> t{};
            for (int m = 0; m < 256; ++m) for (int i = 0, k = 0; i < 8; ++i) if (m >> i & 1) t[m][i] = k++;
            return t;
        }();
        for (int i = 0; i < small + big; ++i) {
            const int w = i < small ? 256 : 1024;
            const int64_t N = n * w;
            if (end - s < 1) return false;
            if (*s++ == 0) {
                if (end - s < 2 * N) return false;
                std::memcpy(d, s, 2 * N); s += 2 * N; d += 2 * N;
                continue;
            }
            if (s[-1] != 1 || end - s < w / 2) return false;
            uint32_t base[1024];
            for (int c = 0; c < w; ++c) base[c] = (s[c / 2] >> (c % 2 * 4) & 15) * ONE;
            s += w / 2;
            for (int g = 0; g < GROUPS; ++g) {
                if (end - s < 32) return false;
                const uint8_t * used = s;
                s += 32;
                uint32_t c = 0;
                for (int v = 0; v < 256; ++v) if (used[v / 8] >> v % 8 & 1) {
                    if (end - s < 2) return false;
                    uint32_t f = *s++;
                    if (f >= 128) f = (f & 127) << 7 | *s++;
                    if (!f || c + f > ONE) return false;
                    for (uint32_t k = 0; k < f; ++k) slot[g * ONE + c + k] = f | k << 12 | (uint32_t) v << 23;
                    c += f;
                }
                if (c != ONE) return false;
            }
            uint32_t nw, x[WAYS];
            if (end - s < (int64_t) (4 + sizeof x)) return false;
            std::memcpy(&nw, s, 4); std::memcpy(x, s + 4, sizeof x); s += 4 + sizeof x;
            if (end - s < 2 * (int64_t) nw + N) return false;
            const uint8_t * p = s, * stop = s + 2 * (size_t) nw, * lo = stop;
            for (int64_t q = 0; q < N; q += w) for (int c = 0; c < w; c += WAYS) {
                if (stop - p < 2 * WAYS) {                                              // near the end: check every word
                    for (int k = 0; k < WAYS; ++k) {
                        const uint32_t e = slot[base[c + k] + (x[k] & (ONE - 1))];
                        x[k] = (e & 4095) * (x[k] >> BITS) + (e >> 12 & (ONE - 1));
                        if (x[k] < LOW) { if (p == stop) return false; uint16_t v; std::memcpy(&v, p, 2); p += 2; x[k] = x[k] << 16 | v; }
                        d[2 * (q + c + k)] = lo[q + c + k]; d[2 * (q + c + k) + 1] = e >> 23;
                    }
                    continue;
                }
                const __m256i old = _mm256_loadu_si256((const __m256i *) x);
                const __m256i at = _mm256_add_epi32(_mm256_loadu_si256((const __m256i *) (base + c)), _mm256_and_si256(old, _mm256_set1_epi32(ONE - 1)));
                const __m256i e = _mm256_i32gather_epi32(slot.data(), at, 4);
                __m256i v = _mm256_add_epi32(_mm256_mullo_epi32(_mm256_and_si256(e, _mm256_set1_epi32(4095)), _mm256_srli_epi32(old, BITS)),
                                             _mm256_and_si256(_mm256_srli_epi32(e, 12), _mm256_set1_epi32(ONE - 1)));
                const __m256i need = _mm256_cmpeq_epi32(_mm256_srli_epi32(v, 16), _mm256_setzero_si256());
                const int m = _mm256_movemask_ps(_mm256_castsi256_ps(need));
                const __m256i next = _mm256_permutevar8x32_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *) p)),
                                                                 _mm256_loadu_si256((const __m256i *) order[m].data()));
                v = _mm256_blendv_epi8(v, _mm256_or_si256(_mm256_slli_epi32(v, 16), next), need);
                p += 2 * __builtin_popcount(m);
                _mm256_storeu_si256((__m256i *) x, v);
                const __m256i b = _mm256_srli_epi32(e, 23);
                const __m128i h = _mm_packus_epi32(_mm256_castsi256_si128(b), _mm256_extracti128_si256(b, 1));
                const __m128i l = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i *) (lo + q + c)));
                _mm_storeu_si128((__m128i *) (d + 2 * (q + c)), _mm_or_si128(l, _mm_slli_epi16(h, 8)));
            }
            for (auto v : x) if (v != LOW) return false;
            if (p != stop) return false;
            s = lo + N; d += 2 * N;
        }
        return s == end;
    }
};

struct Engine {
    std::unique_ptr<File> f, fd;
    ggml_backend_t gpu = nullptr, cpu = nullptr;
    ggml_backend_t dma = nullptr;                                          // a second queue on the same GPU, for copying weights
    ggml_backend_event_t ready[2] = {}, unused[2] = {}, layer_done[2] = {};     // per half of the staging area; per layer
    ggml_threadpool * tp = nullptr;
    ggml_context * wctx = nullptr, * cwctx = nullptr, * gctx = nullptr, * cctx = nullptr, * stctx = nullptr;
    ggml_backend_buffer_t wbuf = nullptr, cwbuf = nullptr, gbuf = nullptr, cbuf = nullptr;
    ggml_gallocr_t galloc = nullptr, calloc_ = nullptr;
    size_t gsize = 0, csize = 0;
    std::map<std::string, ggml_tensor *> w, cw, dw;
    // CPU layers as small blocks, by the address of the original. On their way to the GPU they are expanded in `slots`.
    std::map<const void *, const SmallBlock *> small;
    uint8_t * smallmem = nullptr;
    size_t smallsize = 0;
    static constexpr int    NSLOT = 4;
    static constexpr size_t SLOT = (size_t(8) << 20) / sizeof(BlockQ4K);    // blocks
    ggml_backend_buffer_t slots = nullptr;
    ggml_backend_event_t copied[NSLOT] = {};
    int slot = 0;
    int n_cpu, n_ctx, batch_cap;
    int64_t ring;                      // cells of the sliding caches
    bool fast, has_draft;              // fast: our CPU kernels, otherwise ggml's
    int n_threads = 0, own_cpu = -1;    // own_cpu: where the calling thread computes, -1 if ggml sees to it

    Side G, H;                         // GPU, host
    ggml_tensor * h_in, * h_out, * h_tap;                                  // host
    ggml_tensor * g_in, * feat, * ids, * logits;                           // GPU
    ggml_tensor * d_emb, * d_pos, * d_cell, * d_mask, * d_k[DLAYER]{}, * d_v[DLAYER]{}, * d_cand, * d_unary, * d_gate;

    ggml_tensor * stage, * s_act, * s_k, * s_v;                            // streamed layers
    std::map<std::string, ggml_tensor *> sw;                               // their weights, placed in `stage`

    std::vector<int64_t> ring_pos, full_pos, dring_pos;                    // position held by each cell, -1 if empty
    // ---- automatic use of the GPU memory
    static constexpr int NGLOBAL = NLAYER / 4, LOOK_MIN = 4;    // rows per pass below which the GPU takes a slow path
    struct Look { Engine * e; int l; int64_t T; ggml_cgraph * g; };
    bool automatic = false, tail_old = false, cut = false;      // tail_old: the rings of the GPU's layers; cut: the chat may have become shorter
    int most = 0, held = 0;                                     // layers the GPU can take; global layers with a copy of their history
    int64_t held_cap = 0, held_upto = 0;                        // positions that fit, and how many are up to date
    // ggml may add up attention in 16 bits, which loses more the longer the chat is. Such a card takes over the CPU's part only
    // up to LOOK_FAR positions: no loss was found at 31,000 tokens, but one at 129,000.
    static constexpr int64_t LOOK_FAR = 32768;
    static constexpr double LOOK_ERROR = 0.02;
    double look_error = 0;
    bool precise() const { return look_error <= LOOK_ERROR; }
    size_t unit = 0, flex_size = 0;                             // one layer with its ring; all of the shared memory
    ggml_backend_buffer_t flex = nullptr, sbuf = nullptr;
    ggml_context * fctx = nullptr, * hctx = nullptr, * sctx = nullptr;
    ggml_tensor * hk[NLAYER]{}, * hv[NLAYER]{}, * tk[NLAYER]{}, * tv[NLAYER]{}, * look_q = nullptr, * look_y = nullptr;
    std::deque<Look> looks;
    std::vector<uint8_t> enc;
    History past, dpast;               // rows that left the sliding rings of the target and the drafter
    std::map<std::tuple<int, int, int, int64_t, int64_t>, std::unique_ptr<Plan>> plans;
    int64_t n_past = 0, last = 0;
    Stats st;
    // Once graph setup or execution has started, an exception can invalidate
    // scratch pointers or leave partial KV writes. Reset alone is not recovery.
    bool needs_reopen = false;
    float * dprobs = nullptr;           // optional: drafter top probability per step (wmg_draft_p)
    struct GraphOperation {
        bool & failed;
        const int depth = std::uncaught_exceptions();
        ~GraphOperation() noexcept {
            if (std::uncaught_exceptions() > depth) failed = true;
        }
    };

    // Finish constructing the owner before acquiring resources. If loading,
    // allocation or graph reservation throws, ~Engine releases the partial set.
    Engine() = default;
    Engine(const char * model, const char * drafter, const char * plugins, int ctx, int threads, int cpu_layers, bool fast_, int batch = 128)
        : Engine() {
        n_cpu = cpu_layers;
        n_ctx = ctx;
        batch_cap = batch;
        fast = fast_;
        has_draft = drafter && *drafter;
        if (ctx < 1 || ctx > 131072) fail("context must be 1..131072");
        if (cpu_layers < 0 || cpu_layers > NLAYER) fail("CPU layers must be 1..52, or 0 to choose by itself");
        automatic = !cpu_layers;
        if (automatic) n_cpu = NLAYER;
        if (threads < 0 || threads > 64) fail("bad thread count");
        const auto cpus = allowed_cpus(), cores = real_cores("/sys/devices/system/cpu", cpus);
        if (!threads) {
            const int quota = cpu_quota("/sys/fs/cgroup/cpu.max");
            threads = std::clamp<int>(cores.empty() ? cpus.size() : cores.size(), 1, quota ? std::min(quota, 64) : 64);
        }
        n_threads = threads;
        if (batch_cap < 128 || batch_cap > TMAX) fail("prefill batch must be 128..224");
        // A batch writes all its rows before attention. Preserve the entire
        // previous window even if every candidate is subsequently rejected.
        ring = std::min<int64_t>(pad(n_ctx + batch_cap), WINDOW + batch_cap);
        ggml_backend_load_all_from_path(plugins);
        ggml_cpu_init();
        f = std::make_unique<File>(model);
        check_model();
        if (has_draft) { fd = std::make_unique<File>(drafter); check_drafter(); }
        gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
        if (gpu) if (auto * dev = ggml_backend_get_device(gpu)) {
            bool events = true;
            for (auto * e : {ready, unused, layer_done}) for (int i = 0; i < 2; ++i) events &= (e[i] = ggml_backend_event_new(dev)) != nullptr;
            for (auto & e : copied) events &= (e = ggml_backend_event_new(dev)) != nullptr;
            if (events) dma = ggml_backend_dev_init(dev, nullptr);         // else everything uses one queue, in order
        }
        if (!gpu) fail("no GPU backend");
        cpu = ggml_backend_cpu_init();
        auto tpp = ggml_threadpool_params_default(threads);
        const char * pin = std::getenv("WAYRA_PIN_THREADS");
        if (size_t(threads) <= cores.size() && cores[threads - 1] < GGML_MAX_N_THREADS && !(pin && !std::strcmp(pin, "0"))) {
            for (int i = 0; i < threads; ++i) tpp.cpumask[cores[i]] = true;
            tpp.strict_cpu = true;                                     // one thread per CPU
        }
        {
            OnCpu keep;
            tp = ggml_threadpool_new(&tpp);
            // without OpenMP, ggml ties the calling thread down here and not again for each graph
            if (const auto now = allowed_cpus(); tpp.strict_cpu && now.size() == 1) own_cpu = now[0];
        }
        if (!cpu || !tp) fail("cannot start the CPU backend");
        ggml_backend_cpu_set_n_threads(cpu, threads);
        ggml_backend_cpu_set_threadpool(cpu, tp);
        load_weights();
        make_state();
        if (automatic) share_out();
        else {
            stream_cache(std::max(ring, pad(n_ctx)));
            allocators();
            reserve();
        }
        reset();
    }
    ~Engine() {
        for (auto b : {dma, gpu}) if (b) ggml_backend_synchronize(b);
        plans.clear();
        for (auto a : {galloc, calloc_}) if (a) ggml_gallocr_free(a);
        if (smallmem) munmap(smallmem, smallsize);
        for (auto b : {flex, sbuf, wbuf, cwbuf, gbuf, cbuf, slots}) if (b) ggml_backend_buffer_free(b);
        for (auto c : {fctx, hctx, sctx, wctx, cwctx, gctx, cctx, stctx}) if (c) ggml_free(c);
        if (cpu) ggml_backend_free(cpu);
        if (tp) ggml_threadpool_free(tp);
        for (auto * e : {ready, unused, layer_done}) for (int i = 0; i < 2; ++i) if (e[i]) ggml_backend_event_free(e[i]);
        for (auto e : copied) if (e) ggml_backend_event_free(e);
        if (dma) ggml_backend_free(dma);
        if (gpu) ggml_backend_free(gpu);
    }

    static int64_t pad(int64_t n) { return (n + 255) / 256 * 256; }

    void check_model() {
        f->expect_arch("muse-glimmer");
        const std::pair<const char *, double> want[] = {
            {"block_count", NLAYER}, {"embedding_length", N}, {"feed_forward_length", NFF}, {"attention.head_count", NHEAD},
            {"attention.head_count_kv", NKV}, {"attention.key_length", HEAD}, {"attention.value_length", HEAD},
            {"rope.dimension_count", HEAD}, {"rope.freq_base_swa", ROPE}, {"attention.sliding_window", WINDOW},
            {"attention.layer_norm_rms_epsilon", EPS}, {"final_logit_softcapping", SOFTCAP}, {"logit_scale", LOGIT_SCALE}};
        for (auto & [k, v] : want) f->expect(std::string("muse-glimmer.") + k, v);
        const int64_t id = gguf_find_key(f->g, "muse-glimmer.attention.sliding_window_pattern");
        if (id < 0 || gguf_get_arr_type(f->g, id) != GGUF_TYPE_BOOL || gguf_get_arr_n(f->g, id) != size_t(NLAYER)) fail("bad window pattern");
        const auto * p = static_cast<const int8_t *>(gguf_get_arr_data(f->g, id));
        for (int l = 0; l < NLAYER; ++l) if (bool(p[l]) != sliding(l)) fail("unsupported window pattern");
        for (int l = 0; l < NLAYER; ++l) for (const char * n : {"attn_q", "attn_k", "attn_v", "attn_gate", "attn_output", "ffn_gate", "ffn_up", "ffn_down"})
            if (f->info(name(l, n))->type != GGML_TYPE_Q4_K) fail("expected Q4_K layer weights");
        auto * e = f->info("token_embd.weight");
        if (e->ne[0] != N || e->ne[1] != VOCAB) fail("bad token embedding shape");
    }
    void check_drafter() {
        fd->expect_arch("dflash");
        const std::pair<const char *, double> want[] = {
            {"block_count", DLAYER}, {"embedding_length", N}, {"feed_forward_length", NFF}, {"attention.head_count", NHEAD},
            {"attention.head_count_kv", DKV}, {"attention.key_length", HEAD}, {"rope.freq_base", ROPE}, {"block_size", DMAX},
            {"attention.layer_norm_rms_epsilon", EPS}, {"conv_kernel_size", 2}, {"conv_group_size", GROUP},
            {"selector_rank", RANK}, {"selector_top_k", TOPK}, {"attention.sliding_window", WINDOW}};
        for (auto & [k, v] : want) fd->expect(std::string("dflash.") + k, v);
        fd->expect("tokenizer.ggml.mask_token_id", MASK_TOKEN);
        const int64_t id = gguf_find_key(fd->g, "dflash.target_layers");
        if (id < 0 || gguf_get_arr_n(fd->g, id) != size_t(NTAP)) fail("bad drafter target layers");
        const auto * p = static_cast<const int32_t *>(gguf_get_arr_data(fd->g, id));
        for (int i = 0; i < NTAP; ++i) if (p[i] != TAPS[i]) fail("unsupported drafter target layers");
        for (const char * k : {"dflash.logit_scale", "dflash.final_logit_softcapping", "dflash.embedding_scale"})
            if (gguf_find_key(fd->g, k) >= 0) fail(std::string("unsupported drafter setting ") + k);
        for (const char * n : {"selector_predecessor.weight", "selector_successor.weight"}) {
            auto * t = fd->info(n);
            if (t->ne[0] != RANK || t->ne[1] != VOCAB) fail("bad drafter selector shape");
        }
    }
    static std::string name(int l, const std::string & n) { return "blk." + std::to_string(l) + "." + n + ".weight"; }

    // Through a small buffer: the driver may keep the source pages of a copy in memory for as long as the process lives.
    // tensor_set waits for the copy, so the buffer can be reused; tensor_set_async would not.
    static void upload(ggml_tensor * t, const uint8_t * d) {
        std::vector<uint8_t> piece(size_t(4) << 20);
        const size_t n = ggml_nbytes(t);
        for (size_t i = 0, k; i < n; i += k) {
            k = std::min(n - i, piece.size());
            memcpy(piece.data(), d + i, k);
            ggml_backend_tensor_set(t, piece.data(), i, k);
        }
        drop_pages(d, n);       // the card has its own copy now
    }
    void load_weights() {
        const int n = gguf_get_n_tensors(f->g), nd = has_draft ? gguf_get_n_tensors(fd->g) : 0;
        wctx  = ggml_init({ggml_tensor_overhead() * (n + nd + 1), nullptr, true});
        cwctx = ggml_init({ggml_tensor_overhead() * (n + 1), nullptr, true});
        cwbuf = ggml_backend_cpu_buffer_from_ptr(f->base, f->size);
        if (!cwbuf) fail("cannot map the model for the CPU");
        ggml_backend_buffer_set_usage(cwbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for (int i = 0; i < n; ++i) {
            const std::string nm = gguf_get_tensor_name(f->g, i);
            int l = NLAYER;
            if (nm.rfind("blk.", 0) == 0) l = atoi(nm.c_str() + 4);
            else if (nm != "output.weight" && nm != "output_norm.weight") continue;
            auto * t = ggml_dup_tensor(l < n_cpu ? cwctx : wctx, f->info(nm));
            ggml_set_name(t, nm.c_str());
            (l < n_cpu ? cw : w)[nm] = t;
            if (l < n_cpu && ggml_backend_tensor_alloc(cwbuf, t, f->data(nm)) != GGML_STATUS_SUCCESS) fail("cannot place " + nm);
        }
        for (int i = 0; i < nd; ++i) {
            const std::string nm = gguf_get_tensor_name(fd->g, i);
            if (nm.rfind("selector_predecessor", 0) == 0 || nm.rfind("selector_successor", 0) == 0) continue;   // read on the host
            dw[nm] = ggml_dup_tensor(wctx, fd->info(nm));
            ggml_set_name(dw[nm], ("draft." + nm).c_str());
        }
        wbuf = ggml_backend_alloc_ctx_tensors(wctx, gpu);
        if (!wbuf) fail("not enough VRAM for the weights; use more CPU layers");
        ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for (auto & [nm, t] : w)  upload(t, f->data(nm));
        for (auto & [nm, t] : dw) upload(t, fd->data(nm));
        if (!automatic) shrink_layers(n_cpu);
    }
    // Replaces the CPU layers' matrices by small blocks. A matrix with a block that would not come back exactly stays as it is.
    void shrink_layers(int below) {
        const char * keep = std::getenv("WAYRA_SMALL_BLOCKS");
        if (!fast || (keep && !std::strcmp(keep, "0"))) return;
        const auto wanted = [&](const std::string & nm, ggml_tensor * t) { return t->type == GGML_TYPE_Q4_K && atoi(nm.c_str() + 4) < below; };
        const auto bytes = [](ggml_tensor * t) { return GGML_PAD(ggml_nelements(t) / 256 * sizeof(SmallBlock), 64); };
        for (auto & [nm, t] : cw) if (wanted(nm, t)) smallsize += bytes(t);
        // The file's pages can be dropped when memory runs short, small blocks only swapped: keep the file if it would be tight.
        if (const size_t have = available_memory(); have && have < smallsize + (size_t(2) << 30)) { smallsize = 0; return; }
        void * m = mmap(nullptr, smallsize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (m == MAP_FAILED) fail("not enough memory for the CPU layers");
        smallmem = static_cast<uint8_t *>(m);
        madvise(m, smallsize, MADV_HUGEPAGE);          // fewer address lookups; only a hint
        auto * p = smallmem;
        for (auto & [nm, t] : cw) if (wanted(nm, t)) {
            const int64_t n = ggml_nelements(t) / 256;
            const auto * x = static_cast<const BlockQ4K *>(t->data);
            auto * s = reinterpret_cast<SmallBlock *>(p);
            std::atomic<bool> exact{true};
            std::vector<std::future<void>> pool;       // waits for its threads even if starting one fails
            const auto part = [&, x, s](int i) {
                for (int64_t b = n * i / n_threads; b < n * (i + 1) / n_threads; ++b) {
                    BlockQ4K back;
                    shrink(x[b], s[b]);
                    expand(s[b], back);
                    if (memcmp(&back, x + b, sizeof back)) { exact = false; return; }
                }
            };
            for (int i = 1; i < n_threads; ++i) pool.push_back(std::async(std::launch::async, part, i));
            part(0);
            for (auto & th : pool) th.get();
            if (!exact) continue;
            small[t->data] = s;
            p += bytes(t);
            // Out of the file cache too: with both copies in memory the system would start to swap.
            if (const auto [i, j] = drop_pages(x, ggml_nbytes(t)); j > i)
                posix_fadvise(f->fd, static_cast<const uint8_t *>(t->data) - f->base + i, j - i, POSIX_FADV_DONTNEED);
        }
        if (small.empty()) return;
        auto * type = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(gpu));
        slots = ggml_backend_buft_alloc_buffer(type ? type : ggml_backend_cpu_buffer_type(), NSLOT * SLOT * sizeof(BlockQ4K));
        if (!slots) fail("not enough memory for the copy buffers");
    }
    // Copies a matrix of a CPU layer to the GPU through queue q, in order with what is already queued there.
    void to_gpu(ggml_backend_t q, ggml_tensor * dst, const ggml_tensor * src) {
        const auto it = small.find(src->data);
        if (it == small.end()) return ggml_backend_tensor_set_async(q, dst, src->data, 0, ggml_nbytes(dst));
        const size_t n = ggml_nelements(src) / 256;
        for (size_t b = 0, k; b < n; b += k, slot = (slot + 1) % NSLOT) {
            k = std::min(n - b, SLOT);
            if (dma) ggml_backend_event_synchronize(copied[slot]);      // its previous copy may still be under way; returns at once if there was none
            else if (!slot) ggml_backend_synchronize(q);
            auto * x = static_cast<BlockQ4K *>(ggml_backend_buffer_get_base(slots)) + slot * SLOT;
            for (size_t i = 0; i < k; ++i) expand(it->second[b + i], x[i]);
            ggml_backend_tensor_set_async(q, dst, x, b * sizeof *x, k * sizeof *x);
            if (dma) ggml_backend_event_record(copied[slot], q);
        }
    }

    void side(Side & s, ggml_context * c, int l0, int l1) {
        s.pos  = ggml_new_tensor_1d(c, GGML_TYPE_I32, batch_cap);
        s.ring = ggml_new_tensor_1d(c, GGML_TYPE_I32, batch_cap);
        s.cell = ggml_new_tensor_1d(c, GGML_TYPE_I32, batch_cap);
        s.mask_ring = ggml_new_tensor_1d(c, GGML_TYPE_F16, ring * batch_cap);
        s.mask_full = ggml_new_tensor_1d(c, GGML_TYPE_F16, pad(n_ctx) * batch_cap);
        for (int l = l0; l < l1; ++l) for (auto ** t : {&s.k[l], &s.v[l]})
            *t = ggml_new_tensor_2d(c, GGML_TYPE_F16, HEAD * NKV, sliding(l) ? ring : pad(n_ctx));
    }
    // Weights of one streamed layer in four parts. Parts 0 and 2 use one half of the staging area, 1 and 3 the other, so that
    // the next part can be copied while the GPU computes the current one.
    static const std::vector<std::vector<const char *>> & parts() {
        static const std::vector<std::vector<const char *>> p = {
            {"attn_norm", "attn_q", "attn_k", "attn_v", "attn_gate", "attn_output", "attn_q_norm", "attn_k_norm", "post_attention_norm"},
            {"ffn_norm", "ffn_gate"}, {"ffn_up"}, {"post_ffw_norm", "ffn_down"}};
        return p;
    }
    size_t stage_layout(bool place) {
        const size_t align = ggml_backend_buft_get_alignment(ggml_backend_get_default_buffer_type(gpu));
        const size_t keep = GGML_PAD(N * sizeof(float), align);      // ffn_norm, also used by part 2, stays while part 3 arrives
        size_t half[2] = {};
        for (int pass = 0; pass < 1 + place; ++pass) {
            if (pass) stctx = ggml_init({ggml_tensor_overhead() * 32, nullptr, true});
            for (size_t i = 0; i < parts().size(); ++i) {
                size_t off = i == 3 ? keep : 0;
                for (const char * n : parts()[i]) {
                    auto * src = f->info(name(0, n));
                    if (pass) {
                        auto * t = sw[n] = ggml_dup_tensor(stctx, src);
                        if (ggml_backend_tensor_alloc(gbuf, t, static_cast<uint8_t *>(stage->data) + (i % 2 ? half[0] : 0) + off) != GGML_STATUS_SUCCESS)
                            fail("cannot place the staging area");
                    }
                    off += GGML_PAD(ggml_backend_buft_get_alloc_size(ggml_backend_get_default_buffer_type(gpu), src), align);
                }
                half[i % 2] = std::max(half[i % 2], off);
            }
        }
        return half[0] + half[1];
    }
    void stream_cache(int64_t rows) {       // history of one streamed layer, sent to the GPU for each batch
        sctx = ggml_init({ggml_tensor_overhead() * 4, nullptr, true});
        for (auto ** t : {&s_k, &s_v}) *t = ggml_new_tensor_2d(sctx, GGML_TYPE_F16, HEAD * NKV, rows);
        sbuf = ggml_backend_alloc_ctx_tensors(sctx, gpu);
        if (!sbuf) fail("not enough VRAM for the decode state");
        ggml_backend_buffer_clear(sbuf, 0);
    }
    void allocators() {
        for (auto a : {galloc, calloc_}) if (a) ggml_gallocr_free(a);
        gsize = csize = 0;
        galloc  = ggml_gallocr_new(ggml_backend_get_default_buffer_type(gpu));
        calloc_ = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
        if (!galloc || !calloc_) fail("cannot create graph allocators");
    }
    size_t free_vram() {
        ggml_backend_synchronize(gpu);
        size_t have = 0, total = 0;
        ggml_backend_dev_memory(ggml_backend_get_device(gpu), &have, &total);
        return have;
    }
    // One fixed-width history tensor per K or V slot. Backends can add bytes
    // beyond ggml_nbytes(), and can write those bytes when a tensor is placed.
    struct HistorySlots {
        const ggml_backend_buffer_type_t type;
        const size_t align = ggml_backend_buft_get_alignment(type);
        std::unique_ptr<ggml_context, decltype(&ggml_free)> shape{
            ggml_init({ggml_tensor_overhead(), nullptr, true}), ggml_free};

        size_t stride(int64_t cap) {
            if (!shape) fail("cannot size the GPU history");
            ggml_reset(shape.get());
            const auto * t = ggml_new_tensor_2d(shape.get(), GGML_TYPE_Q8_0, HEAD * NKV, cap);
            return GGML_PAD(ggml_backend_buft_get_alloc_size(type, t), align);
        }
        size_t pair_bytes(int64_t cap) { return 2 * stride(cap); }
    };
    // Mean difference between the GPU's attention over a long made-up history and the exact routine of the CPU.
    double compare_look() {
        constexpr int64_t CELLS = 65536, R = 4;
        std::vector<float> q(R * NHEAD * HEAD), y(q.size()), want(q.size()), part(R * NHEAD * gqa::PART), x(HEAD * NKV);
        std::vector<ggml_fp16_t> kv[2];
        const size_t row = ggml_row_size(GGML_TYPE_Q8_0, HEAD * NKV);
        std::vector<uint8_t> small_kv[2];
        uint32_t seed = 1;
        const auto next = [&] { seed = seed * 1664525u + 1013904223u; return float(seed >> 8) / float(1 << 24) * 2 - 1; };       // -1 .. 1
        for (auto & v : q) v = 1.7f * next();
        for (int j = 0; j < 2; ++j) {
            kv[j].resize(CELLS * HEAD * NKV); small_kv[j].resize(CELLS * row);
            for (int64_t i = 0; i < CELLS; ++i) {
                for (auto & v : x) v = j ? 1 + next() : 1.7f * next();
                ggml_fp32_to_fp16_row(x.data(), kv[j].data() + i * HEAD * NKV, HEAD * NKV);
                to_held(reinterpret_cast<const uint8_t *>(kv[j].data() + i * HEAD * NKV), 1, small_kv[j].data() + i * row);
            }
        }
        const std::vector<ggml_fp16_t> mask(CELLS * R, 0);
        gqa::partial(q.data(), kv[0].data(), kv[1].data(), mask.data(), nullptr, CELLS, R, 1.0f / std::sqrt(float(HEAD)), 0, 1, part.data());
        gqa::merge(part.data(), 1, R * NHEAD, 0, R * NHEAD, want.data());
        struct Free { ggml_context * c = nullptr; ggml_backend_buffer_t b = nullptr; ~Free() { if (b) ggml_backend_buffer_free(b); if (c) ggml_free(c); } } own;
        own.c = c = ggml_init({ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true});
        T = R;
        auto * tq = ggml_new_tensor_3d(c, GGML_TYPE_F32, HEAD, NHEAD, R), * k = ggml_new_tensor_2d(c, GGML_TYPE_Q8_0, HEAD * NKV, CELLS), * v = ggml_dup_tensor(c, k);
        auto * m = ggml_new_tensor_1d(c, GGML_TYPE_F16, CELLS * R), * out = look(tq, k, v, m, CELLS);
        auto * graph = ggml_new_graph(c);
        ggml_build_forward_expand(graph, out);
        own.b = ggml_backend_alloc_ctx_tensors(c, gpu);
        if (!own.b) fail("not enough VRAM for the decode state");
        set(tq, q.data(), ggml_nbytes(tq)); set(k, small_kv[0].data(), ggml_nbytes(k)); set(v, small_kv[1].data(), ggml_nbytes(v)); set(m, mask.data(), ggml_nbytes(m));
        if (ggml_backend_graph_compute(gpu, graph) != GGML_STATUS_SUCCESS) fail("GPU graph failed");
        ggml_backend_tensor_get(out, y.data(), 0, sizeof(float) * y.size());
        double sum = 0;
        for (size_t i = 0; i < y.size(); i += HEAD) {
            double d = 0, z = 0;
            for (int64_t j = 0; j < HEAD; ++j) { d += std::pow(double(y[i + j]) - want[i + j], 2); z += std::pow(double(want[i + j]), 2); }
            sum += std::sqrt(d / z);
        }
        return std::isfinite(sum) ? sum / (R * NHEAD) : 1;
    }
    // How many histories a chat of n positions needs on the GPU: all, or only those of the k layers that run there.
    bool all_held(int64_t n) const { return precise() || n <= LOOK_FAR; }
    // Takes the GPU memory that is free now, except for a reserve for other programs, and builds what the largest graphs need.
    void share_out() {
        const char * mib = std::getenv("WAYRA_SPARE_VRAM_MIB");
        char * end = nullptr;
        const long wish = mib && *mib ? std::strtol(mib, &end, 10) : 256;
        if (wish < 0 || wish > 1 << 20 || (end && *end)) fail("WAYRA_SPARE_VRAM_MIB must be a whole number of MiB");
        const size_t spare = size_t(wish) << 20, step = size_t(8) << 20;
        auto * type = ggml_backend_get_default_buffer_type(gpu);
        const size_t align = ggml_backend_buft_get_alignment(type);
        const auto size = [&](const ggml_tensor * t) { return GGML_PAD(ggml_backend_buft_get_alloc_size(type, t), align); };
        const size_t ring_bytes = GGML_PAD(ggml_row_size(GGML_TYPE_F16, HEAD * NKV) * ring, align);
        const int64_t full = pad(n_ctx);
        HistorySlots history{type};
        const size_t all_history = NGLOBAL * history.pair_bytes(full);
        const size_t least = NGLOBAL * history.pair_bytes(std::min<int64_t>(full, 4096));
        look_error = full > LOOK_FAR ? compare_look() : 0;
        unit = 2 * ring_bytes;
        for (auto & [nm, t] : cw) if (atoi(nm.c_str() + 4) == NLAYER - 1) unit += size(t);
        size_t scratch = size_t(64) << 20;
        for (int turn = 0;; ++turn) {
            const size_t have = free_vram(), taken = spare + scratch, room = have > taken ? have - taken : 0;
            const auto rest = [&](int64_t rows) { const size_t b = 2 * ggml_row_size(GGML_TYPE_F16, HEAD * NKV) * rows; return room > b ? room - b : 0; };
            const bool all = all_held(full) && rest(ring) >= all_history;       // then no history has to be sent while streaming
            flex_size = std::min(all ? rest(ring) : rest(std::max(ring, full)), unit * (NLAYER - 1) + all_history) / align * align;
            stream_cache(all ? ring : std::max(ring, full));
            most = flex_size > least ? std::min<int>((flex_size - least) / unit, NLAYER - 1) : 0;
            if (flex_size) {
                flex = ggml_backend_buft_alloc_buffer(type, flex_size);
                if (!flex) fail("not enough VRAM; close other programs that use the GPU");
                ggml_backend_buffer_set_usage(flex, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                ggml_backend_buffer_clear(flex, 0);
            }
            fctx = ggml_init({ggml_tensor_overhead() * (most * 24 + 1), nullptr, true});
            for (int l = NLAYER - most; l < NLAYER; ++l) {         // layers from the end of the memory, the history from its start
                auto * at = static_cast<uint8_t *>(ggml_backend_buffer_get_base(flex)) + flex_size - (NLAYER - l) * unit;
                const auto put = [&](ggml_tensor * t) {
                    if (ggml_backend_tensor_alloc(flex, t, at) != GGML_STATUS_SUCCESS) fail("cannot place a layer on the GPU");
                    at += size(t);
                };
                const std::string b = "blk." + std::to_string(l) + ".";
                for (auto & [nm, t] : cw) if (nm.rfind(b, 0) == 0) { w[nm] = ggml_dup_tensor(fctx, t); ggml_set_name(w[nm], nm.c_str()); put(w[nm]); }
                // the ring, or room for the exact new rows of a global layer on their way to the host
                for (auto ** t : sliding(l) ? std::array{&G.k[l], &G.v[l]} : std::array{&tk[l], &tv[l]}) { *t = ggml_new_tensor_2d(fctx, GGML_TYPE_F16, HEAD * NKV, sliding(l) ? ring : batch_cap); put(*t); }
            }
            allocators();
            reserve();
            const size_t left = free_vram();
            if (left + step >= spare || turn == 3 || !flex) break;
            scratch += spare - left + step;
            if (hctx) ggml_free(hctx);
            for (auto b : {flex, sbuf}) ggml_backend_buffer_free(b);
            for (auto c : {fctx, sctx}) ggml_free(c);
            flex = sbuf = nullptr; fctx = sctx = hctx = nullptr; held = 0; n_cpu = NLAYER;
            for (auto it = w.begin(); it != w.end();) it = it->first.rfind("blk.", 0) == 0 ? w.erase(it) : std::next(it);
        }
        held = 0; n_cpu = NLAYER;                  // nothing has been copied yet
        shrink_layers(NLAYER - most);
        place(1, true);
    }
    // Shares the memory out for a chat of n positions. The history goes first: it saves more time per MiB than a layer does.
    void place(int64_t n, bool fill) {
        const int64_t full = pad(n_ctx);
        n = std::min<int64_t>(n, n_ctx);
        const bool all = all_held(n);
        const int64_t far = all && !precise() ? std::min(full, LOOK_FAR) : full;      // imprecise copies end there
        int k = 0, h = 0;
        int64_t cap = far;
        size_t stride = 0;
        if (flex) {
            HistorySlots history{ggml_backend_buffer_get_type(flex)};
            const int64_t need = pad(n);
            const size_t need_bytes = history.pair_bytes(need);
            for (k = most;; --k) {
                const size_t room = flex_size - k * unit;
                h = all ? NGLOBAL : k / 4 + (k % 4 > 0);              // every fourth layer, counted from the last
                if (!h) break;
                const size_t per_history = room / h;
                if (need_bytes <= per_history) {
                    // Find the largest fitting capacity in 256-position blocks. For fixed
                    // row width, the backend's allocation size grows with the row count.
                    int64_t lo = need / 256, hi = far / 256;
                    while (lo < hi) {
                        const int64_t mid = (lo + hi + 1) / 2;
                        if (history.pair_bytes(mid * 256) <= per_history) lo = mid;
                        else hi = mid - 1;
                    }
                    cap = lo * 256;
                    break;
                }
                if (!k) {
                    h = std::min<size_t>(NGLOBAL, room / history.pair_bytes(far));   // not enough room for every history
                    break;
                }
            }
            if (h) stride = history.stride(cap);
        }
        const int first = NLAYER - k, before = n_cpu;
        if (first == n_cpu && h == held && cap == held_cap) return;
        for (auto b : {dma, gpu}) if (b) ggml_backend_synchronize(b);
        plans.clear(); looks.clear();
        if (hctx) ggml_free(hctx);
        hctx = ggml_init({ggml_tensor_overhead() * (2 * NGLOBAL + 1), nullptr, true});
        std::fill(std::begin(hk), std::end(hk), nullptr); std::fill(std::begin(hv), std::end(hv), nullptr);
        const size_t limit = flex_size - k * unit;
        for (int i = 0; i < h; ++i) for (int j = 0; j < 2; ++j) {
            auto *& t = (j ? hv : hk)[all ? 4 * i + 3 : NLAYER - 1 - 4 * i];
            t = ggml_new_tensor_2d(hctx, GGML_TYPE_Q8_0, HEAD * NKV, cap);
            const size_t offset = (2 * i + j) * stride;
            if (offset > limit || stride > limit - offset || ggml_backend_buffer_get_alloc_size(flex, t) > stride)
                fail("GPU history does not fit its slot");
            auto * at = static_cast<uint8_t *>(ggml_backend_buffer_get_base(flex)) + offset;
            if (ggml_backend_tensor_alloc(flex, t, at) != GGML_STATUS_SUCCESS) fail("cannot place the history on the GPU");
            ggml_backend_tensor_memset(t, 0, 0, ggml_nbytes(t));       // masked cells are still read: they must be numbers
        }
        if (fill) for (int l = first; l < before; ++l) for (auto & [nm, t] : cw) if (atoi(nm.c_str() + 4) == l) upload(w.at(nm), f->data(nm));
        n_cpu = first; held = h; held_cap = cap; held_upto = 0; tail_old = true;
    }
    // ggml's 8-bit rows of host rows a .. b-1
    static void to_held(const uint8_t * from, int64_t n, uint8_t * o) {
        float x[HEAD * NKV];
        for (int64_t i = 0; i < n; ++i) {
            ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(from) + i * HEAD * NKV, x, HEAD * NKV);
            ggml_quantize_chunk(GGML_TYPE_Q8_0, x, o + i * ggml_row_size(GGML_TYPE_Q8_0, HEAD * NKV), 0, 1, HEAD * NKV, nullptr);
        }
    }
    // Brings the GPU's copies up to position p0: what was read, restored or loaded without them, or all after a move.
    void follow(int64_t p0) {
        held_upto = std::min(held_upto, p0);
        constexpr int64_t STEP = 1024;
        const size_t row = ggml_row_size(GGML_TYPE_Q8_0, HEAD * NKV);
        const int64_t a = held_upto, n = p0 - a;
        if (held && n > 0) for (int l = 3; l < NLAYER; l += 4) if (hk[l]) for (int j = 0; j < 2; ++j) {
            auto * from = j ? H.v[l] : H.k[l], * to = j ? hv[l] : hk[l];
            enc.resize(n * row);
            std::atomic<int64_t> next{0};
            const auto part = [&] {
                for (int64_t i; (i = next.fetch_add(STEP)) < n;)
                    to_held(static_cast<const uint8_t *>(from->data) + (a + i) * from->nb[1], std::min(STEP, n - i), enc.data() + i * row);
            };
            {
                std::vector<std::future<void>> pool;       // waits for its threads even if starting one fails
                for (int t = 1; t < std::min<int64_t>(n_threads, (n + STEP - 1) / STEP); ++t) pool.push_back(std::async(std::launch::async, part));
                part();
            }
            ggml_backend_tensor_set(to, enc.data(), a * row, n * row);
        }
        if (n > STEP) std::vector<uint8_t>().swap(enc);
        held_upto = p0;
        if (tail_old) for (int l = n_cpu; l < NLAYER; ++l) if (sliding(l)) {
            ggml_backend_tensor_set(G.k[l], H.k[l]->data, 0, ggml_nbytes(G.k[l]));
            ggml_backend_tensor_set(G.v[l], H.v[l]->data, 0, ggml_nbytes(G.v[l]));
        }
        tail_old = false;
    }
    // Copies the new rows of the GPU's own layers to the host, which holds the exact copy of everything.
    void fetch_tail(const std::vector<int32_t> & ring_cells, int64_t p0, int64_t n) {
        for (int l = n_cpu; l < NLAYER; ++l) for (int j = 0; j < 2; ++j) {
            const bool sl = sliding(l);
            auto * from = sl ? (j ? G.v[l] : G.k[l]) : (j ? tv[l] : tk[l]), * to = j ? H.v[l] : H.k[l];
            const size_t row = to->nb[1];
            for (int64_t a = 0; a < n;) {
                const int64_t cell = sl ? ring_cells[a] : p0 + a, len = sl ? std::min(n - a, ring - cell) : n - a;
                ggml_backend_tensor_get_async(gpu, from, static_cast<uint8_t *>(to->data) + cell * row, (sl ? cell : a) * row, len * row);
                a += len;
            }
        }
        ggml_backend_synchronize(gpu);
    }
    // One layer's attention over the whole chat, computed on the GPU while the CPU's graph waits.
    static void op_look(ggml_tensor * dst, int ith, int, void * u) {
        if (ith) return;
        auto & x = *static_cast<Look *>(u);
        auto & e = *x.e;
        const size_t row = ggml_row_size(GGML_TYPE_Q8_0, HEAD * NKV);
        static_assert(STREAM_MIN * HEAD * NKV * 2 <= 16384, "stack use");
        uint8_t rows[2][STREAM_MIN * HEAD * NKV * 2];
        ggml_backend_tensor_set_async(e.gpu, e.look_q, dst->src[0]->data, 0, sizeof(float) * HEAD * NHEAD * x.T);
        for (int j = 0; j < 2; ++j) {
            ggml_quantize_chunk(GGML_TYPE_Q8_0, static_cast<const float *>(dst->src[1 + j]->data), rows[j], 0, x.T, HEAD * NKV, nullptr);
            ggml_backend_tensor_set_async(e.gpu, j ? e.hv[x.l] : e.hk[x.l], rows[j], e.n_past * row, x.T * row);
        }
        if (ggml_backend_graph_compute_async(e.gpu, x.g) != GGML_STATUS_SUCCESS) e.look_failed = true;
        ggml_backend_tensor_get_async(e.gpu, e.look_y, dst->data, 0, sizeof(float) * HEAD * NHEAD * x.T);
        ggml_backend_synchronize(e.gpu);
    }
    bool look_failed = false;
    ggml_tensor * look(ggml_tensor * q, ggml_tensor * k, ggml_tensor * v, ggml_tensor * m, int64_t cells) {
        const auto kv = [&](ggml_tensor * t) { return ggml_permute(c, ggml_view_3d(c, t, HEAD, NKV, cells, ggml_row_size(t->type, HEAD), t->nb[1], 0), 0, 2, 1, 3); };
        const int64_t R = std::max<int64_t>(T, LOOK_MIN);
        if (R > T) q = ggml_pad(c, ggml_cont(c, q), 0, 0, R - T, 0);
        auto * y = ggml_flash_attn_ext(c, ggml_permute(c, q, 0, 2, 1, 3), kv(k), kv(v), ggml_view_2d(c, m, cells, R, cells * sizeof(ggml_fp16_t), 0), 1.0f / std::sqrt(float(HEAD)), 0.0f, 0.0f);
        if (!ggml_backend_supports_op(gpu, y)) fail("flash attention is not supported by this backend");
        return v2(ggml_reshape_2d(c, y, HEAD * NHEAD, R), T);
    }
    void build_back(Plan & p, int64_t nfull) {
        now = &p;
        for (int l = 0; l < n_cpu; ++l) if (hk[l]) {
            auto & s = p.back[l];
            begin(s, 32);
            store(look(ggml_view_3d(c, look_q, HEAD, NHEAD, T, look_q->nb[1], look_q->nb[2], 0), hk[l], hv[l], G.mask_full, nfull), v2(look_y, T));
            finish(s, false);
        }
    }
    Plan * now = nullptr;
    void make_state() {
        const auto F = GGML_TYPE_F32;
        gctx = ggml_init({ggml_tensor_overhead() * 256, nullptr, true});
        cctx = ggml_init({ggml_tensor_overhead() * 256, nullptr, true});
        side(H, cctx, 0, n_cpu);       // automatic: all layers, as the exact copy
        side(G, gctx, n_cpu, NLAYER);
        h_in  = ggml_new_tensor_2d(cctx, F, N, batch_cap);
        h_out = ggml_new_tensor_2d(cctx, F, N, batch_cap);
        h_tap = ggml_new_tensor_3d(cctx, F, N, batch_cap, NTAP);
        g_in = ggml_new_tensor_2d(gctx, F, N, batch_cap);
        stage = ggml_new_tensor_1d(gctx, GGML_TYPE_I8, stage_layout(false));
        s_act = ggml_new_tensor_2d(gctx, F, NFF, batch_cap);
        if (automatic) {
            look_q = ggml_new_tensor_3d(gctx, F, HEAD, NHEAD, STREAM_MIN);
            look_y = ggml_new_tensor_2d(gctx, F, HEAD * NHEAD, STREAM_MIN);
        }
        ids  = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, batch_cap);
        logits = ggml_new_tensor_2d(gctx, F, VOCAB, DMAX);
        if (has_draft) {
            feat   = ggml_new_tensor_3d(gctx, F, N, batch_cap, NTAP);
            d_emb  = ggml_new_tensor_2d(gctx, F, N, DMAX);
            d_pos  = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, DMAX);
            d_cell = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, DMAX);
            d_mask = ggml_new_tensor_1d(gctx, GGML_TYPE_F16, ring * DMAX);
            for (int l = 0; l < DLAYER; ++l) for (auto ** t : {&d_k[l], &d_v[l]}) *t = ggml_new_tensor_2d(gctx, GGML_TYPE_F16, HEAD * DKV, ring);
            d_cand  = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, TOPK, DMAX);
            d_unary = ggml_new_tensor_2d(gctx, F, TOPK, DMAX);
            d_gate  = ggml_new_tensor_2d(gctx, F, RANK, DMAX);
        }
        gbuf = ggml_backend_alloc_ctx_tensors(gctx, gpu);
        cbuf = ggml_backend_alloc_ctx_tensors(cctx, cpu);
        if (!gbuf || !cbuf) fail("not enough memory for the decode state");
        stage_layout(true);
        if (n_ctx > ring) {
            const int64_t cap = std::min(pad(n_ctx - ring), HISTORY);
            std::vector<ggml_tensor *> t, d;
            for (int l = 0; l < NLAYER; ++l) if (sliding(l)) for (auto * x : {home(l).k[l], home(l).v[l]}) t.push_back(x);
            past.open(std::move(t), cap);
            if (has_draft) {
                for (int l = 0; l < DLAYER; ++l) for (auto * x : {d_k[l], d_v[l]}) d.push_back(x);
                dpast.open(std::move(d), cap);
            }
        }
    }
    Side & home(int l) { return automatic || l < n_cpu ? H : G; }      // where the exact rows are
    // Before cells of positions n_past .. n_past+n-1 are written: save the earlier positions they still hold.
    void keep_rows(History & h, const std::vector<int64_t> & held, int64_t n) {
        if (!h.cap) return;
        for (int64_t i = 0; i < n;) {
            const int64_t cell = (n_past + i) % ring, q = held[cell];
            if (q < 0 || q >= n_past) { ++i; continue; }
            int64_t k = 1;
            while (i + k < n && cell + k < ring && held[cell + k] == q + k) ++k;
            h.copy(q, cell, k, true);
            i += k;
        }
    }
    // Puts saved rows of positions a .. b-1 back into the cells that hold something else.
    void restore_rows(History & h, std::vector<int64_t> & held, int64_t a, int64_t b) {
        for (int64_t p = a; p < b;) {
            const int64_t cell = p % ring;
            if (held[cell] == p) { ++p; continue; }
            int64_t k = 1;
            while (p + k < b && cell + k < ring && held[cell + k] != p + k) ++k;
            h.copy(p, cell, k, false);
            for (int64_t i = 0; i < k; ++i) held[cell + i] = p + i;
            p += k;
        }
    }
    void reset() {
        GraphOperation operation{needs_reopen};
        for (auto b : {dma, gpu}) if (b) ggml_backend_synchronize(b);
        ggml_backend_buffer_clear(gbuf, 0);
        ggml_backend_buffer_clear(sbuf, 0);
        held_upto = 0; tail_old = cut = true;
        // Zero the host cache by giving its pages back: they read as zero and take no memory until they are used.
        auto * c = static_cast<uint8_t *>(ggml_backend_buffer_get_base(cbuf));
        const size_t size = ggml_backend_buffer_get_size(cbuf);
        const auto [i, j] = drop_pages(c, size);
        memset(c, 0, i); memset(c + j, 0, size - j);
        ring_pos.assign(ring, -1); dring_pos.assign(ring, -1); full_pos.assign(pad(n_ctx), -1);
        past.clear(); dpast.clear();
        rebuilding = 0;
        n_past = last = 0;
        st = Stats{};
    }

    // ---- graph building
    ggml_context * c = nullptr;
    ggml_cgraph * g = nullptr;
    std::deque<Mul> * muls = nullptr;
    int64_t T = 0;

    ggml_tensor * v2(ggml_tensor * t, int64_t n, int64_t from = 0) { return ggml_view_2d(c, t, t->ne[0], n, t->nb[1], from * t->nb[1]); }
    void store(ggml_tensor * src, ggml_tensor * dst) { ggml_build_forward_expand(g, ggml_cpy(c, src, dst)); }
    ggml_tensor * rms(ggml_tensor * x, ggml_tensor * weight, float eps = EPS) { return ggml_mul(c, ggml_rms_norm(c, x, eps), weight); }
    void begin(Seg & s, int nodes) {
        s.ctx = ggml_init({ggml_tensor_overhead() * nodes + ggml_graph_overhead_custom(nodes, false), nullptr, true});
        s.g = ggml_new_graph_custom(s.ctx, nodes, false);
        c = s.ctx; g = s.g;
    }
    void finish(Seg & s, bool host) {
        auto a = host ? calloc_ : galloc;
        auto & size = host ? csize : gsize;
        if (!ggml_gallocr_alloc_graph(a, s.g)) fail("graph allocation failed");
        if (size && ggml_gallocr_get_buffer_size(a, 0) != size) fail("scratch buffer moved");
    }

    // linear layers that share an input also share its quantized copy on the CPU
    struct In { ggml_tensor * x, * q; };
    In input(ggml_tensor * x, bool host) {
        if (!host || !fast) return {x, nullptr};
        return {x, ggml_custom_4d(c, GGML_TYPE_I8, ggml_row_size(GGML_TYPE_Q8_K, x->ne[0]), x->ne[1], 1, 1, &x, 1, op_quantize, GGML_N_TASKS_MAX, nullptr)};
    }
    ggml_tensor * linear(ggml_tensor * weight, In in) {
        if (!in.q) return ggml_mul_mat(c, weight, in.x);
        const auto it = small.find(weight->data);
        const bool is_small = it != small.end();
        muls->emplace_back(is_small ? reinterpret_cast<const uint8_t *>(it->second) : static_cast<const uint8_t *>(weight->data), is_small, weight->ne[0], weight->ne[1]);
        return ggml_custom_4d(c, GGML_TYPE_F32, weight->ne[1], in.x->ne[1], 1, 1, &in.q, 1, op_mul, GGML_N_TASKS_MAX, &muls->back());
    }
    ggml_tensor * attend(ggml_backend_t be, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v, ggml_tensor * kc, ggml_tensor * vc,
                         ggml_tensor * cells, ggml_tensor * mask, int64_t nkv, int64_t heads_kv, int l = -1, ggml_tensor * new_k = nullptr, ggml_tensor * new_v = nullptr) {
        auto * ix = ggml_view_1d(c, cells, T, 0);
        ggml_build_forward_expand(g, ggml_set_rows(c, kc, ggml_reshape_2d(c, k, HEAD * heads_kv, T), ix));
        ggml_build_forward_expand(g, ggml_set_rows(c, vc, ggml_reshape_2d(c, v, HEAD * heads_kv, T), ix));
        auto kv = [&](ggml_tensor * t) {
            return ggml_permute(c, ggml_view_3d(c, t, HEAD, heads_kv, nkv, HEAD * ggml_type_size(t->type), t->nb[1], 0), 0, 2, 1, 3);
        };
        if (new_k) { store(ggml_reshape_2d(c, k, HEAD * NKV, T), v2(new_k, T)); store(ggml_reshape_2d(c, v, HEAD * NKV, T), v2(new_v, T)); }
        if (be == gpu && kc->type == GGML_TYPE_Q8_0) return look(q, kc, vc, mask, nkv);
        if (be == cpu && l >= 0 && hk[l]) {
            if (!ggml_is_contiguous(q) || !ggml_is_contiguous(k) || !ggml_is_contiguous(v)) fail("unexpected attention layout");
            looks.push_back({this, l, T, now->back.at(l).g});
            ggml_tensor * in[] = {q, k, v};
            return ggml_custom_4d(c, GGML_TYPE_F32, HEAD * NHEAD, T, 1, 1, in, 3, op_look, GGML_N_TASKS_MAX, &looks.back());
        }
        auto * m = ggml_view_2d(c, mask, nkv, T, nkv * sizeof(ggml_fp16_t), 0);
        if (be == cpu && fast) {
            static_assert(HEAD == gqa::D && NHEAD == gqa::NQ && NKV == gqa::NKV && STREAM_MIN <= gqa::MAX_ROWS, "attention geometry");
            if (!ggml_is_contiguous(q) || kc->type != GGML_TYPE_F16 || vc->type != GGML_TYPE_F16 || heads_kv != NKV) fail("unexpected attention layout");
            ggml_tensor * in[] = {q, ggml_view_2d(c, kc, kc->ne[0], nkv, kc->nb[1], 0), ggml_view_2d(c, vc, vc->ne[0], nkv, vc->nb[1], 0), m};
            auto * share = ggml_custom_4d(c, GGML_TYPE_F32, gqa::PART, NHEAD, T, n_threads, in, 4, op_attn_share, GGML_N_TASKS_MAX, nullptr);
            return ggml_custom_4d(c, GGML_TYPE_F32, HEAD * NHEAD, T, 1, 1, &share, 1, op_attn_merge, GGML_N_TASKS_MAX, nullptr);
        }
        auto * y = ggml_flash_attn_ext(c, ggml_permute(c, q, 0, 2, 1, 3), kv(kc), kv(vc), m, 1.0f / std::sqrt(float(HEAD)), 0.0f, 0.0f);
        if (!ggml_backend_supports_op(be, y)) fail("flash attention is not supported by this backend");
        return ggml_reshape_2d(c, y, HEAD * NHEAD, T);
    }
    ggml_tensor * rope(ggml_tensor * x, ggml_tensor * pos, int mode) {
        return ggml_rope_ext(c, x, ggml_view_1d(c, pos, T, 0), nullptr, HEAD, mode, 0, ROPE, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    }
    template <class F> ggml_tensor * attn_half(F && W, ggml_tensor * h, bool host, bool slide, ggml_tensor * kc, ggml_tensor * vc, int64_t nring, int64_t nfull,
                                                  int l = -1, ggml_tensor * new_k = nullptr, ggml_tensor * new_v = nullptr) {
        auto & s = host ? H : G;
        auto x = input(rms(h, W("attn_norm")), host);
        auto * q = rms(ggml_reshape_3d(c, linear(W("attn_q"), x), HEAD, NHEAD, T), W("attn_q_norm"));
        auto * k = rms(ggml_reshape_3d(c, linear(W("attn_k"), x), HEAD, NKV, T), W("attn_k_norm"));
        auto * v = linear(W("attn_v"), x);
        if (slide) { q = rope(q, s.pos, GGML_ROPE_TYPE_NORMAL); k = rope(k, s.pos, GGML_ROPE_TYPE_NORMAL); }
        auto * y = slide ? attend(host ? cpu : gpu, q, k, v, kc, vc, s.ring, s.mask_ring, nring, NKV)
                         : attend(host ? cpu : gpu, q, k, v, kc, vc, s.cell, s.mask_full, nfull, NKV, l, new_k, new_v);
        y = ggml_mul(c, y, ggml_sigmoid(c, linear(W("attn_gate"), x)));
        return ggml_add(c, h, rms(linear(W("attn_output"), input(y, host)), W("post_attention_norm"), POST_EPS));
    }
    ggml_tensor * layer(int l, ggml_tensor * h, bool host, int64_t nring, int64_t nfull) {
        auto & s = host ? H : G;
        auto W = [&](const char * n) { return (host ? cw : w).at(name(l, n)); };
        const bool copy = automatic && !host && !sliding(l);         // reads and writes the 8-bit copy
        h = copy ? attn_half(W, h, host, false, hk[l], hv[l], nring, nfull, l, tk[l], tv[l])
                 : attn_half(W, h, host, sliding(l), s.k[l], s.v[l], nring, nfull, l);
        auto z = input(rms(h, W("ffn_norm")), host);
        auto * y = ggml_mul(c, ggml_silu(c, linear(W("ffn_gate"), z)), linear(W("ffn_up"), z));
        return ggml_add(c, h, rms(linear(W("ffn_down"), input(y, host)), W("post_ffw_norm"), POST_EPS));
    }
    void build_stream(Plan & p, int64_t nring, int64_t nfull) {
        auto W = [&](const char * n) { return sw.at(n); };
        auto open = [&](Seg & s) { begin(s, 256); return v2(g_in, T); };
        for (int l = 0; l < n_cpu; ++l) if (hk[l]) {
            auto * h = open(p.read[l]);
            store(attn_half(W, h, false, false, hk[l], hv[l], nring, nfull, l, s_k, s_v), v2(g_in, T));
            finish(p.read[l], false);
        }
        for (int i = held == NGLOBAL ? 1 : 0; i < 2; ++i) {
            auto * h = open(p.attn[i]);
            store(attn_half(W, h, false, i == 1, s_k, s_v, nring, nfull), v2(g_in, T));
            finish(p.attn[i], false);
        }
        auto * h = open(p.ffn[0]);
        store(ggml_silu(c, ggml_mul_mat(c, W("ffn_gate"), rms(h, W("ffn_norm")))), v2(s_act, T));
        finish(p.ffn[0], false);
        h = open(p.ffn[1]);
        store(ggml_mul(c, v2(s_act, T), ggml_mul_mat(c, W("ffn_up"), rms(h, W("ffn_norm")))), v2(s_act, T));
        finish(p.ffn[1], false);
        h = open(p.ffn[2]);
        store(ggml_add(c, h, rms(ggml_mul_mat(c, W("ffn_down"), v2(s_act, T)), W("post_ffw_norm"), POST_EPS)), v2(g_in, T));
        finish(p.ffn[2], false);
        if (has_draft) for (int i = 0; i < NTAP; ++i) if (TAPS[i] < n_cpu) {
            h = open(p.tap[i]);
            store(h, tap_view(feat, i));
            finish(p.tap[i], false);
        }
    }
    static int tap(int l) { for (int i = 0; i < NTAP; ++i) if (TAPS[i] == l) return i; return -1; }
    ggml_tensor * tap_view(ggml_tensor * t, int i) { return ggml_view_2d(c, t, N, T, t->nb[1], i * t->nb[2]); }

    ggml_tensor * conv(ggml_tensor * x, ggml_tensor * dyn, ggml_tensor * base, int side) {   // causal, kernel 2, per group of 16
        ggml_tensor * out = nullptr;
        for (int t = 0; t < std::min<int64_t>(2, T); ++t) {
            const size_t fs = sizeof(float);
            auto * co = ggml_cont_3d(c, ggml_view_2d(c, dyn, NGROUP, T, dyn->nb[1], (side * 2 + t) * NGROUP * fs), 1, NGROUP, T);
            auto * wt = ggml_add(c, ggml_repeat_4d(c, co, GROUP, NGROUP, T, 1), ggml_view_2d(c, base, GROUP, NGROUP, GROUP * fs, side * base->nb[2] + t * base->nb[1]));
            auto * val = t ? ggml_pad_ext(c, ggml_cont(c, v2(x, T - t)), 0, 0, t, 0, 0, 0, 0, 0) : x;
            auto * term = ggml_mul(c, ggml_reshape_2d(c, wt, N, T), val);
            out = out ? ggml_add(c, out, term) : term;
        }
        return out;
    }
    void inject(int64_t nring) {                    // fuse the target's features and write the drafter's K/V
        (void) nring;
        auto * x = ggml_cont_2d(c, ggml_permute(c, ggml_view_3d(c, feat, N, T, NTAP, feat->nb[1], feat->nb[2], 0), 0, 2, 1, 3), N * NTAP, T);
        x = rms(ggml_mul_mat(c, dw.at("fc.weight"), x), dw.at("enc.output_norm.weight"));
        auto * ix = ggml_view_1d(c, G.ring, T, 0);
        for (int l = 0; l < DLAYER; ++l) {
            auto * k = rms(ggml_reshape_3d(c, ggml_mul_mat(c, dw.at(name(l, "attn_k")), x), HEAD, DKV, T), dw.at(name(l, "attn_k_norm")));
            k = rope(k, G.pos, GGML_ROPE_TYPE_NEOX);
            ggml_build_forward_expand(g, ggml_set_rows(c, d_k[l], ggml_reshape_2d(c, k, HEAD * DKV, T), ix));
            ggml_build_forward_expand(g, ggml_set_rows(c, d_v[l], ggml_mul_mat(c, dw.at(name(l, "attn_v")), x), ix));
        }
    }

    Plan & decode_plan(int n, int rows, bool want_logits, int64_t nring, int64_t nfull) {
        const auto key = std::make_tuple(n, rows, int(want_logits), nring, nfull);
        auto it = plans.find(key);
        if (it != plans.end()) return *it->second;
        auto p = std::make_unique<Plan>();
        T = n; muls = &p->muls;
        ggml_tensor * h;
        if (T >= STREAM_MIN) build_stream(*p, nring, nfull);
        else {
            build_back(*p, nfull);
            begin(p->cpu, 4096);
            h = ggml_rms_norm(c, v2(h_in, T), EPS);
            for (int l = 0; l < n_cpu; ++l) {
                if (has_draft && tap(l) >= 0) store(h, tap_view(h_tap, tap(l)));
                h = layer(l, h, true, nring, nfull);
            }
            store(h, v2(h_out, T));
            finish(p->cpu, true);
        }

        begin(p->gpu, 4096);
        h = v2(g_in, T);
        for (int l = n_cpu; l < NLAYER; ++l) {
            if (has_draft && tap(l) >= 0) store(h, tap_view(feat, tap(l)));
            h = layer(l, h, false, nring, nfull);
        }
        if (rows > DMAX && !want_logits) {
            // long verification (ids only): the head in chunks of DMAX rows, so its scratch stays at DMAX rows of logits
            for (int64_t r0 = 0; r0 < rows; r0 += DMAX) {
                const int64_t cnt = std::min<int64_t>(DMAX, rows - r0);
                auto * lg = ggml_mul_mat(c, w.at("output.weight"), rms(v2(h, cnt, T - rows + r0), w.at("output_norm.weight")));
                store(ggml_argmax(c, lg), ggml_view_1d(c, ids, cnt, r0 * ids->nb[0]));
            }
        } else if (rows) {
            auto * lg = ggml_mul_mat(c, w.at("output.weight"), rms(v2(h, rows, T - rows), w.at("output_norm.weight")));
            store(ggml_argmax(c, lg), ggml_view_1d(c, ids, rows, 0));
            if (want_logits) store(ggml_scale(c, ggml_tanh(c, ggml_scale(c, lg, LOGIT_SCALE / SOFTCAP)), SOFTCAP), v2(logits, rows));
        }
        if (has_draft) inject(nring);
        ggml_build_forward_expand(g, h);
        finish(p->gpu, false);
        return *(plans[key] = std::move(p));
    }
    Plan & draft_plan(int n, int64_t nring) {
        const auto key = std::make_tuple(-n, 0, 0, nring, int64_t(0));
        auto it = plans.find(key);
        if (it != plans.end()) return *it->second;
        auto p = std::make_unique<Plan>();
        T = n;
        begin(p->gpu, 2048);
        auto D = [&](int l, const char * s) { return dw.at(name(l, s)); };
        auto * h = v2(d_emb, T);
        for (int l = 0; l < DLAYER; ++l) {
            const std::string b = "blk." + std::to_string(l) + ".";
            auto * x = rms(h, D(l, "attn_norm"));
            auto * dyn = ggml_mul_mat(c, D(l, "attn_conv_proj"), x);
            auto * base = dw.at(b + "attn_conv_base");
            x = conv(x, dyn, base, 0);
            auto * q = rms(ggml_reshape_3d(c, ggml_mul_mat(c, D(l, "attn_q"), x), HEAD, NHEAD, T), D(l, "attn_q_norm"));
            auto * k = rms(ggml_reshape_3d(c, ggml_mul_mat(c, D(l, "attn_k"), x), HEAD, DKV, T), D(l, "attn_k_norm"));
            auto * v = ggml_mul_mat(c, D(l, "attn_v"), x);
            auto * y = attend(gpu, rope(q, d_pos, GGML_ROPE_TYPE_NEOX), rope(k, d_pos, GGML_ROPE_TYPE_NEOX), v, d_k[l], d_v[l], d_cell, d_mask, nring, DKV);
            h = ggml_add(c, h, conv(ggml_mul_mat(c, D(l, "attn_output"), y), dyn, base, 1));
            x = rms(h, D(l, "ffn_norm"));
            dyn = ggml_mul_mat(c, D(l, "ffn_conv_proj"), x);
            base = dw.at(b + "ffn_conv_base");
            x = conv(x, dyn, base, 0);
            y = ggml_mul(c, ggml_silu(c, ggml_mul_mat(c, D(l, "ffn_gate"), x)), ggml_mul_mat(c, D(l, "ffn_up"), x));
            h = ggml_add(c, h, conv(ggml_mul_mat(c, D(l, "ffn_down"), y), dyn, base, 1));
        }
        h = rms(v2(h, T - 1, 1), dw.at("output_norm.weight"));
        auto * lg = ggml_mul_mat(c, w.at("output.weight"), h);
        auto * top = ggml_top_k(c, lg, TOPK);
        store(top, v2(d_cand, T - 1));
        store(ggml_reshape_2d(c, ggml_get_rows(c, ggml_reshape_3d(c, lg, 1, VOCAB, T - 1), top), TOPK, T - 1), v2(d_unary, T - 1));
        store(ggml_mul_mat(c, dw.at("selector_hidden.weight"), h), v2(d_gate, T - 1));
        finish(p->gpu, false);
        return *(plans[key] = std::move(p));
    }
    void reserve() {      // size the scratch buffers for the largest shapes before any graph that is kept
        const int64_t r = ring;
        for (int round = 0; round < (automatic ? 4 : 2); ++round) {
            if (automatic) place(round % 2 ? n_ctx : 1, false);        // most layers on the GPU, and the longest chat
            const int64_t full = automatic && held == NGLOBAL ? held_cap : pad(n_ctx);
            decode_plan(batch_cap, 1, true, r, full);
            // The streamed prefill does not reserve CPU graph memory. Include
            // the largest non-streamed tail, not just the verification width.
            decode_plan(STREAM_MIN - 1, DMAX, true, r, full);
            decode_plan(DMAX, DMAX, true, r, full);
            if (has_draft) draft_plan(DMAX, r);
            plans.clear(); looks.clear();
            if (round == 0) { gsize = 0; csize = 0; }
        }
        gsize = ggml_gallocr_get_buffer_size(galloc, 0);
        csize = ggml_gallocr_get_buffer_size(calloc_, 0);
    }

    // ---- execution
    void fill_mask(std::vector<ggml_fp16_t> & m, const std::vector<int64_t> & held, int64_t nkv, int64_t p0, int64_t n, int64_t window, bool causal) const {
        static const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f), inf = ggml_fp32_to_fp16(-INFINITY);
        m.resize(nkv * n);
        for (int64_t t = 0; t < n; ++t) {
            const int64_t q = p0 + t, hi = causal ? q : p0 + n - 1;
            for (int64_t i = 0; i < nkv; ++i) m[t * nkv + i] = held[i] >= 0 && held[i] <= hi && q - held[i] < window ? zero : inf;
        }
    }
    void embed(const int32_t * tok, int64_t n, float * out) const {
        auto * t = f->info("token_embd.weight");
        const auto to = ggml_get_type_traits(t->type)->to_float;
        const uint8_t * d = f->data("token_embd.weight");
        const size_t row = ggml_row_size(t->type, N);
        for (int64_t i = 0; i < n; ++i) {
            if (tok[i] < 0 || tok[i] >= VOCAB) fail("token id out of range");
            to(d + tok[i] * row, out + i * N, N);
        }
    }
    static void set(ggml_tensor * t, const void * d, size_t n) { ggml_backend_tensor_set(t, d, 0, n); }

    void go(Seg & s) { if (ggml_backend_graph_compute_async(gpu, s.g) != GGML_STATUS_SUCCESS) fail("GPU graph failed"); }
    void stream(Plan & p, const float * e, const std::vector<int32_t> & ring_cells, int64_t p0, int64_t n, int64_t nring, int64_t nfull) {
        std::vector<float> x(N * n);               // embeddings enter normalized
        for (int64_t t = 0; t < n; ++t) {
            double sum = 0;
            for (int64_t i = 0; i < N; ++i) sum += double(e[t * N + i]) * e[t * N + i];
            const float k = 1.0f / std::sqrt(float(sum / N) + EPS);
            for (int64_t i = 0; i < N; ++i) x[t * N + i] = e[t * N + i] * k;
        }
        set(g_in, x.data(), sizeof(float) * x.size());
        const size_t row = s_k->nb[1];
        auto * q = dma ? dma : gpu;
        bool used[2] = {};
        // copies a part as soon as the GPU no longer needs what is in its half of the staging area
        auto load = [&](int l, int part) {
            const int half = part % 2;
            if (dma && used[half]) ggml_backend_event_wait(q, unused[half]);
            for (const char * nm : parts()[part]) to_gpu(q, sw.at(nm), cw.at(name(l, nm)));
            if (part == 0 && p0 && !hk[l]) {       // the previous layer's rows were read back before its half was released
                const size_t size = row * std::min(sliding(l) ? nring : nfull, p0);
                ggml_backend_tensor_set_async(q, s_k, H.k[l]->data, 0, size);
                ggml_backend_tensor_set_async(q, s_v, H.v[l]->data, 0, size);
            }
            if (dma) ggml_backend_event_record(ready[half], q);
        };
        auto run = [&](Seg & s, int part) {
            const int half = part % 2;
            if (dma) ggml_backend_event_wait(gpu, ready[half]);
            go(s);
        };
        auto release = [&](int part) { if (dma) ggml_backend_event_record(unused[part % 2], gpu); used[part % 2] = true; };
        for (int l = 0; l < n_cpu; ++l) {
            if (has_draft && tap(l) >= 0) go(p.tap[tap(l)]);
            const bool sl = sliding(l);
            load(l, 0);
            run(hk[l] ? p.read.at(l) : p.attn[sl], 0);
            if (dma) load(l, 1);                   // before the read-back, which may block until the attention is done
            ggml_tensor * host[2] = {H.k[l], H.v[l]}, * dev[2] = {s_k, s_v};
            for (int64_t a = 0; a < n;) {          // new K/V rows go back to the host cache, split where the ring wraps
                const int64_t cell = sl ? ring_cells[a] : p0 + a, len = sl ? std::min(n - a, ring - cell) : n - a;
                for (int i = 0; i < 2; ++i) ggml_backend_tensor_get_async(gpu, dev[i], static_cast<uint8_t *>(host[i]->data) + cell * row, (hk[l] ? a : cell) * row, len * row);
                a += len;
            }
            release(0);
            for (int part = 1; part < 4; ++part) {
                if (part > 1 || !dma) load(l, part);
                run(p.ffn[part - 1], part);
                release(part);
            }
            if (!dma) { ggml_backend_synchronize(gpu); continue; }
            ggml_backend_event_record(layer_done[l % 2], gpu);
            if (l) ggml_backend_event_synchronize(layer_done[(l - 1) % 2]);     // at most two layers in flight
        }
        if (dma) ggml_backend_synchronize(dma);
        ggml_backend_synchronize(gpu);
    }

    // appends n tokens; greedy ids (and logits) of the last `rows` positions
    void decode(const int32_t * tok, int n, int rows, int32_t * out, float * lg) {
        // more than DMAX rows only for streamed passes without logits (long copy-span verification)
        const int rmax = (n >= STREAM_MIN && !lg) ? n : std::min<int>(n, DMAX);
        if (n < 1 || n > batch_cap || rows < 0 || rows > rmax || (rows && !out)) fail("bad batch");
        if (n_past + n > n_ctx) fail("context is full");
        const int64_t p0 = n_past;
        std::vector<float> e(N * n);
        embed(tok, n, e.data());

        const int64_t nring = std::min(pad(p0 + n), ring), nfull = std::min(pad(p0 + n), pad(n_ctx));
        GraphOperation operation{needs_reopen};
        if (automatic) {
            if (cut || p0 + n > held_cap) place(p0 + n + (cut ? 2048 : 1024), true);
            cut = false;
            follow(p0);
        }
        auto & p = decode_plan(n, rows, lg != nullptr, nring, nfull);
        keep_rows(past, ring_pos, n);
        if (has_draft) keep_rows(dpast, dring_pos, n);
        std::vector<int32_t> pos(n), rc(n), fc(n);
        for (int i = 0; i < n; ++i) {
            pos[i] = p0 + i; rc[i] = (p0 + i) % ring; fc[i] = p0 + i;
            ring_pos[rc[i]] = dring_pos[rc[i]] = full_pos[fc[i]] = p0 + i;
        }
        std::vector<ggml_fp16_t> mr, mf;
        fill_mask(mr, ring_pos, nring, p0, n, WINDOW, true);
        fill_mask(mf, full_pos, nfull, p0, n, INT64_MAX, true);
        for (int64_t t = n; automatic && t < LOOK_MIN; ++t) mf.insert(mf.end(), nfull, ggml_fp16_t(0));       // unused rows of look()
        for (auto * s : {&H, &G}) {
            set(s->pos, pos.data(), 4 * n); set(s->ring, rc.data(), 4 * n); set(s->cell, fc.data(), 4 * n);
            set(s->mask_ring, mr.data(), 2 * mr.size()); set(s->mask_full, mf.data(), 2 * mf.size());
        }
        auto t0 = clk::now();
        const bool streamed = n >= STREAM_MIN;
        if (streamed) {
            stream(p, e.data(), rc, p0, n, nring, nfull);
            st.stream += since(t0);
        } else {
            set(h_in, e.data(), sizeof(float) * N * n);
            OnCpu here(own_cpu);
            if (ggml_backend_graph_compute(cpu, p.cpu.g) != GGML_STATUS_SUCCESS || look_failed) fail("CPU graph failed");
            st.cpu += since(t0);
        }
        t0 = clk::now();
        if (!streamed) set(g_in, h_out->data, sizeof(float) * N * n);
        if (has_draft && !streamed) for (int i = 0; i < NTAP; ++i) if (TAPS[i] < n_cpu)
            ggml_backend_tensor_set(feat, static_cast<const uint8_t *>(h_tap->data) + i * h_tap->nb[2], i * feat->nb[2], sizeof(float) * N * n);
        if (ggml_backend_graph_compute(gpu, p.gpu.g) != GGML_STATUS_SUCCESS) fail("GPU graph failed");
        if (automatic) { fetch_tail(rc, p0, n); held_upto = p0; }      // replaced by the host's rows before the next pass: always the same bits
        if (rows) ggml_backend_tensor_get(ids, out, 0, 4 * rows);
        if (rows && lg) ggml_backend_tensor_get(logits, lg, 0, sizeof(float) * VOCAB * rows);
        st.gpu += since(t0);
        ++st.passes; st.tokens += n;
        n_past += n; last = n;
        prune(nring, nfull);
    }
    void rollback(int64_t n) {
        if (n < 0 || n > last) fail("can only roll back tokens of the last batch");
        n_past -= n; last -= n;
    }
    // keeps the first `keep` positions, for reuse by a later request. `expected` is the caller's record of n_past.
    // Cells that position `keep` can attend to and that were overwritten since are restored from the saved rows.
    // False (nothing changed) if one of those rows is gone: the caller resets.
    // Cells of later positions stay; the causal mask hides them and decoding rewrites each before it is read.
    bool truncate(int64_t expected, int64_t keep) {
        if (expected != n_past) fail("cached length does not match the session");
        if (keep < 0 || keep > n_past) fail("bad truncation");
        const int64_t first = std::max<int64_t>(0, keep - WINDOW + 1);
        for (int64_t p = first; p < keep; ++p) {
            if (ring_pos[p % ring] != p && !past.has(p)) return false;
            if (has_draft && dring_pos[p % ring] != p && !dpast.has(p)) return false;
        }
        for (int64_t p = 0; p < keep; ++p)
            if (full_pos[p] != p) return false;
        GraphOperation operation{needs_reopen};
        restore_rows(past, ring_pos, first, keep);
        if (has_draft) restore_rows(dpast, dring_pos, first, keep);
        past.drop_from(keep); dpast.drop_from(keep);
        n_past = keep; last = 0;
        tail_old = cut = true;
        return true;
    }
    // Rows of positions a .. b-1, copied out of the session or into it, so that the caller can keep other conversations.
    // recent = false: global layers; true: sliding layers, then the drafter. One tensor after the other, by layer, K before V.
    template <class F> void each_cache(bool recent, F && f) {       // f(tensor, position of each cell, its saved rows, index there)
        size_t i = 0;
        for (int l = 0; l < NLAYER; ++l) if (sliding(l) == recent) {
            auto & s = home(l);
            for (auto * x : {s.k[l], s.v[l]}) f(x, recent ? ring_pos : full_pos, past, i++);
        }
        i = 0;
        if (recent && has_draft) for (int l = 0; l < DLAYER; ++l) for (auto * x : {d_k[l], d_v[l]}) f(x, dring_pos, dpast, i++);
    }
    void check_rows(int64_t a, int64_t b, int64_t end, size_t size, bool recent) {
        size_t row = 0;
        each_cache(recent, [&](ggml_tensor * t, auto &, History &, size_t) { row += t->nb[1]; });
        if (a < 0 || a >= b || b > end || size != row * (b - a)) fail("bad range of saved rows");
    }
    void get_rows(int64_t a, int64_t b, bool recent, uint8_t * d, size_t size) {
        check_rows(a, b, n_past, size, recent);
        each_cache(recent, [&](ggml_tensor * t, const std::vector<int64_t> & held, History & h, size_t i) {
            const size_t row = t->nb[1];
            const int64_t cells = held.size();
            for (int64_t p = a; p < b;) {
                const int64_t cell = p % cells;
                int64_t k = 1;
                if (held[cell] == p) {
                    while (p + k < b && cell + k < cells && held[cell + k] == p + k) ++k;
                    ggml_backend_tensor_get(t, d, cell * row, k * row);
                } else if (recent && h.has(p)) std::memcpy(d, h.at(i, p), row);
                else fail("the session no longer holds these rows");
                d += k * row; p += k;
            }
        });
    }
    // Rebuilding a session: begin(n), rows in any order, then end(). Until end() succeeds the session counts as empty.
    int64_t rebuilding = 0;
    void rebuild_begin(int64_t n) {
        if (n < 1 || n > n_ctx) fail("saved rows do not fit the context");
        reset();
        rebuilding = n;
    }
    void put_rows(int64_t a, int64_t b, bool recent, const uint8_t * d, size_t size) {
        check_rows(a, b, rebuilding, size, recent);
        const int64_t live = recent ? std::max<int64_t>(0, rebuilding - ring) : 0;      // earlier rows go to the saved ones
        each_cache(recent, [&](ggml_tensor * t, std::vector<int64_t> & held, History & h, size_t i) {
            const size_t row = t->nb[1];
            const int64_t cells = held.size();
            for (int64_t p = a; p < b;) {
                const int64_t cell = p % cells;
                int64_t k = 1;
                if (p >= live) {
                    k = std::min(b - p, cells - cell);
                    ggml_backend_tensor_set(t, d, cell * row, k * row);
                    for (int64_t j = 0; j < k; ++j) held[cell + j] = p + j;
                } else if (h.cap && p >= live - h.cap) {
                    std::memcpy(h.at(i, p), d, row);
                    h.pos[p % h.cap] = p;
                }
                d += k * row; p += k;
            }
        });
    }
    void rebuild_end() {
        const int64_t n = rebuilding;
        if (n < 1) fail("no session is being rebuilt");
        for (int64_t p = 0; p < n; ++p) if (full_pos[p] != p) fail("saved rows are incomplete");
        for (int64_t p = std::max<int64_t>(0, n - WINDOW + 1); p < n; ++p)
            if (ring_pos[p % ring] != p || (has_draft && dring_pos[p % ring] != p)) fail("saved rows are incomplete");
        rebuilding = 0; n_past = n; last = 0;
        held_upto = 0; tail_old = cut = true;
    }
    // proposes up to k tokens that follow `anchor`, the token at position n_past that has not been decoded yet
    int draft(int32_t anchor, int k, float p_min, int32_t * out) {
        if (!has_draft) fail("no drafter was loaded");
        if (k < 1 || k >= DMAX) fail("draft length must be 1..15");
        if (n_past < 1) fail("the drafter needs context");
        const auto t0 = clk::now();
        const int64_t n = k + 1, p0 = n_past, nring = std::min(pad(p0 + n), ring);
        std::vector<int32_t> tok(n, MASK_TOKEN), pos(n), cell(n);
        tok[0] = anchor;
        std::vector<float> e(N * n);
        embed(tok.data(), n, e.data());
        GraphOperation operation{needs_reopen};
        auto & p = draft_plan(n, nring);
        keep_rows(dpast, dring_pos, n);
        for (int64_t i = 0; i < n; ++i) { pos[i] = p0 + i; cell[i] = (p0 + i) % ring; dring_pos[cell[i]] = p0 + i; }
        std::vector<ggml_fp16_t> m;
        fill_mask(m, dring_pos, nring, p0, n, WINDOW, false);
        set(d_emb, e.data(), sizeof(float) * e.size());
        set(d_pos, pos.data(), 4 * n); set(d_cell, cell.data(), 4 * n); set(d_mask, m.data(), 2 * m.size());
        if (ggml_backend_graph_compute(gpu, p.gpu.g) != GGML_STATUS_SUCCESS) fail("drafter graph failed");
        int32_t cand[DMAX][TOPK];
        float un[DMAX][TOPK], gate[DMAX][RANK];
        ggml_backend_tensor_get(d_cand, cand, 0, sizeof(cand[0]) * k);
        ggml_backend_tensor_get(d_unary, un, 0, sizeof(un[0]) * k);
        ggml_backend_tensor_get(d_gate, gate, 0, sizeof(gate[0]) * k);

        // greedy walk over the candidates: unary score plus a gated bigram term
        const auto * tp_ = fd->info("selector_predecessor.weight");
        const auto to = ggml_get_type_traits(tp_->type)->to_float;
        const size_t row = ggml_row_size(tp_->type, RANK);
        const uint8_t * prev = fd->data("selector_predecessor.weight"), * next = fd->data("selector_successor.weight");
        int made = 0;
        int32_t from = anchor;
        for (int i = 0; i < k; ++i) {
            float a[RANK], b[RANK], s[TOPK], sum = 0;
            to(prev + from * row, a, RANK);
            for (int r = 0; r < RANK; ++r) a[r] *= gate[i][r];
            int best = 0;
            for (int j = 0; j < TOPK; ++j) {
                if (cand[i][j] < 0 || cand[i][j] >= VOCAB) fail("drafter produced a bad candidate");
                to(next + cand[i][j] * row, b, RANK);
                s[j] = un[i][j];
                for (int r = 0; r < RANK; ++r) s[j] += a[r] * b[r];
                if (s[j] > s[best]) best = j;
            }
            for (int j = 0; j < TOPK; ++j) sum += std::exp(s[j] - s[best]);
            if (dprobs) dprobs[i] = 1.0f / sum;
            if (1.0f / sum < p_min) break;
            out[made++] = from = cand[i][best];
        }
        st.draft += since(t0); ++st.drafts;
        return made;
    }
    void prune(int64_t nring, int64_t nfull) {      // drop graphs of outgrown cache sizes and of prefill batches
        for (auto it = plans.begin(); it != plans.end();) {
            const auto & [n, rows, lg, r, full] = it->first;
            const bool old = r < nring || (n > 0 && (full < nfull || n > DMAX));
            it = old ? plans.erase(it) : std::next(it);
        }
    }
};

} // namespace wmg

static thread_local std::string g_err;
#define GUARD(bad, ...) try { __VA_ARGS__ } catch (const std::exception & e) { g_err = e.what(); return bad; }

static wmg::Engine & session(void * h) {
    if (!h) wmg::fail("session is closed");
    auto & e = *static_cast<wmg::Engine *>(h);
    if (e.needs_reopen) wmg::fail("graph failed; close and reopen the session");
    return e;
}

extern "C" {
// Raise this, and INTERFACE in muse_native.py, whenever a wmg_ function changes its arguments, results or meaning
int wmg_interface() { return 1; }
// Layers on the CPU, global layers whose history has a copy on the GPU, the positions that fit there, and the error of the
// GPU's attention over a long history in millionths (0: not measured, the context is short)
int wmg_layout(void * h, int64_t * out) {
    GUARD(1, auto & e = session(h); out[0] = e.n_cpu; out[1] = e.held; out[2] = e.held_cap; out[3] = int64_t(e.look_error * 1e6); return 0;)
}
const char * wmg_error() { return g_err.c_str(); }
void * wmg_open(const char * model, const char * drafter, const char * plugins, int n_ctx, int threads, int cpu_layers, int fast) {
    GUARD(nullptr, return new wmg::Engine(model, drafter, plugins, n_ctx, threads, cpu_layers, fast != 0);)
}
// Keep wmg_open and its original 128-token batch limit for existing callers.
void * wmg_open_batch(const char * model, const char * drafter, const char * plugins, int n_ctx, int threads,
                      int cpu_layers, int fast, int batch) {
    GUARD(nullptr, return new wmg::Engine(model, drafter, plugins, n_ctx, threads, cpu_layers, fast != 0, batch);)
}
// Keep the version-dependent model params struct on the C++ side. The
// returned vocab-only model is owned by the caller (llama_model_free).
llama_model * wmg_vocab_open(const char * path) {
    GUARD(nullptr,
        auto params = llama_model_default_params();
        params.vocab_only = true;
        params.n_gpu_layers = 0;
        auto * model = llama_model_load_from_file(path, params);
        if (!model) wmg::fail("cannot load Muse vocabulary");
        return model;
    )
}
// Inspect on error, without resetting or attempting to reuse a failed graph.
int wmg_needs_reopen(void * h) {
    return !h || static_cast<wmg::Engine *>(h)->needs_reopen;
}
// One CPU per real core out of `cpus`, for tests. Returns how many.
int wmg_real_cores(const char * root, const int32_t * cpus, int n, int32_t * out) {
    GUARD(-1, const auto r = wmg::real_cores(root, {cpus, cpus + n}); std::copy(r.begin(), r.end(), out); return int(r.size());)
}
int wmg_cpu_quota(const char * file) { GUARD(-1, return wmg::cpu_quota(file);) }
// The CPU attention on its own, computed in `shares` parts, for tests. Layouts are described in muse_attention.hpp.
void wmg_attention(const float * q, const uint16_t * k, const uint16_t * v, const uint16_t * mask, const int32_t * cells,
                   int64_t n, int rows, int shares, float * out) {
    const int64_t queries = int64_t(rows) * gqa::NQ;
    std::vector<float> part(shares * queries * gqa::PART);
    for (int i = 0; i < shares; ++i)
        gqa::partial(q, k, v, mask, cells, n, rows, 1.0f / std::sqrt(float(gqa::D)), i, shares, part.data() + i * queries * gqa::PART);
    gqa::merge(part.data(), shares, queries, 0, queries, out);
}
void wmg_close(void * h) { delete static_cast<wmg::Engine *>(h); }
int wmg_reset(void * h) { GUARD(1, session(h).reset(); return 0;) }
int wmg_decode(void * h, const int32_t * tok, int n, int rows, int32_t * ids, float * logits) {
    GUARD(1, session(h).decode(tok, n, rows, ids, logits); return 0;)
}
int wmg_rollback(void * h, int n) { GUARD(1, session(h).rollback(n); return 0;) }
// 1: the session now holds its first `keep` positions; 0: not possible, nothing changed (reset instead); -1: error
int wmg_truncate(void * h, int64_t expected, int64_t keep) {
    GUARD(-1, return session(h).truncate(expected, keep) ? 1 : 0;)
}
// Copies of cache rows, for keeping other conversations (see Engine::get_rows). A failed rebuild needs wmg_reset.
int wmg_get_rows(void * h, int64_t a, int64_t b, int recent, uint8_t * d, int64_t size) {
    GUARD(1, session(h).get_rows(a, b, recent != 0, d, size); return 0;)
}
int wmg_put_rows(void * h, int64_t a, int64_t b, int recent, const uint8_t * d, int64_t size) {
    GUARD(1, session(h).put_rows(a, b, recent != 0, d, size); return 0;)
}
// Lossless packing of rows (see Pack). n: positions; then the number of tensors with 512 and with 2,048 bytes per position.
// Returns the packed size, or -1 if it would exceed `cap`; raw size + 1 byte per tensor is always enough.
int64_t wmg_pack(const uint8_t * s, int64_t n, int small, int big, uint8_t * d, int64_t cap) {
    GUARD(-1, return wmg::Pack::pack(s, n, small, big, d, cap);)
}
// 0: `d` holds exactly the packed rows; 1: `s` is not valid
int wmg_unpack(const uint8_t * s, int64_t size, int64_t n, int small, int big, uint8_t * d) {
    GUARD(1, return wmg::Pack::unpack(s, size, n, small, big, d) ? 0 : 1;)
}
int wmg_rebuild(void * h, int64_t n) {          // n > 0: begin, 0: end
    GUARD(1, auto & e = session(h); if (n) e.rebuild_begin(n); else e.rebuild_end(); return 0;)
}
// greedy draft of k tokens plus the drafter's top probability at each step (no early stop)
int wmg_draft_p(void * h, int32_t anchor, int k, int32_t * out, float * probs) {
    GUARD(-1, auto & e = session(h); e.dprobs = probs; int n = -1;
          try { n = e.draft(anchor, k, 0.0f, out); } catch (...) { e.dprobs = nullptr; throw; }
          e.dprobs = nullptr; return n;)
}
int wmg_draft(void * h, int32_t anchor, int k, float p_min, int32_t * out) {
    GUARD(-1, return session(h).draft(anchor, k, p_min, out);)
}
void wmg_stats(void * h, double * out) {
    if (!out) return;
    if (!h) { std::fill_n(out, 7, 0.0); return; }
    const auto & s = static_cast<wmg::Engine *>(h)->st;
    const double v[] = {s.cpu, s.gpu, s.draft, double(s.passes), double(s.tokens), double(s.drafts), s.stream};
    std::copy(std::begin(v), std::end(v), out);
}
}
