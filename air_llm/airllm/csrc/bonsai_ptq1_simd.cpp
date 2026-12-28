#include "bonsai_ptq1_simd.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <pthread.h>
#include <sched.h>
#include <set>
#include <string>

#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
#include <immintrin.h>
#define WAYRA_BONSAI_AVX2 1
#if defined(__AVX512BW__) && defined(__AVX512VL__)
#define WAYRA_BONSAI_AVX512 1
#else
#define WAYRA_BONSAI_AVX512 0
#endif
#else
#define WAYRA_BONSAI_AVX2 0
#define WAYRA_BONSAI_AVX512 0
#endif

namespace wayra_bonsai {
namespace {

// ---------------------------------------------------------------- core discovery
std::vector<int> allowed_cpus() {
    cpu_set_t set;
    std::vector<int> out;
    if (pthread_getaffinity_np(pthread_self(), sizeof(set), &set) == 0) {
        for (int i = 0; i < CPU_SETSIZE; ++i) {
            if (CPU_ISSET(i, &set)) out.push_back(i);
        }
    }
    return out;
}

std::pair<int, int> cpu_physical_key(int cpu_id) {
    int pkg = 0, core = cpu_id;
    std::ifstream fp("/sys/devices/system/cpu/cpu" + std::to_string(cpu_id) + "/topology/physical_package_id");
    if (!(fp >> pkg)) pkg = 0;
    std::ifstream fc("/sys/devices/system/cpu/cpu" + std::to_string(cpu_id) + "/topology/core_id");
    if (!(fc >> core)) core = cpu_id;
    return {pkg, core};
}

// Returns one logical CPU per distinct physical core (preserving allowed affinity order),
// with optional caller_cpu prioritized so the caller's physical core is recognized.
std::vector<int> physical_core_cpus(const std::vector<int> & avail) {
    std::set<std::pair<int, int>> seen;
    std::vector<int> out;
    out.reserve(avail.size());
    for (int c : avail) {
        const auto key = cpu_physical_key(c);
        if (seen.insert(key).second) out.push_back(c);
    }
    return out;
}

int cgroup_cpu_quota() {
    std::ifstream in("/sys/fs/cgroup/cpu.max");
    double quota = 0.0, period = 0.0;
    if (in >> quota >> period && quota > 0.0 && period > 0.0) {
        return std::max(1, int(quota / period));
    }
    return 0;
}

void pin_current_thread(int cpu_id) {
    if (cpu_id < 0) return;
    cpu_set_t one;
    CPU_ZERO(&one);
    CPU_SET(cpu_id, &one);
    pthread_setaffinity_np(pthread_self(), sizeof(one), &one);
}

// ---------------------------------------------------------------- PTQ1_0 tables
// Precomputed 5-trit decode table matching PrismML's dequantize_row_ptq1_0 exactly.
constexpr auto make_trit_table() {
    std::array<std::array<int8_t, 5>, 256> t{};
    for (unsigned b = 0; b < 256; ++b) {
        unsigned v = b;
        for (int d = 0; d < 5; ++d) {
            v *= 3u;
            t[b][d] = static_cast<int8_t>(static_cast<int>(v >> 8) - 1);
            v &= 255u;
        }
    }
    return t;
}
constexpr auto kTrits = make_trit_table();

// Fast binary16 -> float with explicit fail-closed nonfinite detection (exp == 31).
inline bool decode_fp16_scale(const uint8_t * block, float & out) noexcept {
    const uint16_t bits = static_cast<uint16_t>(block[26]) |
                          static_cast<uint16_t>(uint16_t(block[27]) << 8);
    if ((bits & 0x7c00u) == 0x7c00u) return false; // NaN or Inf: reject fail-closed!
#if WAYRA_BONSAI_AVX2
    out = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits)));
#else
    const unsigned exp = (bits >> 10) & 31u;
    const unsigned frac = bits & 1023u;
    const float val = exp ? std::ldexp(float(1024u + frac), int(exp) - 25)
                          : std::ldexp(float(frac), -24);
    out = (bits & 0x8000u) ? -val : val;
#endif
    return true;
}

inline bool safe_mul(size_t a, size_t b, size_t & out) noexcept {
    if (a && b > std::numeric_limits<size_t>::max() / a) return false;
    out = a * b;
    return true;
}

#if WAYRA_BONSAI_AVX2
inline float hsum256(__m256 v) noexcept {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)));
}

// Pre-quantized symmetric Q8_0 activation block laid out in exact 5-depth x 26-byte PTQ1_0 order:
//   q[dep][ 0..15] = Stage 1 (dep*16 + 0..15), dep = 0..4
//   q[dep][16..23] = Stage 2 (80 + dep*8 + 0..7), dep = 0..4
//   q[dep][24..25] = Stage 3 (120 + dep*2 + 0..1), dep = 0..3; zero for dep = 4
//   q[dep][26..31] = 0 (padding ignores scale bytes 26..27 and 4 trailing bytes)
// Values are quantized to [-127, +127] (never -128) so _mm256_sign_epi8(q, trit) computes exact
// trit * q without overflow or bias_sum subtraction.
struct alignas(32) Q8ActBlock {
    int8_t q[5][32];
    float scale;
};

void quantize_activations_q8(const float * activations, size_t nt, size_t cols,
                             size_t n_blocks, Q8ActBlock * out) noexcept {
    const __m256 v_abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 v_min_q = _mm256_set1_ps(-127.0f);
    const __m256 v_max_q = _mm256_set1_ps(127.0f);
    for (size_t b = 0; b < n_blocks; ++b) {
        const size_t col0 = b * ptq_weights;
        for (size_t t = 0; t < nt; ++t) {
            const float * x = activations + t * cols + col0;
            Q8ActBlock & dst = out[b * nt + t];
            __m256 vmax = _mm256_setzero_ps();
            for (size_t i = 0; i < 128; i += 8) {
                vmax = _mm256_max_ps(vmax, _mm256_and_ps(_mm256_loadu_ps(x + i), v_abs_mask));
            }
            __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
            m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
            m128 = _mm_max_ss(m128, _mm_movehdup_ps(m128));
            const float amax = _mm_cvtss_f32(m128);
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            if (!(amax > 0.0f) || !std::isfinite(inv)) {
                dst.scale = 0.0f;
                std::memset(dst.q, 0, sizeof(dst.q));
                continue;
            }
            dst.scale = amax * (1.0f / 127.0f);
            const __m256 vinv = _mm256_set1_ps(inv);

            alignas(32) int8_t raw[128];
            for (size_t i = 0; i < 128; i += 16) {
                __m256 qf0 = _mm256_min_ps(v_max_q, _mm256_max_ps(v_min_q, _mm256_mul_ps(_mm256_loadu_ps(x + i + 0), vinv)));
                __m256 qf1 = _mm256_min_ps(v_max_q, _mm256_max_ps(v_min_q, _mm256_mul_ps(_mm256_loadu_ps(x + i + 8), vinv)));
                __m256i qi0 = _mm256_cvtps_epi32(qf0);
                __m256i qi1 = _mm256_cvtps_epi32(qf1);
                __m128i p0 = _mm_packs_epi32(_mm256_castsi256_si128(qi0), _mm256_extracti128_si256(qi0, 1));
                __m128i p1 = _mm_packs_epi32(_mm256_castsi256_si128(qi1), _mm256_extracti128_si256(qi1, 1));
                _mm_store_si128(reinterpret_cast<__m128i *>(raw + i), _mm_packs_epi16(p0, p1));
            }

            std::memset(dst.q, 0, sizeof(dst.q));
            for (int dep = 0; dep < 5; ++dep) {
                std::memcpy(dst.q[dep] + 0,  raw + dep * 16,     16);
                std::memcpy(dst.q[dep] + 16, raw + 80 + dep * 8,  8);
                if (dep < 4) {
                    dst.q[dep][24] = raw[120 + dep * 2 + 0];
                    dst.q[dep][25] = raw[120 + dep * 2 + 1];
                }
            }
        }
    }
}

inline __m256i load_ptq_block_safe(const uint8_t * w, bool safe_32) noexcept {
    if (safe_32) {
        return _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w));
    }
    alignas(32) uint8_t buf[32]{};
    std::memcpy(buf, w, ptq_bytes);
    return _mm256_load_si256(reinterpret_cast<const __m256i *>(buf));
}

// Fast 1-row 2-block unrolled PTQ1_0 GEMV (NT=1):
// Reads ONE contiguous linear DRAM stream per thread (2 adjacent 28-byte blocks = 56 bytes in the
// same cache line), branchless inner loop (EOF tail hoisted outside loop, NaN/Inf accumulated in
// bitmask and checked fail-closed at row exit), dual FMA accumulators (a0/a1) matching NT=2..8!
inline bool ptq1_dot_1row_2blk_nt1(const uint8_t * row_w,
                                   size_t n_blocks, bool last_row_is_eof,
                                   const Q8ActBlock * q8_blocks,
                                   float & out) noexcept {
#if WAYRA_BONSAI_AVX512
    const __m512i c80_5    = _mm512_set1_epi8(static_cast<char>(0x80));
    const __m512i cm42_5   = _mm512_set1_epi8(-42);
    const __m512i cp42_5   = _mm512_set1_epi8(42);
    const __m512i zero_5   = _mm512_setzero_si512();
    const __m512i onesu8_5 = _mm512_set1_epi8(1);
#else
    const __m256i c80    = _mm256_set1_epi8(static_cast<char>(0x80));
    const __m256i cm42   = _mm256_set1_epi8(-42);
    const __m256i cp42   = _mm256_set1_epi8(42);
    const __m256i onesu8 = _mm256_set1_epi8(1);
#endif
    const __m256i ones16 = _mm256_set1_epi16(1);

    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    uint32_t bad_scales = 0;

    // Fast branchless interior loop: every pair (b, b+1) has >= 32 bytes remaining after w1.
    const size_t fast_pairs_end = (last_row_is_eof && n_blocks >= 2) ? (n_blocks - 2) : (n_blocks & ~size_t(1));
    size_t b = 0;
    for (; b < fast_pairs_end; b += 2) {
        const uint8_t * w0 = row_w + b * ptq_bytes;
        const uint8_t * w1 = row_w + (b + 1) * ptq_bytes;
        const uint16_t h0 = static_cast<uint16_t>(w0[26]) | static_cast<uint16_t>(uint16_t(w0[27]) << 8);
        const uint16_t h1 = static_cast<uint16_t>(w1[26]) | static_cast<uint16_t>(uint16_t(w1[27]) << 8);
        bad_scales |= static_cast<uint32_t>((h0 & 0x7c00u) == 0x7c00u) |
                      static_cast<uint32_t>((h1 & 0x7c00u) == 0x7c00u);

        const __m128 dv = _mm_mul_ps(
            _mm_cvtph_ps(_mm_setr_epi16(h0, h1, 0, 0, 0, 0, 0, 0)),
            _mm_setr_ps(q8_blocks[b].scale, q8_blocks[b + 1].scale, 0.0f, 0.0f));
        const __m256i raw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w0));
        const __m256i raw1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w1));
        const __m256i * qv0 = reinterpret_cast<const __m256i *>(q8_blocks[b].q);
        const __m256i * qv1 = reinterpret_cast<const __m256i *>(q8_blocks[b + 1].q);

#if WAYRA_BONSAI_AVX512
        __m512i vs = _mm512_xor_si512(_mm512_inserti64x4(_mm512_castsi256_si512(raw0), raw1, 1), c80_5);
        __m512i s512 = _mm512_setzero_si512();
        for (int dep = 0; dep < 5; ++dep) {
            const __m512i q5 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_load_si256(qv0 + dep)),
                                                  _mm256_load_si256(qv1 + dep), 1);
            const __mmask64 km_pos = _mm512_cmpgt_epi8_mask(vs, cp42_5);
            const __mmask64 km_neg = _mm512_cmpgt_epi8_mask(cm42_5, vs);
            __m512i p = _mm512_maskz_mov_epi8(km_pos, q5);
            p = _mm512_mask_sub_epi8(p, km_neg, zero_5, q5);
            s512 = _mm512_add_epi16(s512, _mm512_maddubs_epi16(onesu8_5, p));
            if (dep < 4) vs = _mm512_add_epi8(_mm512_add_epi8(vs, vs), vs);
        }
        const __m256i s0 = _mm512_castsi512_si256(s512);
        const __m256i s1 = _mm512_extracti64x4_epi64(s512, 1);
#else
        __m256i vs0 = _mm256_xor_si256(raw0, c80);
        __m256i vs1 = _mm256_xor_si256(raw1, c80);
        __m256i s0 = _mm256_setzero_si256();
        __m256i s1 = _mm256_setzero_si256();
        for (int dep = 0; dep < 5; ++dep) {
            const __m256i q0 = _mm256_load_si256(qv0 + dep);
            const __m256i q1 = _mm256_load_si256(qv1 + dep);
            const __m256i t0 = _mm256_sub_epi8(_mm256_cmpgt_epi8(cm42, vs0), _mm256_cmpgt_epi8(vs0, cp42));
            const __m256i t1 = _mm256_sub_epi8(_mm256_cmpgt_epi8(cm42, vs1), _mm256_cmpgt_epi8(vs1, cp42));
            s0 = _mm256_add_epi16(s0, _mm256_maddubs_epi16(onesu8, _mm256_sign_epi8(q0, t0)));
            s1 = _mm256_add_epi16(s1, _mm256_maddubs_epi16(onesu8, _mm256_sign_epi8(q1, t1)));
            if (dep < 4) {
                vs0 = _mm256_add_epi8(_mm256_add_epi8(vs0, vs0), vs0);
                vs1 = _mm256_add_epi8(_mm256_add_epi8(vs1, vs1), vs1);
            }
        }
#endif
        a0 = _mm256_fmadd_ps(_mm256_set1_ps(_mm_cvtss_f32(dv)),
                             _mm256_cvtepi32_ps(_mm256_madd_epi16(s0, ones16)), a0);
        a1 = _mm256_fmadd_ps(_mm256_set1_ps(_mm_cvtss_f32(_mm_shuffle_ps(dv, dv, 1))),
                             _mm256_cvtepi32_ps(_mm256_madd_epi16(s1, ones16)), a1);
    }
    if (bad_scales != 0) return false;
    // Safe tail for last_row_is_eof or odd n_blocks (at most 2 blocks per tensor!)
    for (; b < n_blocks; ++b) {
        const uint8_t * w = row_w + b * ptq_bytes;
        float d = 0.0f;
        if (!decode_fp16_scale(w, d)) return false;
        const float sc = d * q8_blocks[b].scale;
        if (sc != 0.0f) {
            const __m256i c80_t = _mm256_set1_epi8(static_cast<char>(0x80));
            const __m256i cm42_t = _mm256_set1_epi8(-42);
            const __m256i cp42_t = _mm256_set1_epi8(42);
            const __m256i onesu8_t = _mm256_set1_epi8(1);
            const bool safe = !(last_row_is_eof && (b + 1 == n_blocks));
            __m256i vs = _mm256_xor_si256(load_ptq_block_safe(w, safe), c80_t);
            __m256i s = _mm256_setzero_si256();
            const __m256i * qv = reinterpret_cast<const __m256i *>(q8_blocks[b].q);
            for (int dep = 0; dep < 5; ++dep) {
                const __m256i t = _mm256_sub_epi8(_mm256_cmpgt_epi8(cm42_t, vs), _mm256_cmpgt_epi8(vs, cp42_t));
                s = _mm256_add_epi16(s, _mm256_maddubs_epi16(onesu8_t, _mm256_sign_epi8(_mm256_load_si256(qv + dep), t)));
                if (dep < 4) vs = _mm256_add_epi8(_mm256_add_epi8(vs, vs), vs);
            }
            __m256 & dst_acc = (b & 1u) ? a1 : a0;
            dst_acc = _mm256_fmadd_ps(_mm256_set1_ps(sc), _mm256_cvtepi32_ps(_mm256_madd_epi16(s, ones16)), dst_acc);
        }
    }
    const float y = hsum256(_mm256_add_ps(a0, a1));
    if (!std::isfinite(y)) return false;
    out = y;
    return true;
}

// Compact unsigned Q8 activation block (160 B = 5 cache lines, zero padding) for NT=2..8:
//   q[dep][i] = uint8_t(int(q_signed[dep][i]) + 128) on valid lanes (0..25 for dep<4, 0..23 for dep==4)
//   q[dep][i] = 0 on padding lanes (26..31 for dep<4, 24..31 for dep==4)
// Using _mm256_maddubs_epi16(q_u8, trit) eliminates _mm256_sign_epi8 completely; subtracting
// sbias = _mm256_maddubs_epi16(m128u8, sum_dep(trit)) ONCE per block recovers the bit-exact
// signed int16 dot product matching ptq1_dot_1row_2blk_nt1 on every lane (0.000e+00 diff).
struct alignas(32) U8ActBlock {
    uint8_t q[5][32];
};

void quantize_activations_u8(const float * activations, size_t nt, size_t cols,
                             size_t n_blocks, U8ActBlock * out_u8, float * out_scales) noexcept {
    const __m256 v_abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 v_min_q = _mm256_set1_ps(-127.0f);
    const __m256 v_max_q = _mm256_set1_ps(127.0f);
    const __m256i v_128_26 = _mm256_setr_epi8(
        (char)128,(char)128,(char)128,(char)128,(char)128,(char)128,(char)128,(char)128,
        (char)128,(char)128,(char)128,(char)128,(char)128,(char)128,(char)128,(char)128,
        (char)128,(char)128,(char)128,(char)128,(char)128,(char)128,(char)128,(char)128,
        (char)128,(char)128, 0, 0, 0, 0, 0, 0);
    const __m256i v_128_24 = _mm256_setr_epi8(
        (char)128,(char)128,(char)128,(char)128,(char)128,(char)128,(char)128,(char)128,
        (char)128,(char)128,(char)128,(char)128,(char)128,(char)128,(char)128,(char)128,
        (char)128,(char)128,(char)128,(char)128,(char)128,(char)128,(char)128,(char)128,
        0, 0, 0, 0, 0, 0, 0, 0);
    for (size_t b = 0; b < n_blocks; ++b) {
        const size_t col0 = b * ptq_weights;
        for (size_t t = 0; t < nt; ++t) {
            const float * x = activations + t * cols + col0;
            const size_t idx = b * nt + t;
            U8ActBlock & dst = out_u8[idx];
            __m256 vmax = _mm256_setzero_ps();
            for (size_t i = 0; i < 128; i += 8) {
                vmax = _mm256_max_ps(vmax, _mm256_and_ps(_mm256_loadu_ps(x + i), v_abs_mask));
            }
            __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
            m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
            m128 = _mm_max_ss(m128, _mm_movehdup_ps(m128));
            const float amax = _mm_cvtss_f32(m128);
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            if (!(amax > 0.0f) || !std::isfinite(inv)) {
                out_scales[idx] = 0.0f;
                for (int dep = 0; dep < 4; ++dep) {
                    _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[dep]), v_128_26);
                }
                _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[4]), v_128_24);
                continue;
            }
            out_scales[idx] = amax * (1.0f / 127.0f);
            const __m256 vinv = _mm256_set1_ps(inv);

            alignas(32) int8_t raw[128];
            for (size_t i = 0; i < 128; i += 16) {
                __m256 qf0 = _mm256_min_ps(v_max_q, _mm256_max_ps(v_min_q, _mm256_mul_ps(_mm256_loadu_ps(x + i + 0), vinv)));
                __m256 qf1 = _mm256_min_ps(v_max_q, _mm256_max_ps(v_min_q, _mm256_mul_ps(_mm256_loadu_ps(x + i + 8), vinv)));
                __m256i qi0 = _mm256_cvtps_epi32(qf0);
                __m256i qi1 = _mm256_cvtps_epi32(qf1);
                __m128i p0 = _mm_packs_epi32(_mm256_castsi256_si128(qi0), _mm256_extracti128_si256(qi0, 1));
                __m128i p1 = _mm_packs_epi32(_mm256_castsi256_si128(qi1), _mm256_extracti128_si256(qi1, 1));
                _mm_store_si128(reinterpret_cast<__m128i *>(raw + i), _mm_packs_epi16(p0, p1));
            }

            alignas(32) int8_t tmp[32];
            for (int dep = 0; dep < 5; ++dep) {
                std::memset(tmp, 0, sizeof(tmp));
                std::memcpy(tmp + 0,  raw + dep * 16,     16);
                std::memcpy(tmp + 16, raw + 80 + dep * 8,  8);
                if (dep < 4) {
                    tmp[24] = raw[120 + dep * 2 + 0];
                    tmp[25] = raw[120 + dep * 2 + 1];
                }
                const __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i *>(tmp));
                _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[dep]),
                                   _mm256_add_epi8(v, dep < 4 ? v_128_26 : v_128_24));
            }
        }
    }
}

// Fast bit-exact PTQ1_0 x NT-token dot product (NT in 2..8):
//  - Eliminates vpsignb completely using unsigned q_u8 = q + 128 and single-instruction-per-block
//    sbias = vpmaddubsw(128, sum_dep(tv)) — bit-for-bit identical int16 dot to NT=1!
//  - 2-block unrolled branchless interior loop (hoisted EOF tail, bitmask NaN/Inf scale check)
//  - Register-resident a0/a1 accumulators for NT <= 4 (zero stack traffic!); 4-wide sub-tile for NT=5..8
template <int NT>
inline bool ptq1_row_dot_u8(const uint8_t * row_w, size_t n_blocks, bool last_row_is_eof,
                            const U8ActBlock * u8, const float * scales, float * out_nt) noexcept {
    static_assert(NT >= 2 && NT <= 8, "ptq1_row_dot_u8 supports NT in 2..8");
    const __m256i c80    = _mm256_set1_epi8(static_cast<char>(0x80));
    const __m256i cm42   = _mm256_set1_epi8(-42);
    const __m256i cp42   = _mm256_set1_epi8(42);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i mask24 = _mm256_setr_epi8(
        -1,-1,-1,-1,-1,-1,-1,-1, -1,-1,-1,-1,-1,-1,-1,-1, -1,-1,-1,-1,-1,-1,-1,-1, 0,0,0,0,0,0,0,0);
    const __m256i m128u8 = _mm256_setr_epi8(
        (char)128,(char)128,(char)128,(char)128,(char)128,(char)128,(char)128,(char)128,
        (char)128,(char)128,(char)128,(char)128,(char)128,(char)128,(char)128,(char)128,
        (char)128,(char)128,(char)128,(char)128,(char)128,(char)128,(char)128,(char)128,
        (char)128,(char)128, 0, 0, 0, 0, 0, 0);

    constexpr bool kRegAcc = (NT <= 4);
    __m256 a0_reg[kRegAcc ? NT : 1];
    __m256 a1_reg[kRegAcc ? NT : 1];
    alignas(32) float a0_mem[kRegAcc ? 1 : NT][8]{};
    alignas(32) float a1_mem[kRegAcc ? 1 : NT][8]{};
    if constexpr (kRegAcc) {
        for (int t = 0; t < NT; ++t) {
            a0_reg[t] = _mm256_setzero_ps();
            a1_reg[t] = _mm256_setzero_ps();
        }
    }

    auto do_blk = [&](const __m256i raw, size_t bi, float d, bool is_odd) noexcept {
        __m256i vs = _mm256_xor_si256(raw, c80);
        const U8ActBlock * qb = u8 + bi * NT;
        const float * sb = scales + bi * NT;

        if constexpr (NT <= 4) {
            __m256i tsum = _mm256_setzero_si256();
            __m256i sv[NT];
            for (int t = 0; t < NT; ++t) sv[t] = _mm256_setzero_si256();
            for (int dep = 0; dep < 5; ++dep) {
                const __m256i tv = _mm256_sub_epi8(_mm256_cmpgt_epi8(cm42, vs), _mm256_cmpgt_epi8(vs, cp42));
                if (dep < 4) {
                    vs = _mm256_add_epi8(_mm256_add_epi8(vs, vs), vs);
                    tsum = _mm256_add_epi8(tsum, tv);
                } else {
                    tsum = _mm256_add_epi8(tsum, _mm256_and_si256(tv, mask24));
                }
                for (int t = 0; t < NT; ++t) {
                    sv[t] = _mm256_add_epi16(sv[t], _mm256_maddubs_epi16(
                        _mm256_load_si256(reinterpret_cast<const __m256i *>(qb[t].q[dep])), tv));
                }
            }
            const __m256i sbias = _mm256_maddubs_epi16(m128u8, tsum);
            for (int t = 0; t < NT; ++t) {
                const __m256 term = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_sub_epi16(sv[t], sbias), ones16));
                const __m256 vsc = _mm256_set1_ps(d * sb[t]);
                if (is_odd) a1_reg[t] = _mm256_fmadd_ps(vsc, term, a1_reg[t]);
                else        a0_reg[t] = _mm256_fmadd_ps(vsc, term, a0_reg[t]);
            }
        } else {
            alignas(32) __m256i tr[5];
            __m256i tsum = _mm256_setzero_si256();
            __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
            __m256i s2 = _mm256_setzero_si256(), s3 = _mm256_setzero_si256();
            for (int dep = 0; dep < 5; ++dep) {
                const __m256i tv = _mm256_sub_epi8(_mm256_cmpgt_epi8(cm42, vs), _mm256_cmpgt_epi8(vs, cp42));
                tr[dep] = tv;
                if (dep < 4) {
                    vs = _mm256_add_epi8(_mm256_add_epi8(vs, vs), vs);
                    tsum = _mm256_add_epi8(tsum, tv);
                } else {
                    tsum = _mm256_add_epi8(tsum, _mm256_and_si256(tv, mask24));
                }
                s0 = _mm256_add_epi16(s0, _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i *>(qb[0].q[dep])), tv));
                s1 = _mm256_add_epi16(s1, _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i *>(qb[1].q[dep])), tv));
                s2 = _mm256_add_epi16(s2, _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i *>(qb[2].q[dep])), tv));
                s3 = _mm256_add_epi16(s3, _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i *>(qb[3].q[dep])), tv));
            }
            const __m256i sbias = _mm256_maddubs_epi16(m128u8, tsum);
            const __m256i sv0[4] = {s0, s1, s2, s3};
            for (int k = 0; k < 4; ++k) {
                float * dst = is_odd ? a1_mem[k] : a0_mem[k];
                _mm256_store_ps(dst, _mm256_fmadd_ps(_mm256_set1_ps(d * sb[k]),
                    _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_sub_epi16(sv0[k], sbias), ones16)),
                    _mm256_load_ps(dst)));
            }
            constexpr int rem = NT - 4;
            __m256i sr[rem];
            for (int k = 0; k < rem; ++k) sr[k] = _mm256_setzero_si256();
            for (int dep = 0; dep < 5; ++dep) {
                const __m256i tv = tr[dep];
                for (int k = 0; k < rem; ++k) {
                    sr[k] = _mm256_add_epi16(sr[k], _mm256_maddubs_epi16(
                        _mm256_load_si256(reinterpret_cast<const __m256i *>(qb[4 + k].q[dep])), tv));
                }
            }
            for (int k = 0; k < rem; ++k) {
                float * dst = is_odd ? a1_mem[4 + k] : a0_mem[4 + k];
                _mm256_store_ps(dst, _mm256_fmadd_ps(_mm256_set1_ps(d * sb[4 + k]),
                    _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_sub_epi16(sr[k], sbias), ones16)),
                    _mm256_load_ps(dst)));
            }
        }
    };

    uint32_t bad_scales = 0;
    const size_t fast_pairs_end = (last_row_is_eof && n_blocks >= 2) ? (n_blocks - 2) : (n_blocks & ~size_t(1));
    size_t b = 0;
    for (; b < fast_pairs_end; b += 2) {
        const uint8_t * w0 = row_w + b * ptq_bytes;
        const uint8_t * w1 = row_w + (b + 1) * ptq_bytes;
        const uint16_t h0 = static_cast<uint16_t>(w0[26]) | static_cast<uint16_t>(uint16_t(w0[27]) << 8);
        const uint16_t h1 = static_cast<uint16_t>(w1[26]) | static_cast<uint16_t>(uint16_t(w1[27]) << 8);
        bad_scales |= static_cast<uint32_t>((h0 & 0x7c00u) == 0x7c00u) |
                      static_cast<uint32_t>((h1 & 0x7c00u) == 0x7c00u);
        const __m128 dv = _mm_cvtph_ps(_mm_setr_epi16(h0, h1, 0, 0, 0, 0, 0, 0));
        do_blk(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(w0)), b, _mm_cvtss_f32(dv), false);
        do_blk(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(w1)), b + 1,
               _mm_cvtss_f32(_mm_shuffle_ps(dv, dv, 1)), true);
    }
    if (bad_scales != 0) return false;
    for (; b < n_blocks; ++b) {
        const uint8_t * w = row_w + b * ptq_bytes;
        float d = 0.0f;
        if (!decode_fp16_scale(w, d)) return false;
        const bool safe = !(last_row_is_eof && (b + 1 == n_blocks));
        do_blk(load_ptq_block_safe(w, safe), b, d, (b & 1u) != 0);
    }
    for (int t = 0; t < NT; ++t) {
        float sum = 0.0f;
        if constexpr (kRegAcc) {
            sum = hsum256(_mm256_add_ps(a0_reg[t], a1_reg[t]));
        } else {
            sum = hsum256(_mm256_add_ps(_mm256_load_ps(a0_mem[t]), _mm256_load_ps(a1_mem[t])));
        }
        if (!std::isfinite(sum)) return false;
        out_nt[t] = sum;
    }
    return true;
}
#else
// Scalar fallback single-row PTQ1_0 x NT-token dot product (used only when AVX2 is unavailable).
template <int NT>
bool ptq1_row_dot_scalar(const uint8_t * row_w, size_t n_blocks, size_t cols,
                         const float * x, float * out_nt) noexcept {
    double acc[NT]{};
    for (size_t b = 0; b < n_blocks; ++b) {
        const uint8_t * w = row_w + b * ptq_bytes;
        float d = 0.0f;
        if (!decode_fp16_scale(w, d)) return false;
        if (d == 0.0f) continue;
        const float * xb = x + b * ptq_weights;
        double sums[NT]{};
        auto accum = [&](const uint8_t * p, size_t lanes, size_t depth, size_t start) {
            for (size_t lane = 0; lane < lanes; ++lane) {
                const auto & codes = kTrits[p[lane]];
                for (size_t dep = 0; dep < depth; ++dep) {
                    const int tr = codes[dep];
                    if (tr == 0) continue;
                    const size_t ix = start + dep * lanes + lane;
                    if (tr > 0) {
                        for (int t = 0; t < NT; ++t) sums[t] += xb[size_t(t) * cols + ix];
                    } else {
                        for (int t = 0; t < NT; ++t) sums[t] -= xb[size_t(t) * cols + ix];
                    }
                }
            }
        };
        accum(w + 0,  16, 5, 0);
        accum(w + 16, 8,  5, 80);
        accum(w + 24, 2,  4, 120);
        for (int t = 0; t < NT; ++t) acc[t] += double(d) * sums[t];
    }
    for (int t = 0; t < NT; ++t) {
        if (!std::isfinite(acc[t]) || std::abs(acc[t]) > std::numeric_limits<float>::max()) return false;
        out_nt[t] = static_cast<float>(acc[t]);
    }
    return true;
}
#endif

template <int NT>
PtqStatus dispatch_ptq1_multi(WorkerPool & pool, const PtqProjTarget * targets, size_t n_targets,
                              size_t row_bytes, size_t n_blocks, size_t cols,
                              const float * activations) noexcept {
#if WAYRA_BONSAI_AVX2
    thread_local std::vector<Q8ActBlock> q8_buf;
    thread_local std::vector<U8ActBlock> u8_buf;
    thread_local std::vector<float> sc_buf;
    const Q8ActBlock * q8_ptr = nullptr;
    const U8ActBlock * u8_ptr = nullptr;
    const float * sc_ptr = nullptr;
    if constexpr (NT == 1) {
        if (q8_buf.size() < n_blocks) {
            try { q8_buf.resize(n_blocks); } catch (...) { return PtqStatus::extent; }
        }
        quantize_activations_q8(activations, 1, cols, n_blocks, q8_buf.data());
        q8_ptr = q8_buf.data();
    } else {
        const size_t need = n_blocks * NT;
        if (u8_buf.size() < need || sc_buf.size() < need) {
            try { u8_buf.resize(need); sc_buf.resize(need); } catch (...) { return PtqStatus::extent; }
        }
        quantize_activations_u8(activations, NT, cols, n_blocks, u8_buf.data(), sc_buf.data());
        u8_ptr = u8_buf.data();
        sc_ptr = sc_buf.data();
    }
#endif
    std::atomic<bool> failed{false};
    // Dynamic 128-row work-stealing tiles balance SMT vs non-SMT cores with zero straggler penalty
    // while keeping each tile ~140-480 KiB contiguous for DRAM prefetcher efficiency.
    std::array<std::atomic<size_t>, 4> cursors{};
    constexpr size_t kRowTile = 128;
    // NT==1 is DRAM-bound (physical cores only); NT>=2 is ALU-bound (SMT hides Port-0 & L2 latency).
    pool.parallel_for([&](int /*tid*/, int /*nth*/) {
        for (size_t k = 0; k < n_targets; ++k) {
            if (failed.load(std::memory_order_relaxed)) return;
            const auto & tgt = targets[k];
            const size_t out_rows = tgt.out_rows;
            while (true) {
                if (failed.load(std::memory_order_relaxed)) return;
                const size_t r0 = (k < cursors.size())
                    ? cursors[k].fetch_add(kRowTile, std::memory_order_relaxed)
                    : out_rows;
                if (r0 >= out_rows) break;
                const size_t r1 = std::min(r0 + kRowTile, out_rows);
#if WAYRA_BONSAI_AVX2
                if constexpr (NT == 1) {
                    for (size_t r = r0; r < r1; ++r) {
                        float y = 0.0f;
                        if (!ptq1_dot_1row_2blk_nt1(tgt.weights + r * row_bytes, n_blocks,
                                                    r + 1 == out_rows, q8_ptr, y)) {
                            failed.store(true, std::memory_order_relaxed);
                            return;
                        }
                        tgt.output[r] = y;
                    }
                    continue;
                } else {
                    float row_out[NT];
                    for (size_t r = r0; r < r1; ++r) {
                        if (!ptq1_row_dot_u8<NT>(tgt.weights + r * row_bytes, n_blocks,
                                                 r + 1 == out_rows, u8_ptr, sc_ptr, row_out)) {
                            failed.store(true, std::memory_order_relaxed);
                            return;
                        }
                        for (int t = 0; t < NT; ++t) {
                            tgt.output[size_t(t) * out_rows + r] = row_out[t];
                        }
                    }
                    continue;
                }
#else
                float row_out[NT];
                for (size_t r = r0; r < r1; ++r) {
                    if (!ptq1_row_dot_scalar<NT>(tgt.weights + r * row_bytes, n_blocks, cols,
                                                 activations, row_out)) {
                        failed.store(true, std::memory_order_relaxed);
                        return;
                    }
                    for (int t = 0; t < NT; ++t) {
                        tgt.output[size_t(t) * out_rows + r] = row_out[t];
                    }
                }
#endif
            }
        }
    }, /*use_smt=*/(NT >= 2));
    return failed.load(std::memory_order_relaxed) ? PtqStatus::nonfinite : PtqStatus::ok;
}

inline float silu_mul(float g, float u) noexcept {
    const float e = std::exp(-std::abs(g));
    const float sig = g < 0.0f ? (e / (1.0f + e)) : (1.0f / (1.0f + e));
    return g * sig * u;
}

template <int NT>
PtqStatus dispatch_ptq1_swiglu(WorkerPool & pool,
                               const uint8_t * w_gate, const uint8_t * w_up,
                               size_t row_bytes, size_t n_blocks, size_t out_rows, size_t cols,
                               const float * activations, float * output) noexcept {
#if WAYRA_BONSAI_AVX2
    thread_local std::vector<Q8ActBlock> q8_buf;
    thread_local std::vector<U8ActBlock> u8_buf;
    thread_local std::vector<float> sc_buf;
    const Q8ActBlock * q8_ptr = nullptr;
    const U8ActBlock * u8_ptr = nullptr;
    const float * sc_ptr = nullptr;
    if constexpr (NT == 1) {
        if (q8_buf.size() < n_blocks) {
            try { q8_buf.resize(n_blocks); } catch (...) { return PtqStatus::extent; }
        }
        quantize_activations_q8(activations, 1, cols, n_blocks, q8_buf.data());
        q8_ptr = q8_buf.data();
    } else {
        const size_t need = n_blocks * NT;
        if (u8_buf.size() < need || sc_buf.size() < need) {
            try { u8_buf.resize(need); sc_buf.resize(need); } catch (...) { return PtqStatus::extent; }
        }
        quantize_activations_u8(activations, NT, cols, n_blocks, u8_buf.data(), sc_buf.data());
        u8_ptr = u8_buf.data();
        sc_ptr = sc_buf.data();
    }
#endif
    std::atomic<bool> failed{false};
    // Dynamic 256-row tiles: 256 floats (1 KiB) gate_local fits inside L1D, streams w_gate then w_up
    // contiguously (286 KiB each), and balances heterogeneous SMT/non-SMT cores with zero stragglers.
    std::atomic<size_t> cursor{0};
    constexpr size_t kSwigluTile = 256;
    pool.parallel_for([&](int /*tid*/, int /*nth*/) {
        float gate_local[kSwigluTile * NT];
        while (true) {
            if (failed.load(std::memory_order_relaxed)) return;
            const size_t r0 = cursor.fetch_add(kSwigluTile, std::memory_order_relaxed);
            if (r0 >= out_rows) break;
            const size_t r1 = std::min(r0 + kSwigluTile, out_rows);
            const size_t n_local = r1 - r0;
#if WAYRA_BONSAI_AVX2
            if constexpr (NT == 1) {
                for (size_t rg = r0; rg < r1; ++rg) {
                    float g = 0.0f;
                    if (!ptq1_dot_1row_2blk_nt1(w_gate + rg * row_bytes, n_blocks, rg + 1 == out_rows, q8_ptr, g)) {
                        failed.store(true, std::memory_order_relaxed);
                        return;
                    }
                    gate_local[rg - r0] = g;
                }
                for (size_t r = r0; r < r1; ++r) {
                    float u = 0.0f;
                    if (!ptq1_dot_1row_2blk_nt1(w_up + r * row_bytes, n_blocks, r + 1 == out_rows, q8_ptr, u)) {
                        failed.store(true, std::memory_order_relaxed);
                        return;
                    }
                    const float v = silu_mul(gate_local[r - r0], u);
                    if (!std::isfinite(v)) {
                        failed.store(true, std::memory_order_relaxed);
                        return;
                    }
                    output[r] = v;
                }
                continue;
            } else {
                float g_out[NT], u_out[NT];
                for (size_t rg = r0; rg < r1; ++rg) {
                    if (!ptq1_row_dot_u8<NT>(w_gate + rg * row_bytes, n_blocks, rg + 1 == out_rows,
                                             u8_ptr, sc_ptr, g_out)) {
                        failed.store(true, std::memory_order_relaxed);
                        return;
                    }
                    for (int t = 0; t < NT; ++t) gate_local[size_t(t) * n_local + (rg - r0)] = g_out[t];
                }
                for (size_t r = r0; r < r1; ++r) {
                    if (!ptq1_row_dot_u8<NT>(w_up + r * row_bytes, n_blocks, r + 1 == out_rows,
                                             u8_ptr, sc_ptr, u_out)) {
                        failed.store(true, std::memory_order_relaxed);
                        return;
                    }
                    for (int t = 0; t < NT; ++t) {
                        const float v = silu_mul(gate_local[size_t(t) * n_local + (r - r0)], u_out[t]);
                        if (!std::isfinite(v)) {
                            failed.store(true, std::memory_order_relaxed);
                            return;
                        }
                        output[size_t(t) * out_rows + r] = v;
                    }
                }
                continue;
            }
#else
            float g_out[NT], u_out[NT];
            for (size_t rg = r0; rg < r1; ++rg) {
                if (!ptq1_row_dot_scalar<NT>(w_gate + rg * row_bytes, n_blocks, cols,
                                             activations, g_out)) {
                    failed.store(true, std::memory_order_relaxed);
                    return;
                }
                for (int t = 0; t < NT; ++t) gate_local[size_t(t) * n_local + (rg - r0)] = g_out[t];
            }
            for (size_t r = r0; r < r1; ++r) {
                if (!ptq1_row_dot_scalar<NT>(w_up + r * row_bytes, n_blocks, cols,
                                             activations, u_out)) {
                    failed.store(true, std::memory_order_relaxed);
                    return;
                }
                for (int t = 0; t < NT; ++t) {
                    const float v = silu_mul(gate_local[size_t(t) * n_local + (r - r0)], u_out[t]);
                    if (!std::isfinite(v)) {
                        failed.store(true, std::memory_order_relaxed);
                        return;
                    }
                    output[size_t(t) * out_rows + r] = v;
                }
            }
#endif
        }
    }, /*use_smt=*/(NT >= 2));
    return failed.load(std::memory_order_relaxed) ? PtqStatus::nonfinite : PtqStatus::ok;
}

template <int NT>
PtqStatus dispatch_ptq1(WorkerPool & pool, const uint8_t * weights, size_t row_bytes,
                        size_t n_blocks, size_t out_rows, size_t cols,
                        const float * activations, float * output) noexcept {
    PtqProjTarget tgt{weights, out_rows * row_bytes, out_rows, output};
    return dispatch_ptq1_multi<NT>(pool, &tgt, 1, row_bytes, n_blocks, cols, activations);
}

} // namespace

// ---------------------------------------------------------------- WorkerPool
WorkerPool::WorkerPool(int requested_threads) {
    const auto avail = allowed_cpus();
    const auto phys = physical_core_cpus(avail);
    const int n_phys = phys.empty() ? 1 : int(phys.size());
    const int n_logical = avail.empty() ? n_phys : int(avail.size());
    const int quota = cgroup_cpu_quota();
    if (requested_threads > 0) {
        const int n = std::max(1, std::min(requested_threads, 64));
        n_phys_threads_ = n;
        n_smt_threads_ = n;
    } else {
        int np = n_phys;
        int ns = n_logical;
        if (quota > 0) {
            np = std::min(np, quota);
            ns = std::min(ns, quota);
        }
        n_phys_threads_ = std::max(1, std::min(np, 64));
        n_smt_threads_ = std::max(n_phys_threads_, std::min(ns, 64));
    }

    // Pin tid 1..n_phys_threads_-1 to distinct physical cores (skipping caller's physical core),
    // and tid n_phys_threads_..n_smt_threads_-1 to the remaining SMT sibling logical CPUs.
    const int caller_cpu = sched_getcpu();
    const auto caller_key = (caller_cpu >= 0) ? cpu_physical_key(caller_cpu) : std::pair<int, int>{-1, -1};
    std::vector<int> worker_cpus;
    worker_cpus.reserve(avail.size());
    std::set<int> added;
    for (int c : phys) {
        if (caller_cpu >= 0 && cpu_physical_key(c) == caller_key) continue;
        worker_cpus.push_back(c);
        added.insert(c);
    }
    for (int c : avail) {
        if (c == caller_cpu || added.count(c)) continue;
        worker_cpus.push_back(c);
        added.insert(c);
    }
    for (int tid = 1; tid < n_smt_threads_; ++tid) {
        const int cpu_id = (size_t(tid - 1) < worker_cpus.size()) ? worker_cpus[tid - 1] : -1;
        const bool is_smt = (tid >= n_phys_threads_);
        workers_.emplace_back(&WorkerPool::worker_loop, this, tid, cpu_id, is_smt);
    }
}

WorkerPool::~WorkerPool() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_.store(true, std::memory_order_seq_cst);
        epoch_phys_.fetch_add(1, std::memory_order_seq_cst);
        epoch_smt_.fetch_add(1, std::memory_order_seq_cst);
    }
    cv_phys_.notify_all();
    cv_smt_.notify_all();
    for (auto & w : workers_) {
        if (w.joinable()) w.join();
    }
}

void WorkerPool::worker_loop(int tid, int cpu_id, bool is_smt) {
    pin_current_thread(cpu_id);
    std::atomic<uint64_t> & my_epoch = is_smt ? epoch_smt_ : epoch_phys_;
    std::atomic<int> & my_sleeping = is_smt ? sleeping_smt_ : sleeping_phys_;
    std::condition_variable & my_cv = is_smt ? cv_smt_ : cv_phys_;
    uint64_t seen = 0;
    while (true) {
        uint64_t cur = my_epoch.load(std::memory_order_acquire);
        if (cur == seen) {
            // Brief spin between consecutive matmuls inside an active token (~40 us), then park cleanly.
            for (int spin = 0; spin < 8192; ++spin) {
#if defined(__x86_64__) || defined(_M_X64)
                _mm_pause();
#endif
                cur = my_epoch.load(std::memory_order_acquire);
                if (cur != seen) break;
            }
            if (cur == seen) {
                std::unique_lock<std::mutex> lk(mu_);
                my_sleeping.fetch_add(1, std::memory_order_seq_cst);
                my_cv.wait(lk, [&] {
                    return my_epoch.load(std::memory_order_seq_cst) != seen ||
                           stop_.load(std::memory_order_relaxed);
                });
                my_sleeping.fetch_sub(1, std::memory_order_relaxed);
                cur = my_epoch.load(std::memory_order_acquire);
            }
        }
        if (stop_.load(std::memory_order_acquire)) return;
        seen = cur;
        (*current_fn_)(tid, run_threads_);
        active_.fetch_sub(1, std::memory_order_release);
    }
}

void WorkerPool::parallel_for(const std::function<void(int, int)> & fn, bool use_smt) {
    const bool wake_smt = use_smt && (n_smt_threads_ > n_phys_threads_);
    const int run_n = wake_smt ? n_smt_threads_ : n_phys_threads_;
    if (run_n <= 1) {
        fn(0, 1);
        return;
    }
    struct DrainGuard {
        WorkerPool & self;
        ~DrainGuard() {
            while (self.active_.load(std::memory_order_acquire) != 0) {
#if defined(__x86_64__) || defined(_M_X64)
                _mm_pause();
#endif
            }
            self.current_fn_ = nullptr;
        }
    };
    current_fn_ = &fn;
    run_threads_ = run_n;
    active_.store(run_n - 1, std::memory_order_relaxed);
    epoch_phys_.fetch_add(1, std::memory_order_seq_cst);
    if (wake_smt) {
        epoch_smt_.fetch_add(1, std::memory_order_seq_cst);
    }
    const bool need_phys_notify = sleeping_phys_.load(std::memory_order_seq_cst) > 0;
    const bool need_smt_notify = wake_smt && (sleeping_smt_.load(std::memory_order_seq_cst) > 0);
    if (need_phys_notify || need_smt_notify) {
        std::lock_guard<std::mutex> lk(mu_);
        if (need_phys_notify) cv_phys_.notify_all();
        if (need_smt_notify) cv_smt_.notify_all();
    }
    DrainGuard drain{*this};
    fn(0, run_n);
}

// ---------------------------------------------------------------- apply_basis_fast
BasisStatus apply_basis_fast(const FoldedBasis & spec, BasisDirection direction,
                             const float * input, size_t width, size_t rows,
                             float * output) noexcept {
    if (direction != BasisDirection::before_projection &&
        direction != BasisDirection::after_embedding_lookup) return BasisStatus::shape;
    const bool inverse = (direction == BasisDirection::after_embedding_lookup);
    const size_t block = spec.block;
    const bool permute = spec.head_width || spec.key_heads || spec.repeats;
    if (!input || !output || input == output || !width || width > basis_max_width || !rows ||
        !block || (block & (block - 1)) || width % block ||
        (spec.signs ? spec.sign_count != width : spec.sign_count != 0)) {
        return BasisStatus::shape;
    }
    if (permute && (inverse || !spec.head_width || !spec.key_heads || spec.repeats < 2 ||
                    width % spec.head_width || (width / spec.head_width) % spec.key_heads ||
                    width / spec.head_width / spec.key_heads != spec.repeats)) {
        return BasisStatus::shape;
    }
    // Nonfinite inputs are rejected fail-closed inside the fused load/butterfly loop below.

    const float inv_norm = 1.0f / std::sqrt(float(block));
    alignas(32) float stack_buf[1024];
    std::vector<float> heap_buf;
    float * buf = stack_buf;
    if (block > 1024) {
        try {
            heap_buf.resize(block);
        } catch (...) {
            return BasisStatus::shape;
        }
        buf = heap_buf.data();
    }

#if WAYRA_BONSAI_AVX2
    const __m256 v_abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 v_inf = _mm256_set1_ps(std::numeric_limits<float>::infinity());
    const __m256 v_sign1 = _mm256_setr_ps(0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f);
    const __m256 v_sign2 = _mm256_setr_ps(0.0f, 0.0f, -0.0f, -0.0f, 0.0f, 0.0f, -0.0f, -0.0f);
    const __m256 v_sign4 = _mm256_setr_ps(0.0f, 0.0f, 0.0f, 0.0f, -0.0f, -0.0f, -0.0f, -0.0f);
    const __m256 v_inv_norm = _mm256_set1_ps(inv_norm);
    const bool fast_avx_blk = (block >= 8 && (block % 8) == 0);
#endif

    for (size_t r = 0; r < rows; ++r) {
        const float * xrow = input + r * width;
        float * yrow = output + r * width;
        for (size_t b = 0; b < width; b += block) {
#if WAYRA_BONSAI_AVX2
            if (fast_avx_blk && !permute) {
                __m256 v_bad = _mm256_setzero_ps();
                // Fuse load + sign-multiply + in-register butterfly stages half = 1, 2, 4!
                for (size_t i = 0; i < block; i += 8) {
                    __m256 x = _mm256_loadu_ps(xrow + b + i);
                    v_bad = _mm256_or_ps(v_bad, _mm256_cmp_ps(_mm256_and_ps(x, v_abs_mask), v_inf, _CMP_NLT_UQ));
                    if (!inverse && spec.signs) {
                        const __m128i s8 = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(spec.signs + b + i));
                        x = _mm256_mul_ps(x, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(s8)));
                    }
                    // half = 1
                    x = _mm256_add_ps(_mm256_moveldup_ps(x), _mm256_xor_ps(_mm256_movehdup_ps(x), v_sign1));
                    // half = 2
                    x = _mm256_add_ps(_mm256_shuffle_ps(x, x, 0x44),
                                      _mm256_xor_ps(_mm256_shuffle_ps(x, x, 0xEE), v_sign2));
                    // half = 4
                    x = _mm256_add_ps(_mm256_permute2f128_ps(x, x, 0x00),
                                      _mm256_xor_ps(_mm256_permute2f128_ps(x, x, 0x11), v_sign4));
                    _mm256_storeu_ps(buf + i, x);
                }
                if (_mm256_movemask_ps(v_bad) != 0) return BasisStatus::nonfinite;
                for (size_t half = 8; half < block; half <<= 1) {
                    for (size_t tile = 0; tile < block; tile += (half << 1)) {
                        for (size_t i = 0; i < half; i += 8) {
                            const __m256 lo = _mm256_loadu_ps(buf + tile + i);
                            const __m256 hi = _mm256_loadu_ps(buf + tile + half + i);
                            _mm256_storeu_ps(buf + tile + i, _mm256_add_ps(lo, hi));
                            _mm256_storeu_ps(buf + tile + half + i, _mm256_sub_ps(lo, hi));
                        }
                    }
                }
                for (size_t i = 0; i < block; i += 8) {
                    __m256 v = _mm256_mul_ps(_mm256_loadu_ps(buf + i), v_inv_norm);
                    if (inverse && spec.signs) {
                        const __m128i s8 = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(spec.signs + b + i));
                        v = _mm256_mul_ps(v, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(s8)));
                    }
                    v_bad = _mm256_or_ps(v_bad, _mm256_cmp_ps(_mm256_and_ps(v, v_abs_mask), v_inf, _CMP_NLT_UQ));
                    _mm256_storeu_ps(yrow + b + i, v);
                }
                if (_mm256_movemask_ps(v_bad) != 0) return BasisStatus::nonfinite;
                continue;
            }
#endif
            for (size_t i = 0; i < block; ++i) {
                const size_t idx = b + i;
                size_t src = idx;
                if (permute) {
                    const size_t gh = idx / spec.head_width;
                    const size_t rep = gh % spec.repeats;
                    const size_t key = gh / spec.repeats;
                    src = (rep * spec.key_heads + key) * spec.head_width + (idx % spec.head_width);
                }
                float v = xrow[src];
                if (!std::isfinite(v)) return BasisStatus::nonfinite;
                if (!inverse && spec.signs) v *= float(spec.signs[idx]);
                buf[i] = v;
            }
#if WAYRA_BONSAI_AVX2
            if (fast_avx_blk) {
                for (size_t i = 0; i < block; i += 8) {
                    __m256 x = _mm256_loadu_ps(buf + i);
                    x = _mm256_add_ps(_mm256_moveldup_ps(x), _mm256_xor_ps(_mm256_movehdup_ps(x), v_sign1));
                    x = _mm256_add_ps(_mm256_shuffle_ps(x, x, 0x44),
                                      _mm256_xor_ps(_mm256_shuffle_ps(x, x, 0xEE), v_sign2));
                    x = _mm256_add_ps(_mm256_permute2f128_ps(x, x, 0x00),
                                      _mm256_xor_ps(_mm256_permute2f128_ps(x, x, 0x11), v_sign4));
                    _mm256_storeu_ps(buf + i, x);
                }
                for (size_t half = 8; half < block; half <<= 1) {
                    for (size_t tile = 0; tile < block; tile += (half << 1)) {
                        for (size_t i = 0; i < half; i += 8) {
                            const __m256 lo = _mm256_loadu_ps(buf + tile + i);
                            const __m256 hi = _mm256_loadu_ps(buf + tile + half + i);
                            _mm256_storeu_ps(buf + tile + i, _mm256_add_ps(lo, hi));
                            _mm256_storeu_ps(buf + tile + half + i, _mm256_sub_ps(lo, hi));
                        }
                    }
                }
                __m256 v_bad = _mm256_setzero_ps();
                for (size_t i = 0; i < block; i += 8) {
                    __m256 v = _mm256_mul_ps(_mm256_loadu_ps(buf + i), v_inv_norm);
                    if (inverse && spec.signs) {
                        const __m128i s8 = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(spec.signs + b + i));
                        v = _mm256_mul_ps(v, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(s8)));
                    }
                    v_bad = _mm256_or_ps(v_bad, _mm256_cmp_ps(_mm256_and_ps(v, v_abs_mask), v_inf, _CMP_NLT_UQ));
                    _mm256_storeu_ps(yrow + b + i, v);
                }
                if (_mm256_movemask_ps(v_bad) != 0) return BasisStatus::nonfinite;
                continue;
            }
#endif
            // Scalar fallback for non-AVX2 or block < 8
            for (size_t half = 1; half < block; half <<= 1) {
                for (size_t tile = 0; tile < block; tile += (half << 1)) {
                    for (size_t i = 0; i < half; ++i) {
                        const float lo = buf[tile + i];
                        const float hi = buf[tile + half + i];
                        buf[tile + i] = lo + hi;
                        buf[tile + half + i] = lo - hi;
                    }
                }
            }
            for (size_t i = 0; i < block; ++i) {
                float val = buf[i] * inv_norm;
                if (inverse && spec.signs) val *= float(spec.signs[b + i]);
                if (!std::isfinite(val)) return BasisStatus::nonfinite;
                yrow[b + i] = val;
            }
        }
    }
    return BasisStatus::ok;
}

// ---------------------------------------------------------------- project_ptq1_parallel
PtqStatus project_ptq1_parallel(WorkerPool & pool,
                                const uint8_t * weights, size_t weight_bytes,
                                size_t out_rows, size_t cols,
                                const float * activations, size_t nt,
                                float * output) noexcept {
    if (!weights || !activations || !output || !out_rows || !nt || nt > ptq_tile ||
        !cols || cols % ptq_weights) return PtqStatus::shape;
    const size_t n_blocks = cols / ptq_weights;
    size_t row_bytes = 0, req_bytes = 0;
    if (!safe_mul(n_blocks, ptq_bytes, row_bytes) ||
        !safe_mul(out_rows, row_bytes, req_bytes) ||
        req_bytes != weight_bytes) return PtqStatus::extent;
    for (size_t i = 0; i < nt * cols; ++i) {
        if (!std::isfinite(activations[i])) return PtqStatus::nonfinite;
    }
    switch (nt) {
        case 1: return dispatch_ptq1<1>(pool, weights, row_bytes, n_blocks, out_rows, cols, activations, output);
        case 2: return dispatch_ptq1<2>(pool, weights, row_bytes, n_blocks, out_rows, cols, activations, output);
        case 3: return dispatch_ptq1<3>(pool, weights, row_bytes, n_blocks, out_rows, cols, activations, output);
        case 4: return dispatch_ptq1<4>(pool, weights, row_bytes, n_blocks, out_rows, cols, activations, output);
        case 5: return dispatch_ptq1<5>(pool, weights, row_bytes, n_blocks, out_rows, cols, activations, output);
        case 6: return dispatch_ptq1<6>(pool, weights, row_bytes, n_blocks, out_rows, cols, activations, output);
        case 7: return dispatch_ptq1<7>(pool, weights, row_bytes, n_blocks, out_rows, cols, activations, output);
        case 8: return dispatch_ptq1<8>(pool, weights, row_bytes, n_blocks, out_rows, cols, activations, output);
        default: return PtqStatus::shape;
    }
}

// ---------------------------------------------------------------- project_ptq1_multi_parallel
PtqStatus project_ptq1_multi_parallel(WorkerPool & pool,
                                      const PtqProjTarget * targets, size_t n_targets,
                                      size_t cols, const float * activations, size_t nt) noexcept {
    if (!targets || !n_targets || n_targets > 4 || !activations || !nt || nt > ptq_tile ||
        !cols || cols % ptq_weights) return PtqStatus::shape;
    const size_t n_blocks = cols / ptq_weights;
    size_t row_bytes = 0;
    if (!safe_mul(n_blocks, ptq_bytes, row_bytes)) return PtqStatus::extent;
    for (size_t k = 0; k < n_targets; ++k) {
        const auto & t = targets[k];
        if (!t.weights || !t.output || !t.out_rows) return PtqStatus::shape;
        size_t req_bytes = 0;
        if (!safe_mul(t.out_rows, row_bytes, req_bytes) || req_bytes != t.weight_bytes) {
            return PtqStatus::extent;
        }
    }
    for (size_t i = 0; i < nt * cols; ++i) {
        if (!std::isfinite(activations[i])) return PtqStatus::nonfinite;
    }
    switch (nt) {
        case 1: return dispatch_ptq1_multi<1>(pool, targets, n_targets, row_bytes, n_blocks, cols, activations);
        case 2: return dispatch_ptq1_multi<2>(pool, targets, n_targets, row_bytes, n_blocks, cols, activations);
        case 3: return dispatch_ptq1_multi<3>(pool, targets, n_targets, row_bytes, n_blocks, cols, activations);
        case 4: return dispatch_ptq1_multi<4>(pool, targets, n_targets, row_bytes, n_blocks, cols, activations);
        case 5: return dispatch_ptq1_multi<5>(pool, targets, n_targets, row_bytes, n_blocks, cols, activations);
        case 6: return dispatch_ptq1_multi<6>(pool, targets, n_targets, row_bytes, n_blocks, cols, activations);
        case 7: return dispatch_ptq1_multi<7>(pool, targets, n_targets, row_bytes, n_blocks, cols, activations);
        case 8: return dispatch_ptq1_multi<8>(pool, targets, n_targets, row_bytes, n_blocks, cols, activations);
        default: return PtqStatus::shape;
    }
}

// ---------------------------------------------------------------- project_ptq1_swiglu_parallel
PtqStatus project_ptq1_swiglu_parallel(WorkerPool & pool,
                                       const uint8_t * w_gate, size_t gate_bytes,
                                       const uint8_t * w_up, size_t up_bytes,
                                       size_t out_rows, size_t cols,
                                       const float * activations, size_t nt,
                                       float * output) noexcept {
    if (!w_gate || !w_up || !activations || !output || !out_rows || !nt || nt > ptq_tile ||
        !cols || cols % ptq_weights) return PtqStatus::shape;
    const size_t n_blocks = cols / ptq_weights;
    size_t row_bytes = 0, req_bytes = 0;
    if (!safe_mul(n_blocks, ptq_bytes, row_bytes) ||
        !safe_mul(out_rows, row_bytes, req_bytes) ||
        req_bytes != gate_bytes || req_bytes != up_bytes) return PtqStatus::extent;
    for (size_t i = 0; i < nt * cols; ++i) {
        if (!std::isfinite(activations[i])) return PtqStatus::nonfinite;
    }
    switch (nt) {
        case 1: return dispatch_ptq1_swiglu<1>(pool, w_gate, w_up, row_bytes, n_blocks, out_rows, cols, activations, output);
        case 2: return dispatch_ptq1_swiglu<2>(pool, w_gate, w_up, row_bytes, n_blocks, out_rows, cols, activations, output);
        case 3: return dispatch_ptq1_swiglu<3>(pool, w_gate, w_up, row_bytes, n_blocks, out_rows, cols, activations, output);
        case 4: return dispatch_ptq1_swiglu<4>(pool, w_gate, w_up, row_bytes, n_blocks, out_rows, cols, activations, output);
        case 5: return dispatch_ptq1_swiglu<5>(pool, w_gate, w_up, row_bytes, n_blocks, out_rows, cols, activations, output);
        case 6: return dispatch_ptq1_swiglu<6>(pool, w_gate, w_up, row_bytes, n_blocks, out_rows, cols, activations, output);
        case 7: return dispatch_ptq1_swiglu<7>(pool, w_gate, w_up, row_bytes, n_blocks, out_rows, cols, activations, output);
        case 8: return dispatch_ptq1_swiglu<8>(pool, w_gate, w_up, row_bytes, n_blocks, out_rows, cols, activations, output);
        default: return PtqStatus::shape;
    }
}

// ---------------------------------------------------------------- project_f32_parallel
PtqStatus project_f32_parallel(WorkerPool & pool,
                               const float * weights, size_t out_rows, size_t cols,
                               const float * activations, size_t nt,
                               float * output) noexcept {
    if (!weights || !activations || !output || !out_rows || !cols || !nt || nt > ptq_tile) {
        return PtqStatus::shape;
    }
    auto run_range = [&](size_t r0, size_t r1) -> bool {
        for (size_t r = r0; r < r1; ++r) {
            const float * wr = weights + r * cols;
            for (size_t t = 0; t < nt; ++t) {
                const float * xt = activations + t * cols;
#if WAYRA_BONSAI_AVX2
                __m256 v0 = _mm256_setzero_ps(), v1 = _mm256_setzero_ps();
                __m256 v2 = _mm256_setzero_ps(), v3 = _mm256_setzero_ps();
                size_t c = 0;
                for (; c + 32 <= cols; c += 32) {
                    v0 = _mm256_fmadd_ps(_mm256_loadu_ps(wr + c +  0), _mm256_loadu_ps(xt + c +  0), v0);
                    v1 = _mm256_fmadd_ps(_mm256_loadu_ps(wr + c +  8), _mm256_loadu_ps(xt + c +  8), v1);
                    v2 = _mm256_fmadd_ps(_mm256_loadu_ps(wr + c + 16), _mm256_loadu_ps(xt + c + 16), v2);
                    v3 = _mm256_fmadd_ps(_mm256_loadu_ps(wr + c + 24), _mm256_loadu_ps(xt + c + 24), v3);
                }
                __m256 v = _mm256_add_ps(_mm256_add_ps(v0, v1), _mm256_add_ps(v2, v3));
                for (; c + 8 <= cols; c += 8) {
                    v = _mm256_fmadd_ps(_mm256_loadu_ps(wr + c), _mm256_loadu_ps(xt + c), v);
                }
                double acc = double(hsum256(v));
                for (; c < cols; ++c) acc += double(wr[c]) * double(xt[c]);
#else
                double acc = 0.0;
                for (size_t c = 0; c < cols; ++c) acc += double(wr[c]) * double(xt[c]);
#endif
                if (!std::isfinite(acc) || std::abs(acc) > std::numeric_limits<float>::max()) {
                    return false;
                }
                output[t * out_rows + r] = static_cast<float>(acc);
            }
        }
        return true;
    };
    // Parallelize across worker pool for >= 64K MACs (covers 48x5120 ssm_alpha/beta = 245K MACs!).
    if (out_rows * nt * cols <= 65536) {
        return run_range(0, out_rows) ? PtqStatus::ok : PtqStatus::nonfinite;
    }
    std::atomic<bool> failed{false};
    pool.parallel_for([&](int tid, int nth) {
        const size_t r0 = (out_rows * size_t(tid)) / size_t(nth);
        const size_t r1 = (out_rows * size_t(tid + 1)) / size_t(nth);
        if (!run_range(r0, r1)) failed.store(true, std::memory_order_relaxed);
    });
    return failed.load(std::memory_order_relaxed) ? PtqStatus::nonfinite : PtqStatus::ok;
}

// ---------------------------------------------------------------- embed_ptq1_lookup
PtqStatus embed_ptq1_lookup(const uint8_t * embd_weights, size_t embd_bytes,
                            size_t vocab_size, size_t d,
                            const FoldedBasis & inv_basis,
                            const int32_t * token_ids, size_t nt,
                            float * output) noexcept {
    if (!embd_weights || !token_ids || !output || !vocab_size || !d || d % ptq_weights || !nt) {
        return PtqStatus::shape;
    }
    const size_t n_blocks = d / ptq_weights;
    size_t row_bytes = 0, req_bytes = 0;
    if (!safe_mul(n_blocks, ptq_bytes, row_bytes) ||
        !safe_mul(vocab_size, row_bytes, req_bytes) ||
        req_bytes != embd_bytes) return PtqStatus::extent;

    std::vector<float> raw_rows;
    try {
        raw_rows.resize(nt * d);
    } catch (...) {
        return PtqStatus::extent;
    }
    for (size_t t = 0; t < nt; ++t) {
        const int32_t tid = token_ids[t];
        if (tid < 0 || size_t(tid) >= vocab_size) return PtqStatus::shape;
        const uint8_t * row_w = embd_weights + size_t(tid) * row_bytes;
        float * dst = raw_rows.data() + t * d;
        for (size_t b = 0; b < n_blocks; ++b) {
            const uint8_t * w = row_w + b * ptq_bytes;
            float scale = 0.0f;
            if (!decode_fp16_scale(w, scale)) return PtqStatus::nonfinite;
            float * bd = dst + b * ptq_weights;
            // Stage 1: 16 lanes x 5 depths (0..79)
            for (size_t dep = 0; dep < 5; ++dep) {
                for (size_t lane = 0; lane < 16; ++lane) {
                    bd[dep * 16 + lane] = float(kTrits[w[lane]][dep]) * scale;
                }
            }
            // Stage 2: 8 lanes x 5 depths (80..119)
            for (size_t dep = 0; dep < 5; ++dep) {
                for (size_t lane = 0; lane < 8; ++lane) {
                    bd[80 + dep * 8 + lane] = float(kTrits[w[16 + lane]][dep]) * scale;
                }
            }
            // Stage 3: 2 lanes x 4 depths (120..127)
            for (size_t dep = 0; dep < 4; ++dep) {
                for (size_t lane = 0; lane < 2; ++lane) {
                    bd[120 + dep * 2 + lane] = float(kTrits[w[24 + lane]][dep]) * scale;
                }
            }
        }
    }
    const auto brc = apply_basis_fast(inv_basis, BasisDirection::after_embedding_lookup,
                                      raw_rows.data(), d, nt, output);
    if (brc == BasisStatus::ok) return PtqStatus::ok;
    return brc == BasisStatus::nonfinite ? PtqStatus::nonfinite : PtqStatus::shape;
}

// ---------------------------------------------------------------- rms_norm_fast
PtqStatus rms_norm_fast(const float * x, size_t width, size_t nt,
                        const float * weights, float eps, float * out) noexcept {
    if (!x || !weights || !out || !width || !nt || !std::isfinite(eps) || eps <= 0.0f) {
        return PtqStatus::shape;
    }
    for (size_t t = 0; t < nt; ++t) {
        const float * xt = x + t * width;
        float * yt = out + t * width;
        double ss = 0.0;
#if WAYRA_BONSAI_AVX2
        __m256 v0 = _mm256_setzero_ps(), v1 = _mm256_setzero_ps();
        size_t i = 0;
        for (; i + 16 <= width; i += 16) {
            const __m256 x0 = _mm256_loadu_ps(xt + i + 0);
            const __m256 x1 = _mm256_loadu_ps(xt + i + 8);
            v0 = _mm256_fmadd_ps(x0, x0, v0);
            v1 = _mm256_fmadd_ps(x1, x1, v1);
        }
        ss = double(hsum256(_mm256_add_ps(v0, v1)));
        for (; i < width; ++i) ss += double(xt[i]) * double(xt[i]);
        if (!std::isfinite(ss)) return PtqStatus::nonfinite;
        const float inv_f = static_cast<float>(1.0 / std::sqrt(ss / double(width) + double(eps)));
        const __m256 vinv = _mm256_set1_ps(inv_f);
        const __m256 v_abs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
        const __m256 v_inf = _mm256_set1_ps(std::numeric_limits<float>::infinity());
        __m256 v_bad = _mm256_setzero_ps();
        i = 0;
        for (; i + 8 <= width; i += 8) {
            const __m256 r = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xt + i), vinv), _mm256_loadu_ps(weights + i));
            v_bad = _mm256_or_ps(v_bad, _mm256_cmp_ps(_mm256_and_ps(r, v_abs), v_inf, _CMP_NLT_UQ));
            _mm256_storeu_ps(yt + i, r);
        }
        if (_mm256_movemask_ps(v_bad) != 0) return PtqStatus::nonfinite;
        for (; i < width; ++i) {
            const double r = double(xt[i]) * double(inv_f) * double(weights[i]);
            if (!std::isfinite(r) || std::abs(r) > std::numeric_limits<float>::max()) return PtqStatus::nonfinite;
            yt[i] = static_cast<float>(r);
        }
#else
        for (size_t i = 0; i < width; ++i) {
            const double v = xt[i];
            ss += v * v;
        }
        if (!std::isfinite(ss)) return PtqStatus::nonfinite;
        const double inv = 1.0 / std::sqrt(ss / double(width) + double(eps));
        for (size_t i = 0; i < width; ++i) {
            const double r = double(xt[i]) * inv * double(weights[i]);
            if (!std::isfinite(r) || std::abs(r) > std::numeric_limits<float>::max()) {
                return PtqStatus::nonfinite;
            }
            yt[i] = static_cast<float>(r);
        }
#endif
    }
    return PtqStatus::ok;
}

// ---------------------------------------------------------------- Q4_0 x Q8_0 AVX2 kernels (CPU MTP block 64)
namespace {

inline bool decode_fp16_le(const uint8_t * p, float & out) noexcept {
    const uint16_t bits = static_cast<uint16_t>(p[0]) | static_cast<uint16_t>(uint16_t(p[1]) << 8);
    if ((bits & 0x7c00u) == 0x7c00u) return false;
#if WAYRA_BONSAI_AVX2
    out = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits)));
#else
    const unsigned exp = (bits >> 10) & 31u;
    const unsigned frac = bits & 1023u;
    const float val = exp ? std::ldexp(float(1024u + frac), int(exp) - 25)
                          : std::ldexp(float(frac), -24);
    out = (bits & 0x8000u) ? -val : val;
#endif
    return true;
}

#if WAYRA_BONSAI_AVX2
struct alignas(32) Q8Block32 {
    int8_t q[32];
    float scale;
    float bias8; // 8.0f * sum(q[0..31]) * scale (for unsigned nibble u = q4 + 8 -> sum((u-8)*q) = sum(u*q) - 8*sum(q))
};

void quantize_activations_q8_32(const float * activations, size_t nt, size_t cols,
                                size_t n_blocks, Q8Block32 * out) noexcept {
    const __m256 v_abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 v_min_q = _mm256_set1_ps(-127.0f);
    const __m256 v_max_q = _mm256_set1_ps(127.0f);
    const __m256i onesu8 = _mm256_set1_epi8(1);
    const __m256i ones16 = _mm256_set1_epi16(1);
    for (size_t b = 0; b < n_blocks; ++b) {
        const size_t col0 = b * q4_0_weights;
        for (size_t t = 0; t < nt; ++t) {
            const float * x = activations + t * cols + col0;
            Q8Block32 & dst = out[b * nt + t];
            __m256 vmax = _mm256_max_ps(
                _mm256_max_ps(_mm256_and_ps(_mm256_loadu_ps(x +  0), v_abs_mask),
                              _mm256_and_ps(_mm256_loadu_ps(x +  8), v_abs_mask)),
                _mm256_max_ps(_mm256_and_ps(_mm256_loadu_ps(x + 16), v_abs_mask),
                              _mm256_and_ps(_mm256_loadu_ps(x + 24), v_abs_mask)));
            __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
            m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
            m128 = _mm_max_ss(m128, _mm_movehdup_ps(m128));
            const float amax = _mm_cvtss_f32(m128);
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            if (!(amax > 0.0f) || !std::isfinite(inv)) {
                dst.scale = 0.0f;
                dst.bias8 = 0.0f;
                std::memset(dst.q, 0, sizeof(dst.q));
                continue;
            }
            dst.scale = amax * (1.0f / 127.0f);
            const __m256 vinv = _mm256_set1_ps(inv);
            __m256i q0 = _mm256_cvtps_epi32(_mm256_min_ps(v_max_q, _mm256_max_ps(v_min_q, _mm256_mul_ps(_mm256_loadu_ps(x +  0), vinv))));
            __m256i q1 = _mm256_cvtps_epi32(_mm256_min_ps(v_max_q, _mm256_max_ps(v_min_q, _mm256_mul_ps(_mm256_loadu_ps(x +  8), vinv))));
            __m256i q2 = _mm256_cvtps_epi32(_mm256_min_ps(v_max_q, _mm256_max_ps(v_min_q, _mm256_mul_ps(_mm256_loadu_ps(x + 16), vinv))));
            __m256i q3 = _mm256_cvtps_epi32(_mm256_min_ps(v_max_q, _mm256_max_ps(v_min_q, _mm256_mul_ps(_mm256_loadu_ps(x + 24), vinv))));
            __m128i p0 = _mm_packs_epi32(_mm256_castsi256_si128(q0), _mm256_extracti128_si256(q0, 1));
            __m128i p1 = _mm_packs_epi32(_mm256_castsi256_si128(q1), _mm256_extracti128_si256(q1, 1));
            __m128i p2 = _mm_packs_epi32(_mm256_castsi256_si128(q2), _mm256_extracti128_si256(q2, 1));
            __m128i p3 = _mm_packs_epi32(_mm256_castsi256_si128(q3), _mm256_extracti128_si256(q3, 1));
            __m256i qv = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_packs_epi16(p0, p1)),
                                                 _mm_packs_epi16(p2, p3), 1);
            _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q), qv);
            const __m256i s32 = _mm256_madd_epi16(_mm256_maddubs_epi16(onesu8, qv), ones16);
            dst.bias8 = 8.0f * hsum256(_mm256_cvtepi32_ps(s32)) * dst.scale;
        }
    }
}

// Fast 1-row 2-block unrolled Q4_0 x Q8_0 GEMV (NT=1):
// Reads 36 contiguous bytes per iteration (~28 GB/s DDR4 bound on Zen 2).
inline bool q4_0_dot_1row_2blk_nt1(const uint8_t * row_w, size_t n_blocks,
                                   const Q8Block32 * q8, float & out) noexcept {
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    const __m256i ones16  = _mm256_set1_epi16(1);
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    float b0 = 0.0f, b1 = 0.0f;
    uint32_t bad_scales = 0;

    size_t b = 0;
    for (; b + 1 < n_blocks; b += 2) {
        const uint8_t * w0 = row_w + b * q4_0_bytes;
        const uint8_t * w1 = row_w + (b + 1) * q4_0_bytes;
        const uint16_t h0 = static_cast<uint16_t>(w0[0]) | static_cast<uint16_t>(uint16_t(w0[1]) << 8);
        const uint16_t h1 = static_cast<uint16_t>(w1[0]) | static_cast<uint16_t>(uint16_t(w1[1]) << 8);
        bad_scales |= static_cast<uint32_t>((h0 & 0x7c00u) == 0x7c00u) |
                      static_cast<uint32_t>((h1 & 0x7c00u) == 0x7c00u);

        const __m128 d_raw = _mm_cvtph_ps(_mm_setr_epi16(h0, h1, 0, 0, 0, 0, 0, 0));
        const __m128 dv = _mm_mul_ps(d_raw, _mm_setr_ps(q8[b].scale, q8[b + 1].scale, 0.0f, 0.0f));
        b0 += _mm_cvtss_f32(d_raw) * q8[b].bias8;
        b1 += _mm_cvtss_f32(_mm_shuffle_ps(d_raw, d_raw, 1)) * q8[b + 1].bias8;

        const __m128i qs0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(w0 + 2));
        const __m128i qs1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(w1 + 2));
        const __m256i u0 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(qs0, mask_lo)),
                                                   _mm_and_si128(_mm_srli_epi16(qs0, 4), mask_lo), 1);
        const __m256i u1 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(qs1, mask_lo)),
                                                   _mm_and_si128(_mm_srli_epi16(qs1, 4), mask_lo), 1);
        const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(u0, _mm256_load_si256(reinterpret_cast<const __m256i *>(q8[b].q))), ones16);
        const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(u1, _mm256_load_si256(reinterpret_cast<const __m256i *>(q8[b + 1].q))), ones16);
        a0 = _mm256_fmadd_ps(_mm256_set1_ps(_mm_cvtss_f32(dv)), _mm256_cvtepi32_ps(p0), a0);
        a1 = _mm256_fmadd_ps(_mm256_set1_ps(_mm_cvtss_f32(_mm_shuffle_ps(dv, dv, 1))), _mm256_cvtepi32_ps(p1), a1);
    }
    if (bad_scales != 0) return false;
    for (; b < n_blocks; ++b) {
        const uint8_t * w = row_w + b * q4_0_bytes;
        float d = 0.0f;
        if (!decode_fp16_le(w, d)) return false;
        b0 += d * q8[b].bias8;
        const __m128i qs = _mm_loadu_si128(reinterpret_cast<const __m128i *>(w + 2));
        const __m256i u = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(qs, mask_lo)),
                                                  _mm_and_si128(_mm_srli_epi16(qs, 4), mask_lo), 1);
        const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(u, _mm256_load_si256(reinterpret_cast<const __m256i *>(q8[b].q))), ones16);
        a0 = _mm256_fmadd_ps(_mm256_set1_ps(d * q8[b].scale), _mm256_cvtepi32_ps(p), a0);
    }
    const float y = hsum256(_mm256_add_ps(a0, a1)) - (b0 + b1);
    if (!std::isfinite(y)) return false;
    out = y;
    return true;
}
#endif

template <int NT>
bool q4_0_row_dot(const uint8_t * row_w, size_t n_blocks, size_t cols,
                  const float * x, const void * q8_ptr, float * out_nt) noexcept {
#if WAYRA_BONSAI_AVX2
    (void)cols;
    (void)x;
    const auto * q8 = static_cast<const Q8Block32 *>(q8_ptr);
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    const __m256i ones16  = _mm256_set1_epi16(1);
    alignas(32) float acc[NT][8]{};
    float bias[NT]{};

    for (size_t b = 0; b < n_blocks; ++b) {
        const uint8_t * w = row_w + b * q4_0_bytes;
        float d = 0.0f;
        if (!decode_fp16_le(w, d)) return false;
        if (d == 0.0f) continue;
        const __m128i qs = _mm_loadu_si128(reinterpret_cast<const __m128i *>(w + 2));
        const __m256i u = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(qs, mask_lo)),
                                                  _mm_and_si128(_mm_srli_epi16(qs, 4), mask_lo), 1);
        const Q8Block32 * qb = q8 + b * NT;
        for (int t = 0; t < NT; ++t) {
            bias[t] += d * qb[t].bias8;
            const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(u, _mm256_load_si256(reinterpret_cast<const __m256i *>(qb[t].q))), ones16);
            _mm256_store_ps(acc[t], _mm256_fmadd_ps(_mm256_set1_ps(d * qb[t].scale), _mm256_cvtepi32_ps(p), _mm256_load_ps(acc[t])));
        }
    }
    for (int t = 0; t < NT; ++t) {
        const float y = hsum256(_mm256_load_ps(acc[t])) - bias[t];
        if (!std::isfinite(y)) return false;
        out_nt[t] = y;
    }
    return true;
#else
    (void)q8_ptr;
    double acc[NT]{};
    for (size_t b = 0; b < n_blocks; ++b) {
        const uint8_t * w = row_w + b * q4_0_bytes;
        float d = 0.0f;
        if (!decode_fp16_le(w, d)) return false;
        if (d == 0.0f) continue;
        const float * xb = x + b * q4_0_weights;
        double sums[NT]{};
        for (size_t j = 0; j < 16; ++j) {
            const int v0 = int(w[2 + j] & 0x0Fu) - 8;
            const int v1 = int(w[2 + j] >> 4) - 8;
            for (int t = 0; t < NT; ++t) {
                sums[t] += double(v0) * double(xb[size_t(t) * cols + j]) +
                           double(v1) * double(xb[size_t(t) * cols + j + 16]);
            }
        }
        for (int t = 0; t < NT; ++t) acc[t] += double(d) * sums[t];
    }
    for (int t = 0; t < NT; ++t) {
        if (!std::isfinite(acc[t]) || std::abs(acc[t]) > std::numeric_limits<float>::max()) return false;
        out_nt[t] = static_cast<float>(acc[t]);
    }
    return true;
#endif
}

template <int NT>
PtqStatus dispatch_q4_0_multi(WorkerPool & pool, const PtqProjTarget * targets, size_t n_targets,
                              size_t row_bytes, size_t n_blocks, size_t cols,
                              const float * activations) noexcept {
    const void * q8_ptr = nullptr;
#if WAYRA_BONSAI_AVX2
    thread_local std::vector<Q8Block32> q8_buf;
    const size_t need = n_blocks * NT;
    if (q8_buf.size() < need) {
        try {
            q8_buf.resize(need);
        } catch (...) {
            return PtqStatus::extent;
        }
    }
    quantize_activations_q8_32(activations, NT, cols, n_blocks, q8_buf.data());
    q8_ptr = q8_buf.data();
#endif
    std::atomic<bool> failed{false};
    std::array<std::atomic<size_t>, 4> cursors{};
    constexpr size_t kRowTile = 128;
    pool.parallel_for([&](int /*tid*/, int /*nth*/) {
        for (size_t k = 0; k < n_targets; ++k) {
            if (failed.load(std::memory_order_relaxed)) return;
            const auto & tgt = targets[k];
            const size_t out_rows = tgt.out_rows;
            while (true) {
                if (failed.load(std::memory_order_relaxed)) return;
                const size_t r0 = cursors[k].fetch_add(kRowTile, std::memory_order_relaxed);
                if (r0 >= out_rows) break;
                const size_t r1 = std::min(r0 + kRowTile, out_rows);
#if WAYRA_BONSAI_AVX2
                if constexpr (NT == 1) {
                    const auto * q8 = static_cast<const Q8Block32 *>(q8_ptr);
                    for (size_t r = r0; r < r1; ++r) {
                        float y = 0.0f;
                        if (!q4_0_dot_1row_2blk_nt1(tgt.weights + r * row_bytes, n_blocks, q8, y)) {
                            failed.store(true, std::memory_order_relaxed);
                            return;
                        }
                        tgt.output[r] = y;
                    }
                    continue;
                }
#endif
                float row_out[NT];
                for (size_t r = r0; r < r1; ++r) {
                    if (!q4_0_row_dot<NT>(tgt.weights + r * row_bytes, n_blocks, cols, activations, q8_ptr, row_out)) {
                        failed.store(true, std::memory_order_relaxed);
                        return;
                    }
                    for (int t = 0; t < NT; ++t) tgt.output[size_t(t) * out_rows + r] = row_out[t];
                }
            }
        }
    });
    return failed.load(std::memory_order_relaxed) ? PtqStatus::nonfinite : PtqStatus::ok;
}

template <int NT>
PtqStatus dispatch_q4_0_swiglu(WorkerPool & pool,
                               const uint8_t * w_gate, const uint8_t * w_up,
                               size_t row_bytes, size_t n_blocks, size_t out_rows, size_t cols,
                               const float * activations, float * output) noexcept {
    const void * q8_ptr = nullptr;
#if WAYRA_BONSAI_AVX2
    thread_local std::vector<Q8Block32> q8_buf;
    const size_t need = n_blocks * NT;
    if (q8_buf.size() < need) {
        try {
            q8_buf.resize(need);
        } catch (...) {
            return PtqStatus::extent;
        }
    }
    quantize_activations_q8_32(activations, NT, cols, n_blocks, q8_buf.data());
    q8_ptr = q8_buf.data();
#endif
    std::atomic<bool> failed{false};
    std::atomic<size_t> cursor{0};
    constexpr size_t kSwigluTile = 256;
    pool.parallel_for([&](int /*tid*/, int /*nth*/) {
        float gate_local[kSwigluTile * NT];
        while (true) {
            if (failed.load(std::memory_order_relaxed)) return;
            const size_t r0 = cursor.fetch_add(kSwigluTile, std::memory_order_relaxed);
            if (r0 >= out_rows) break;
            const size_t r1 = std::min(r0 + kSwigluTile, out_rows);
            const size_t n_local = r1 - r0;
#if WAYRA_BONSAI_AVX2
            if constexpr (NT == 1) {
                const auto * q8 = static_cast<const Q8Block32 *>(q8_ptr);
                for (size_t rg = r0; rg < r1; ++rg) {
                    float g = 0.0f;
                    if (!q4_0_dot_1row_2blk_nt1(w_gate + rg * row_bytes, n_blocks, q8, g)) {
                        failed.store(true, std::memory_order_relaxed);
                        return;
                    }
                    gate_local[rg - r0] = g;
                }
                for (size_t r = r0; r < r1; ++r) {
                    float u = 0.0f;
                    if (!q4_0_dot_1row_2blk_nt1(w_up + r * row_bytes, n_blocks, q8, u)) {
                        failed.store(true, std::memory_order_relaxed);
                        return;
                    }
                    const float v = silu_mul(gate_local[r - r0], u);
                    if (!std::isfinite(v)) {
                        failed.store(true, std::memory_order_relaxed);
                        return;
                    }
                    output[r] = v;
                }
                continue;
            }
#endif
            float g_out[NT], u_out[NT];
            for (size_t rg = r0; rg < r1; ++rg) {
                if (!q4_0_row_dot<NT>(w_gate + rg * row_bytes, n_blocks, cols, activations, q8_ptr, g_out)) {
                    failed.store(true, std::memory_order_relaxed);
                    return;
                }
                for (int t = 0; t < NT; ++t) gate_local[size_t(t) * n_local + (rg - r0)] = g_out[t];
            }
            for (size_t r = r0; r < r1; ++r) {
                if (!q4_0_row_dot<NT>(w_up + r * row_bytes, n_blocks, cols, activations, q8_ptr, u_out)) {
                    failed.store(true, std::memory_order_relaxed);
                    return;
                }
                for (int t = 0; t < NT; ++t) {
                    const float v = silu_mul(gate_local[size_t(t) * n_local + (r - r0)], u_out[t]);
                    if (!std::isfinite(v)) {
                        failed.store(true, std::memory_order_relaxed);
                        return;
                    }
                    output[size_t(t) * out_rows + r] = v;
                }
            }
        }
    });
    return failed.load(std::memory_order_relaxed) ? PtqStatus::nonfinite : PtqStatus::ok;
}

} // namespace

PtqStatus project_q4_0_multi_parallel(WorkerPool & pool,
                                      const PtqProjTarget * targets, size_t n_targets,
                                      size_t cols, const float * activations, size_t nt) noexcept {
    if (!targets || !n_targets || n_targets > 4 || !activations || !nt || nt > ptq_tile ||
        !cols || cols % q4_0_weights) return PtqStatus::shape;
    const size_t n_blocks = cols / q4_0_weights;
    size_t row_bytes = 0;
    if (!safe_mul(n_blocks, q4_0_bytes, row_bytes)) return PtqStatus::extent;
    for (size_t k = 0; k < n_targets; ++k) {
        const auto & t = targets[k];
        if (!t.weights || !t.output || !t.out_rows) return PtqStatus::shape;
        size_t req_bytes = 0;
        if (!safe_mul(t.out_rows, row_bytes, req_bytes) || req_bytes != t.weight_bytes) {
            return PtqStatus::extent;
        }
    }
    for (size_t i = 0; i < nt * cols; ++i) {
        if (!std::isfinite(activations[i])) return PtqStatus::nonfinite;
    }
    switch (nt) {
        case 1: return dispatch_q4_0_multi<1>(pool, targets, n_targets, row_bytes, n_blocks, cols, activations);
        case 2: return dispatch_q4_0_multi<2>(pool, targets, n_targets, row_bytes, n_blocks, cols, activations);
        case 3: return dispatch_q4_0_multi<3>(pool, targets, n_targets, row_bytes, n_blocks, cols, activations);
        case 4: return dispatch_q4_0_multi<4>(pool, targets, n_targets, row_bytes, n_blocks, cols, activations);
        case 5: return dispatch_q4_0_multi<5>(pool, targets, n_targets, row_bytes, n_blocks, cols, activations);
        case 6: return dispatch_q4_0_multi<6>(pool, targets, n_targets, row_bytes, n_blocks, cols, activations);
        case 7: return dispatch_q4_0_multi<7>(pool, targets, n_targets, row_bytes, n_blocks, cols, activations);
        case 8: return dispatch_q4_0_multi<8>(pool, targets, n_targets, row_bytes, n_blocks, cols, activations);
        default: return PtqStatus::shape;
    }
}

PtqStatus project_q4_0_parallel(WorkerPool & pool,
                                const uint8_t * weights, size_t weight_bytes,
                                size_t out_rows, size_t cols,
                                const float * activations, size_t nt,
                                float * output) noexcept {
    PtqProjTarget tgt{weights, weight_bytes, out_rows, output};
    return project_q4_0_multi_parallel(pool, &tgt, 1, cols, activations, nt);
}

PtqStatus project_q4_0_swiglu_parallel(WorkerPool & pool,
                                       const uint8_t * w_gate, size_t gate_bytes,
                                       const uint8_t * w_up, size_t up_bytes,
                                       size_t out_rows, size_t cols,
                                       const float * activations, size_t nt,
                                       float * output) noexcept {
    if (!w_gate || !w_up || !activations || !output || !out_rows || !nt || nt > ptq_tile ||
        !cols || cols % q4_0_weights) return PtqStatus::shape;
    const size_t n_blocks = cols / q4_0_weights;
    size_t row_bytes = 0, req_bytes = 0;
    if (!safe_mul(n_blocks, q4_0_bytes, row_bytes) ||
        !safe_mul(out_rows, row_bytes, req_bytes) ||
        req_bytes != gate_bytes || req_bytes != up_bytes) return PtqStatus::extent;
    for (size_t i = 0; i < nt * cols; ++i) {
        if (!std::isfinite(activations[i])) return PtqStatus::nonfinite;
    }
    switch (nt) {
        case 1: return dispatch_q4_0_swiglu<1>(pool, w_gate, w_up, row_bytes, n_blocks, out_rows, cols, activations, output);
        case 2: return dispatch_q4_0_swiglu<2>(pool, w_gate, w_up, row_bytes, n_blocks, out_rows, cols, activations, output);
        case 3: return dispatch_q4_0_swiglu<3>(pool, w_gate, w_up, row_bytes, n_blocks, out_rows, cols, activations, output);
        case 4: return dispatch_q4_0_swiglu<4>(pool, w_gate, w_up, row_bytes, n_blocks, out_rows, cols, activations, output);
        case 5: return dispatch_q4_0_swiglu<5>(pool, w_gate, w_up, row_bytes, n_blocks, out_rows, cols, activations, output);
        case 6: return dispatch_q4_0_swiglu<6>(pool, w_gate, w_up, row_bytes, n_blocks, out_rows, cols, activations, output);
        case 7: return dispatch_q4_0_swiglu<7>(pool, w_gate, w_up, row_bytes, n_blocks, out_rows, cols, activations, output);
        case 8: return dispatch_q4_0_swiglu<8>(pool, w_gate, w_up, row_bytes, n_blocks, out_rows, cols, activations, output);
        default: return PtqStatus::shape;
    }
}

} // namespace wayra_bonsai
