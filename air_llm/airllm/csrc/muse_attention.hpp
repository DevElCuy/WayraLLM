// Exact attention for grouped queries on AVX2/FMA/F16C, for passes of a few rows.
//
// ggml handles each (query head, row) pair on its own below 64 rows, so with 16 query heads per K/V head it reads and
// converts the same cells 16 times per row. Here the cells are split between threads instead: each thread converts a
// tile of cells once and uses it for every query of that K/V head. `partial` computes one thread's share and `merge`
// combines the shares. The split depends only on the thread count, so results repeat bit for bit.
#pragma once
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace gqa {
constexpr int D = 128, NQ = 32, NKV = 2, GROUP = NQ / NKV, TILE = 64, W = 16, MAX_ROWS = 64;
constexpr int PART = 2 + D;      // one query's share: highest score, sum of weights, weighted values

inline __m256 vexp(__m256 x) {                      // x <= 0; relative error about 1e-7; 0 below -87 and for -inf
    const __m256 keep = _mm256_cmp_ps(x, _mm256_set1_ps(-87.0f), _CMP_GE_OQ);
    x = _mm256_max_ps(x, _mm256_set1_ps(-87.0f));
    const __m256 k = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(k, _mm256_set1_ps(0.693359375f), x);
    r = _mm256_fnmadd_ps(k, _mm256_set1_ps(-2.12194440e-4f), r);
    __m256 p = _mm256_set1_ps(1.9875691500e-4f);
    for (float c : {1.3981999507e-3f, 8.3334519073e-3f, 4.1665795894e-2f, 1.6666665459e-1f, 5.0000001201e-1f, 1.0f, 1.0f})
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(c));
    const __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(k), _mm256_set1_epi32(127)), 23);
    return _mm256_and_ps(_mm256_mul_ps(p, _mm256_castsi256_ps(e)), keep);
}

// c[r][0..15] (+)= sum over depth of a[r * as + d * ad] * b[d * 16 + 0..15]
template <int R, bool ADD> inline void kernel(const float * a, int64_t as, int64_t ad, const float * b, int depth, float * c, int64_t cs) {
    __m256 lo[R], hi[R];
    for (int r = 0; r < R; ++r) {
        lo[r] = ADD ? _mm256_loadu_ps(c + r * cs) : _mm256_setzero_ps();
        hi[r] = ADD ? _mm256_loadu_ps(c + r * cs + 8) : _mm256_setzero_ps();
    }
    for (int d = 0; d < depth; ++d) {
        const __m256 b0 = _mm256_load_ps(b + d * W), b1 = _mm256_load_ps(b + d * W + 8);
#pragma GCC unroll 6
        for (int r = 0; r < R; ++r) {
            const __m256 x = _mm256_broadcast_ss(a + r * as + d * ad);
            lo[r] = _mm256_fmadd_ps(x, b0, lo[r]); hi[r] = _mm256_fmadd_ps(x, b1, hi[r]);
        }
    }
    for (int r = 0; r < R; ++r) { _mm256_storeu_ps(c + r * cs, lo[r]); _mm256_storeu_ps(c + r * cs + 8, hi[r]); }
}
template <bool ADD> inline void rows(int n, const float * a, int64_t as, int64_t ad, const float * b, int depth, float * c, int64_t cs) {
    for (; n >= 6; n -= 6, a += 6 * as, c += 6 * cs) kernel<6, ADD>(a, as, ad, b, depth, c, cs);
    switch (n) {
        case 5: kernel<5, ADD>(a, as, ad, b, depth, c, cs); break;
        case 4: kernel<4, ADD>(a, as, ad, b, depth, c, cs); break;
        case 3: kernel<3, ADD>(a, as, ad, b, depth, c, cs); break;
        case 2: kernel<2, ADD>(a, as, ad, b, depth, c, cs); break;
        case 1: kernel<1, ADD>(a, as, ad, b, depth, c, cs); break;
        default: break;
    }
}
inline void transpose8(const __m256 * r, float * out, int64_t stride) {
    const __m256 a0 = _mm256_unpacklo_ps(r[0], r[1]), a1 = _mm256_unpackhi_ps(r[0], r[1]), a2 = _mm256_unpacklo_ps(r[2], r[3]), a3 = _mm256_unpackhi_ps(r[2], r[3]);
    const __m256 a4 = _mm256_unpacklo_ps(r[4], r[5]), a5 = _mm256_unpackhi_ps(r[4], r[5]), a6 = _mm256_unpacklo_ps(r[6], r[7]), a7 = _mm256_unpackhi_ps(r[6], r[7]);
    const __m256 b0 = _mm256_shuffle_ps(a0, a2, 0x44), b1 = _mm256_shuffle_ps(a0, a2, 0xEE), b2 = _mm256_shuffle_ps(a1, a3, 0x44), b3 = _mm256_shuffle_ps(a1, a3, 0xEE);
    const __m256 b4 = _mm256_shuffle_ps(a4, a6, 0x44), b5 = _mm256_shuffle_ps(a4, a6, 0xEE), b6 = _mm256_shuffle_ps(a5, a7, 0x44), b7 = _mm256_shuffle_ps(a5, a7, 0xEE);
    _mm256_store_ps(out + 0 * stride, _mm256_permute2f128_ps(b0, b4, 0x20)); _mm256_store_ps(out + 1 * stride, _mm256_permute2f128_ps(b1, b5, 0x20));
    _mm256_store_ps(out + 2 * stride, _mm256_permute2f128_ps(b2, b6, 0x20)); _mm256_store_ps(out + 3 * stride, _mm256_permute2f128_ps(b3, b7, 0x20));
    _mm256_store_ps(out + 4 * stride, _mm256_permute2f128_ps(b0, b4, 0x31)); _mm256_store_ps(out + 5 * stride, _mm256_permute2f128_ps(b1, b5, 0x31));
    _mm256_store_ps(out + 6 * stride, _mm256_permute2f128_ps(b2, b6, 0x31)); _mm256_store_ps(out + 7 * stride, _mm256_permute2f128_ps(b3, b7, 0x31));
}

// One thread's share, for T <= MAX_ROWS rows. q: [T][NQ][D] floats. k, v: FP16, cell c of K/V head h at (c * NKV + h) * D. mask: [T][n] FP16, 0 or -inf.
// cells: optional list of n cell numbers (to attend to selected blocks only); entry i uses mask column i. part: [T][NQ][PART].
inline void partial(const float * q, const uint16_t * k, const uint16_t * v, const uint16_t * mask, const int32_t * cells,
                    int64_t n, int T, float scale, int ith, int nth, float * part) {
    const int64_t tiles = (n + TILE - 1) / TILE, first = tiles * ith / nth * TILE, end = std::min(n, tiles * (ith + 1) / nth * TILE);
    for (int64_t i = 0; i < int64_t(T) * NQ; ++i) { part[i * PART] = -INFINITY; std::memset(part + i * PART + 1, 0, sizeof(float) * (PART - 1)); }
    alignas(64) float kp[TILE * D], vp[TILE * D], s[GROUP][TILE];
    alignas(64) static const uint16_t none[D] = {};
    const __m256 vscale = _mm256_set1_ps(scale);
    for (int64_t c0 = first; c0 < end; c0 += TILE) {
        const int len = int(std::min<int64_t>(TILE, end - c0));
        int state[MAX_ROWS], open = 0;               // per row: 0 all visible, 1 some hidden, 2 all hidden
        for (int t = 0; t < T; ++t) {
            const uint16_t * m = mask + t * n + c0; int hidden = 0;
            for (int i = 0; i < len; ++i) hidden += m[i] != 0;
            state[t] = hidden == 0 && len == TILE ? 0 : hidden == len ? 2 : 1; open += state[t] != 2;
        }
        if (!open) continue;
        for (int h = 0; h < NKV; ++h) {
            auto row = [&](const uint16_t * base, int i) { return i < len ? base + ((cells ? cells[c0 + i] : c0 + i) * NKV + h) * D : none; };
            for (int p = 0; p < TILE; p += 8) {     // keys: panels of 16 cells, one row per dimension
                const uint16_t * r[8]; for (int i = 0; i < 8; ++i) r[i] = row(k, p + i);
                float * o = kp + (p / W) * W * D + p % W;
                for (int d = 0; d < D; d += 8) {
                    __m256 x[8]; for (int i = 0; i < 8; ++i) x[i] = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(r[i] + d)));
                    transpose8(x, o + d * W, W);
                }
            }
            for (int i = 0; i < TILE; ++i) {        // values: panels of 16 dimensions, one row per cell
                const uint16_t * r = row(v, i);
                for (int d = 0; d < D; d += 8) _mm256_store_ps(vp + (d / W) * W * TILE + i * W + d % W, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(r + d))));
            }
            for (int t = 0; t < T; ++t) {
                if (state[t] == 2) continue;
                const float * qt = q + (int64_t(t) * NQ + h * GROUP) * D;
                float * pt = part + (int64_t(t) * NQ + h * GROUP) * PART;
                for (int p = 0; p < TILE; p += W) rows<false>(GROUP, qt, D, 1, kp + p * D, D, s[0] + p, TILE);
                alignas(32) float hide[TILE];
                if (state[t]) for (int i = 0; i < TILE; ++i) hide[i] = i < len && mask[t * n + c0 + i] == 0 ? 0.0f : -INFINITY;
                for (int g = 0; g < GROUP; ++g) {
                    __m256 mx = _mm256_set1_ps(-INFINITY);
                    for (int i = 0; i < TILE; i += 8) {
                        __m256 x = _mm256_mul_ps(_mm256_load_ps(s[g] + i), vscale);
                        if (state[t]) x = _mm256_add_ps(x, _mm256_load_ps(hide + i));
                        _mm256_store_ps(s[g] + i, x); mx = _mm256_max_ps(mx, x);
                    }
                    alignas(32) float m8[8]; _mm256_store_ps(m8, mx);
                    float * o = pt + g * PART; const float top = *std::max_element(m8, m8 + 8);
                    if (top > o[0]) {
                        const __m256 f = _mm256_set1_ps(std::exp(o[0] - top));
                        o[0] = top; o[1] *= _mm256_cvtss_f32(f);
                        for (int d = 0; d < D; d += 8) _mm256_storeu_ps(o + 2 + d, _mm256_mul_ps(_mm256_loadu_ps(o + 2 + d), f));
                    }
                    const __m256 m = _mm256_set1_ps(o[0]); __m256 sum = _mm256_setzero_ps();
                    for (int i = 0; i < TILE; i += 8) { const __m256 e = vexp(_mm256_sub_ps(_mm256_load_ps(s[g] + i), m)); _mm256_store_ps(s[g] + i, e); sum = _mm256_add_ps(sum, e); }
                    _mm256_store_ps(m8, sum);
                    o[1] += ((m8[0] + m8[1]) + (m8[2] + m8[3])) + ((m8[4] + m8[5]) + (m8[6] + m8[7]));
                }
                for (int d = 0; d < D; d += W) rows<true>(GROUP, s[0], TILE, 1, vp + d * TILE, TILE, pt + 2 + d, PART);
            }
        }
    }
}
// Merges the partial sums of `nparts` threads for queries [a, b). parts: [nparts][T * NQ][PART]; out: [T * NQ][D].
inline void merge(const float * parts, int nparts, int64_t queries, int64_t a, int64_t b, float * out) {
    for (int64_t i = a; i < b; ++i) {
        float top = -INFINITY, sum = 0; float * o = out + i * D;
        for (int p = 0; p < nparts; ++p) top = std::max(top, parts[(p * queries + i) * PART]);
        std::memset(o, 0, sizeof(float) * D);
        if (top == -INFINITY) continue;
        for (int p = 0; p < nparts; ++p) {
            const float * x = parts + (p * queries + i) * PART; if (x[0] == -INFINITY) continue;
            const float f = std::exp(x[0] - top); sum += x[1] * f;
            for (int d = 0; d < D; ++d) o[d] += x[2 + d] * f;
        }
        for (int d = 0; d < D; ++d) o[d] /= sum;
    }
}
}  // namespace gqa
