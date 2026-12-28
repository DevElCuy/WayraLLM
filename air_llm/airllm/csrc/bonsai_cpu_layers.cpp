#include "bonsai_cpu_layers.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <sys/mman.h>
#include <unistd.h>

#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
#include <immintrin.h>
#define WAYRA_CPU_F16C 1
#else
#define WAYRA_CPU_F16C 0
#endif

namespace wayra_bonsai {
namespace {

inline double sigmoid_d(double x) noexcept {
    const double e = std::exp(-std::abs(x));
    return x < 0.0 ? e / (1.0 + e) : 1.0 / (1.0 + e);
}

inline uint16_t f32_to_f16(float x) noexcept {
#if WAYRA_CPU_F16C
    return static_cast<uint16_t>(_mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(x), _MM_FROUND_TO_NEAREST_INT)));
#else
    _Float16 h = static_cast<_Float16>(x);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
#endif
}

inline float f16_to_f32(uint16_t bits) noexcept {
#if WAYRA_CPU_F16C
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits)));
#else
    _Float16 h;
    std::memcpy(&h, &bits, sizeof(bits));
    return static_cast<float>(h);
#endif
}

inline void zero_or_madvise(void * ptr, size_t bytes) noexcept {
    if (!ptr || bytes == 0) return;
    const size_t pg = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    const uintptr_t a = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t i = (a + pg - 1) / pg * pg;
    const uintptr_t j = (a + bytes) / pg * pg;
    if (j > i && madvise(reinterpret_cast<void *>(i), j - i, MADV_DONTNEED) == 0) {
        auto * p = static_cast<uint8_t *>(ptr);
        std::memset(p, 0, i - a);
        std::memset(p + (j - a), 0, (a + bytes) - j);
    } else {
        std::memset(ptr, 0, bytes);
    }
}

inline bool put_finite(double v, float & dst) noexcept {
    if (!std::isfinite(v) || std::abs(v) > std::numeric_limits<float>::max()) return false;
    dst = static_cast<float>(v);
    return true;
}

} // namespace

// ---------------------------------------------------------------- TrunkScratch
void TrunkScratch::allocate() {
    normed.resize(ptq_tile * kBonsaiD);
    rot_5120.resize(ptq_tile * kBonsaiD);
    rot_6144.resize(ptq_tile * kBonsaiTxtQdim);
    rot_17408.resize(ptq_tile * kBonsaiFfn);
    qg.resize(ptq_tile * 2 * kBonsaiTxtQdim);
    k.resize(ptq_tile * kBonsaiTxtKvdim);
    v.resize(ptq_tile * kBonsaiTxtKvdim);
    q_rot.resize(ptq_tile * kBonsaiTxtQdim);
    gate_txt.resize(ptq_tile * kBonsaiTxtQdim);
    k_rot.resize(ptq_tile * kBonsaiTxtKvdim);
    qkv_gdn.resize(ptq_tile * kBonsaiGdnC);
    convolved.resize(ptq_tile * kBonsaiGdnC);
    z_gdn.resize(ptq_tile * kBonsaiGdnVdim);
    alpha_gdn.resize(ptq_tile * kBonsaiGdnH);
    beta_gdn.resize(ptq_tile * kBonsaiGdnH);
    mixed.resize(ptq_tile * kBonsaiGdnVdim);
    attn_out.resize(ptq_tile * kBonsaiD);
    ffn_gate.resize(ptq_tile * kBonsaiFfn);
    ffn_up.resize(ptq_tile * kBonsaiFfn);
    ffn_down.resize(ptq_tile * kBonsaiD);
}

// ---------------------------------------------------------------- GdnLayerState
void GdnLayerState::init(size_t max_rollback) {
    conv.assign(kConvElems, 0.0f);
    state.assign(kStateElems, 0.0f);
    max_rb = max_rollback;
    rb_pos0 = -1;
    rb_nt = 0;
    if (max_rb > 0) {
        rb_state_prev.assign(kStateElems, 0.0f);
        rb_conv.assign((max_rb + 1) * kConvElems, 0.0f);
        rb_convolved.assign(max_rb * kBonsaiGdnC, 0.0f);
        rb_alpha.assign(max_rb * kBonsaiGdnH, 0.0f);
        rb_beta.assign(max_rb * kBonsaiGdnH, 0.0f);
    } else {
        rb_state_prev.clear();
        rb_conv.clear();
        rb_convolved.clear();
        rb_alpha.clear();
        rb_beta.clear();
    }
}

void GdnLayerState::reset() {
    zero_or_madvise(conv.data(), conv.size() * sizeof(float));
    zero_or_madvise(state.data(), state.size() * sizeof(float));
    rb_pos0 = -1;
    rb_nt = 0;
    if (!rb_state_prev.empty()) zero_or_madvise(rb_state_prev.data(), rb_state_prev.size() * sizeof(float));
    if (!rb_conv.empty()) zero_or_madvise(rb_conv.data(), rb_conv.size() * sizeof(float));
    if (!rb_convolved.empty()) zero_or_madvise(rb_convolved.data(), rb_convolved.size() * sizeof(float));
    if (!rb_alpha.empty()) zero_or_madvise(rb_alpha.data(), rb_alpha.size() * sizeof(float));
    if (!rb_beta.empty()) zero_or_madvise(rb_beta.data(), rb_beta.size() * sizeof(float));
}

bool GdnLayerState::has_pos(int64_t target_pos) const noexcept {
    if (target_pos == 0) return true;
    if (max_rb == 0 || rb_pos0 < 0 || target_pos < rb_pos0) return false;
    return target_pos <= rb_pos0 + int64_t(rb_nt);
}

namespace {
// Bit-exact single-head single-token DeltaNet state update (optionally computing output y).
// Shared between forward run_gdn_layer and compact-replay rollback for guaranteed 0.000e+00 parity!
template <bool COMPUTE_Y>
inline bool gdn_head_step(float * S, size_t hd,
                          const float * convolved_tok, float alpha_val, float beta_val,
                          const TrunkLayerViews & w, double inv_sqrt_d,
                          std::array<double, kBonsaiGdnD> * y_out) noexcept {
    const size_t hk = hd % kBonsaiGdnK; // Pinned Qwen3.5 GDN repeats whole key groups
    const float * qrow = convolved_tok + hk * kBonsaiGdnD;
    const float * krow = convolved_tok + kBonsaiGdnKdim + hk * kBonsaiGdnD;
    const float * vrow = convolved_tok + 2 * kBonsaiGdnKdim + hd * kBonsaiGdnD;

    const double beta = sigmoid_d(double(beta_val));
    const double a_in = double(alpha_val) + double(w.ssm_dt_bias[hd]);
    const double sp = a_in > 20.0 ? a_in : std::log1p(std::exp(a_in));
    const double log_g = sp * double(w.ssm_a[hd]);
    if (!std::isfinite(log_g) || log_g > 0.0) return false;
    const double decay = std::exp(log_g);
#if WAYRA_CPU_F16C
    static_assert(kBonsaiGdnD % 16 == 0, "AVX2 GDN recurrence requires 16-wide head dimension");
    const float f_decay = static_cast<float>(decay);
    const float f_beta  = static_cast<float>(beta);
    const __m256 v_decay = _mm256_set1_ps(f_decay);
    const __m256 v_abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 v_inf = _mm256_set1_ps(std::numeric_limits<float>::infinity());
    auto hsum256 = [](__m256 v) noexcept -> float {
        __m128 lo = _mm256_castps256_ps128(v);
        __m128 hi = _mm256_extractf128_ps(v, 1);
        __m128 s = _mm_add_ps(lo, hi);
        s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        return _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)));
    };
    int bad_mask = 0;
    for (size_t j = 0; j < kBonsaiGdnD; ++j) {
        float * col = S + j * kBonsaiGdnD;
        if (j + 2 < kBonsaiGdnD) {
            const char * pf = reinterpret_cast<const char *>(S + (j + 2) * kBonsaiGdnD);
            _mm_prefetch(pf +   0, _MM_HINT_T0);
            _mm_prefetch(pf + 128, _MM_HINT_T0);
            _mm_prefetch(pf + 256, _MM_HINT_T0);
            _mm_prefetch(pf + 384, _MM_HINT_T0);
        }
        __m256 vp0 = _mm256_setzero_ps();
        __m256 vp1 = _mm256_setzero_ps();
        for (size_t i = 0; i < kBonsaiGdnD; i += 16) {
            vp0 = _mm256_fmadd_ps(_mm256_loadu_ps(col + i + 0), _mm256_loadu_ps(krow + i + 0), vp0);
            vp1 = _mm256_fmadd_ps(_mm256_loadu_ps(col + i + 8), _mm256_loadu_ps(krow + i + 8), vp1);
        }
        const float pred = hsum256(_mm256_add_ps(vp0, vp1));
        const float delta = (vrow[j] - f_decay * pred) * f_beta;
        const __m256 v_delta = _mm256_set1_ps(delta);
        __m256 vd0 = _mm256_setzero_ps();
        __m256 vd1 = _mm256_setzero_ps();
        __m256 v_ok = _mm256_setzero_ps();
        for (size_t i = 0; i < kBonsaiGdnD; i += 16) {
            const __m256 c0 = _mm256_fmadd_ps(v_decay, _mm256_loadu_ps(col + i + 0),
                                              _mm256_mul_ps(v_delta, _mm256_loadu_ps(krow + i + 0)));
            const __m256 c1 = _mm256_fmadd_ps(v_decay, _mm256_loadu_ps(col + i + 8),
                                              _mm256_mul_ps(v_delta, _mm256_loadu_ps(krow + i + 8)));
            _mm256_storeu_ps(col + i + 0, c0);
            _mm256_storeu_ps(col + i + 8, c1);
            if constexpr (COMPUTE_Y) {
                vd0 = _mm256_fmadd_ps(c0, _mm256_loadu_ps(qrow + i + 0), vd0);
                vd1 = _mm256_fmadd_ps(c1, _mm256_loadu_ps(qrow + i + 8), vd1);
            }
            v_ok = _mm256_or_ps(v_ok, _mm256_cmp_ps(_mm256_and_ps(c0, v_abs_mask), v_inf, _CMP_NLT_UQ));
            v_ok = _mm256_or_ps(v_ok, _mm256_cmp_ps(_mm256_and_ps(c1, v_abs_mask), v_inf, _CMP_NLT_UQ));
        }
        bad_mask |= _mm256_movemask_ps(v_ok);
        if constexpr (COMPUTE_Y) {
            const float dot = hsum256(_mm256_add_ps(vd0, vd1));
            if (!std::isfinite(pred) || !std::isfinite(delta) || !std::isfinite(dot)) bad_mask |= 1;
            (*y_out)[j] = double(dot) * inv_sqrt_d;
        } else {
            (void)qrow; (void)inv_sqrt_d; (void)y_out;
            if (!std::isfinite(pred) || !std::isfinite(delta)) bad_mask |= 1;
        }
    }
    return bad_mask == 0;
#else
    for (size_t j = 0; j < kBonsaiGdnD; ++j) {
        float * col = S + j * kBonsaiGdnD;
        double pred = 0.0;
        for (size_t i = 0; i < kBonsaiGdnD; ++i) pred += double(col[i]) * double(krow[i]);
        const double delta = (double(vrow[j]) - decay * pred) * beta;
        double dot = 0.0;
        for (size_t i = 0; i < kBonsaiGdnD; ++i) {
            const double ns = decay * double(col[i]) + delta * double(krow[i]);
            if (!put_finite(ns, col[i])) return false;
            if constexpr (COMPUTE_Y) dot += double(col[i]) * double(qrow[i]);
        }
        if constexpr (COMPUTE_Y) (*y_out)[j] = dot * inv_sqrt_d;
        else { (void)qrow; (void)inv_sqrt_d; (void)y_out; }
    }
    return true;
#endif
}
} // namespace

// ---------------------------------------------------------------- TextLayerState
void TextLayerState::init(size_t ctx_len, bool use_f32) {
    n_ctx = ctx_len;
    kv_f32 = use_f32;
    if (kv_f32) {
        k32.assign(n_ctx * kBonsaiTxtKvdim, 0.0f);
        v32.assign(n_ctx * kBonsaiTxtKvdim, 0.0f);
        k16.clear();
        v16.clear();
    } else {
        k16.assign(n_ctx * kBonsaiTxtKvdim, 0u);
        v16.assign(n_ctx * kBonsaiTxtKvdim, 0u);
        k32.clear();
        v32.clear();
    }
}

void TextLayerState::reset() {
    if (kv_f32) {
        zero_or_madvise(k32.data(), k32.size() * sizeof(float));
        zero_or_madvise(v32.data(), v32.size() * sizeof(float));
    } else {
        zero_or_madvise(k16.data(), k16.size() * sizeof(uint16_t));
        zero_or_madvise(v16.data(), v16.size() * sizeof(uint16_t));
    }
}

// ---------------------------------------------------------------- CpuTrunk
CpuTrunk::~CpuTrunk() {
    if (profile_ && prof_.calls > 0) {
        const double total = prof_.ptq_ffn_gu_s + prof_.ptq_ffn_down_s + prof_.ptq_attn_s +
                             prof_.ptq_head_s + prof_.f32_ab_s + prof_.basis_s +
                             prof_.gdn_conv_s + prof_.gdn_rec_s + prof_.text_attn_s + prof_.rms_res_s;
        std::fprintf(stderr,
            "\n[wayra_bonsai CPU PROFILE] calls=%llu tokens=%llu total=%.3fs (%.1f ms/tok)\n"
            "  ptq_ffn_gu   : %7.3fs (%5.1f%%)\n"
            "  ptq_ffn_down : %7.3fs (%5.1f%%)\n"
            "  ptq_attn     : %7.3fs (%5.1f%%)\n"
            "  ptq_head     : %7.3fs (%5.1f%%)\n"
            "  f32_ab       : %7.3fs (%5.1f%%)\n"
            "  basis        : %7.3fs (%5.1f%%)\n"
            "  gdn_conv     : %7.3fs (%5.1f%%)\n"
            "  gdn_rec      : %7.3fs (%5.1f%%)\n"
            "  text_attn    : %7.3fs (%5.1f%%)\n"
            "  rms_res      : %7.3fs (%5.1f%%)\n",
            (unsigned long long)prof_.calls, (unsigned long long)prof_.tokens, total,
            1000.0 * total / std::max<double>(1.0, double(prof_.tokens)),
            prof_.ptq_ffn_gu_s,   100.0 * prof_.ptq_ffn_gu_s   / std::max(1e-9, total),
            prof_.ptq_ffn_down_s, 100.0 * prof_.ptq_ffn_down_s / std::max(1e-9, total),
            prof_.ptq_attn_s,     100.0 * prof_.ptq_attn_s     / std::max(1e-9, total),
            prof_.ptq_head_s,     100.0 * prof_.ptq_head_s     / std::max(1e-9, total),
            prof_.f32_ab_s,       100.0 * prof_.f32_ab_s       / std::max(1e-9, total),
            prof_.basis_s,        100.0 * prof_.basis_s        / std::max(1e-9, total),
            prof_.gdn_conv_s,     100.0 * prof_.gdn_conv_s     / std::max(1e-9, total),
            prof_.gdn_rec_s,      100.0 * prof_.gdn_rec_s      / std::max(1e-9, total),
            prof_.text_attn_s,    100.0 * prof_.text_attn_s    / std::max(1e-9, total),
            prof_.rms_res_s,      100.0 * prof_.rms_res_s      / std::max(1e-9, total));
    }
}

void CpuTrunk::init(int n_cpu_layers, size_t n_ctx, bool kv_f32, size_t max_rollback,
                    const SharedWeightViews & shared,
                    const std::array<TrunkLayerViews, kBonsaiTrunk> & layers,
                    const MtpWeightViews & mtp,
                    bool use_mtp) {
    if (n_cpu_layers < 0 || n_cpu_layers > int(kBonsaiTrunk)) {
        throw std::invalid_argument("wayra_bonsai: cpu_layers must be in 0..64");
    }
    if (n_ctx == 0 || n_ctx > 262144) {
        throw std::invalid_argument("wayra_bonsai: invalid n_ctx");
    }
    const char * pe = std::getenv("WAYRA_BONSAI_CPU_PROFILE");
    profile_ = (pe && pe[0] == '1');
    n_cpu_layers_ = n_cpu_layers;
    n_ctx_ = n_ctx;
    kv_f32_ = kv_f32;
    max_rollback_ = std::min<size_t>(max_rollback, ptq_tile);
    shared_ = shared;
    layers_ = layers;
    mtp_w_ = mtp;
    mtp_ready_ = (n_cpu_layers_ == int(kBonsaiTrunk) && use_mtp && mtp.present);
    scratch_.allocate();

    gdn_states_.resize(kBonsaiTrunk);
    text_states_.resize(kBonsaiTrunk);
    for (int il = 0; il < n_cpu_layers_; ++il) {
        if (is_text_layer(il)) {
            text_states_[il].init(n_ctx_, kv_f32_);
        } else {
            gdn_states_[il].init(max_rollback_);
        }
    }
    if (mtp_ready_) {
        mtp_kv_.init(n_ctx_, kv_f32_);
        prev_h_nextn_.assign(kBonsaiD, 0.0f);
        last_h_nextn_.assign(kBonsaiD, 0.0f);
        batch_h_nextn_.assign(ptq_tile * kBonsaiD, 0.0f);
        mtp_e_tmp_.assign(ptq_tile * kBonsaiD, 0.0f);
        mtp_h_tmp_.assign(ptq_tile * kBonsaiD, 0.0f);
        mtp_cat_.assign(ptq_tile * 2 * kBonsaiD, 0.0f);
        mtp_cur_.assign(ptq_tile * kBonsaiD, 0.0f);
    }
    reset();
}

void CpuTrunk::reset() {
    for (int il = 0; il < n_cpu_layers_; ++il) {
        if (is_text_layer(il)) text_states_[il].reset();
        else gdn_states_[il].reset();
    }
    if (mtp_ready_) {
        mtp_kv_.reset();
        std::fill(prev_h_nextn_.begin(), prev_h_nextn_.end(), 0.0f);
        std::fill(last_h_nextn_.begin(), last_h_nextn_.end(), 0.0f);
        std::fill(batch_h_nextn_.begin(), batch_h_nextn_.end(), 0.0f);
        last_h_count_ = 0;
        has_prev_h_ = false;
        mtp_n_past_ = 0;
    }
    n_past_ = 0;
    last_batch_ = 0;
}

PtqStatus CpuTrunk::embed_tokens(const int32_t * tokens, size_t nt, float * h_out) const noexcept {
    return embed_ptq1_lookup(shared_.token_embd, shared_.token_embd_bytes,
                             kBonsaiVocab, kBonsaiD, shared_.basis_5120,
                             tokens, nt, h_out);
}

// ---------------------------------------------------------------- Shared FFN Block
PtqStatus CpuTrunk::run_ffn_block(WorkerPool & pool, const TrunkLayerViews & w, size_t nt, float * h) {
    using Clk = std::chrono::steady_clock;
    auto t0 = profile_ ? Clk::now() : Clk::time_point{};
    auto rc = rms_norm_fast(h, kBonsaiD, nt, w.post_attn_norm, kBonsaiEps, scratch_.normed.data());
    if (rc != PtqStatus::ok) return rc;
    auto t1 = profile_ ? Clk::now() : Clk::time_point{};
    if (apply_basis_fast(shared_.basis_5120, BasisDirection::before_projection,
                         scratch_.normed.data(), kBonsaiD, nt, scratch_.rot_5120.data()) != BasisStatus::ok) {
        return PtqStatus::nonfinite;
    }
    auto t2 = profile_ ? Clk::now() : Clk::time_point{};
    rc = project_ptq1_swiglu_parallel(pool, w.ffn_gate, w.ffn_gate_bytes, w.ffn_up, w.ffn_up_bytes,
                                      kBonsaiFfn, kBonsaiD, scratch_.rot_5120.data(), nt, scratch_.ffn_up.data());
    if (rc != PtqStatus::ok) return rc;
    auto t3 = profile_ ? Clk::now() : Clk::time_point{};
    if (apply_basis_fast(shared_.basis_17408, BasisDirection::before_projection,
                         scratch_.ffn_up.data(), kBonsaiFfn, nt, scratch_.rot_17408.data()) != BasisStatus::ok) {
        return PtqStatus::nonfinite;
    }
    auto t4 = profile_ ? Clk::now() : Clk::time_point{};
    rc = project_ptq1_parallel(pool, w.ffn_down, w.ffn_down_bytes, kBonsaiD, kBonsaiFfn,
                               scratch_.rot_17408.data(), nt, scratch_.ffn_down.data());
    if (rc != PtqStatus::ok) return rc;
    auto t5 = profile_ ? Clk::now() : Clk::time_point{};
    for (size_t i = 0; i < nt * kBonsaiD; ++i) {
        if (!put_finite(double(h[i]) + double(scratch_.ffn_down[i]), h[i])) return PtqStatus::nonfinite;
    }
    if (profile_) {
        const auto t6 = Clk::now();
        prof_.rms_res_s      += std::chrono::duration<double>((t1 - t0) + (t6 - t5)).count();
        prof_.basis_s        += std::chrono::duration<double>((t2 - t1) + (t4 - t3)).count();
        prof_.ptq_ffn_gu_s   += std::chrono::duration<double>(t3 - t2).count();
        prof_.ptq_ffn_down_s += std::chrono::duration<double>(t5 - t4).count();
    }
    return PtqStatus::ok;
}

// ---------------------------------------------------------------- GDN Layer
PtqStatus CpuTrunk::run_gdn_layer(WorkerPool & pool, int il, size_t pos0, size_t nt,
                                  float * h, bool record_rollback) {
    const auto & w = layers_[il];
    auto & st = gdn_states_[il];

    // Save pre-batch conv snapshot and defer ONE pre-batch state snapshot (`rb_state_prev`) into the
    // hd-outer DeltaNet recurrence loop (zero extra DRAM pass, zero intermediate rb_state copies!).
    const bool save_rb = (record_rollback && st.max_rb > 0 && nt <= st.max_rb);
    const bool save_state_pos0 = (save_rb && pos0 > 0);
    if (save_rb) {
        std::memcpy(st.rb_conv.data(), st.conv.data(), GdnLayerState::kConvElems * sizeof(float));
    }

    // 1. Attention RMSNorm + ONE shared 5120-wide forward Hadamard basis transform for QKV & Z
    using Clk = std::chrono::steady_clock;
    auto tp0 = profile_ ? Clk::now() : Clk::time_point{};
    auto rc = rms_norm_fast(h, kBonsaiD, nt, w.attn_norm, kBonsaiEps, scratch_.normed.data());
    if (rc != PtqStatus::ok) return rc;
    auto tp1 = profile_ ? Clk::now() : Clk::time_point{};
    if (apply_basis_fast(shared_.basis_5120, BasisDirection::before_projection,
                         scratch_.normed.data(), kBonsaiD, nt, scratch_.rot_5120.data()) != BasisStatus::ok) {
        return PtqStatus::nonfinite;
    }
    auto tp2 = profile_ ? Clk::now() : Clk::time_point{};

    // 2. Fused QKV + Z (PTQ1_0, 1 quantize + 1 barrier), alpha & beta (4-accum AVX2 FP32, no barrier)
    const PtqProjTarget gdn_targets[2] = {
        {w.attn_qkv,  w.attn_qkv_bytes,  kBonsaiGdnC,    scratch_.qkv_gdn.data()},
        {w.attn_gate, w.attn_gate_bytes, kBonsaiGdnVdim, scratch_.z_gdn.data()},
    };
    rc = project_ptq1_multi_parallel(pool, gdn_targets, 2, kBonsaiD, scratch_.rot_5120.data(), nt);
    if (rc != PtqStatus::ok) return rc;
    auto tp3 = profile_ ? Clk::now() : Clk::time_point{};
    rc = project_f32_parallel(pool, w.ssm_alpha, kBonsaiGdnH, kBonsaiD,
                              scratch_.normed.data(), nt, scratch_.alpha_gdn.data());
    if (rc != PtqStatus::ok) return rc;
    rc = project_f32_parallel(pool, w.ssm_beta, kBonsaiGdnH, kBonsaiD,
                              scratch_.normed.data(), nt, scratch_.beta_gdn.data());
    if (rc != PtqStatus::ok) return rc;
    if (profile_) {
        const auto tp4 = Clk::now();
        prof_.rms_res_s  += std::chrono::duration<double>(tp1 - tp0).count();
        prof_.basis_s    += std::chrono::duration<double>(tp2 - tp1).count();
        prof_.ptq_attn_s += std::chrono::duration<double>(tp3 - tp2).count();
        prof_.f32_ab_s   += std::chrono::duration<double>(tp4 - tp3).count();
    }

    // 3a+3b. Causal depthwise conv1d + SiLU + per-head L2 norm across all nt tokens first,
    // writing normalized qkv into scratch_.convolved[t * 10240] (<= 320 KiB, fits in L2!).
    constexpr size_t past = kBonsaiConvTaps - 1; // 3
    const double inv_sqrt_d = 1.0 / std::sqrt(double(kBonsaiGdnD));
    const auto tc0 = profile_ ? Clk::now() : Clk::time_point{};

    for (size_t t = 0; t < nt; ++t) {
        const float * cur_qkv = scratch_.qkv_gdn.data() + t * kBonsaiGdnC;
        float * convolved = scratch_.convolved.data() + t * kBonsaiGdnC;
        std::atomic<bool> conv_bad{false};
        pool.parallel_for([&](int tid, int nth) {
            const size_t c0 = (kBonsaiGdnC * size_t(tid)) / size_t(nth);
            const size_t c1 = (kBonsaiGdnC * size_t(tid + 1)) / size_t(nth);
            const float * s0 = st.conv.data() + 0 * kBonsaiGdnC;
            const float * s1 = st.conv.data() + 1 * kBonsaiGdnC;
            const float * s2 = st.conv.data() + 2 * kBonsaiGdnC;
            for (size_t ch = c0; ch < c1; ++ch) {
                if (conv_bad.load(std::memory_order_relaxed)) return;
                const float * cw = w.ssm_conv1d + ch * kBonsaiConvTaps;
                const double sum = double(s0[ch]) * double(cw[0]) +
                                   double(s1[ch]) * double(cw[1]) +
                                   double(s2[ch]) * double(cw[2]) +
                                   double(cur_qkv[ch]) * double(cw[3]);
                if (!put_finite(sum * sigmoid_d(sum), convolved[ch])) {
                    conv_bad.store(true, std::memory_order_relaxed);
                    return;
                }
            }
        });
        if (conv_bad.load(std::memory_order_relaxed)) return PtqStatus::nonfinite;

        // Shift conv history left by 1 and append current raw qkv
        std::memmove(st.conv.data(), st.conv.data() + kBonsaiGdnC, (past - 1) * kBonsaiGdnC * sizeof(float));
        std::memcpy(st.conv.data() + (past - 1) * kBonsaiGdnC, cur_qkv, kBonsaiGdnC * sizeof(float));
        if (save_rb && (t + 1 < nt)) {
            std::memcpy(st.rb_conv.data() + (t + 1) * GdnLayerState::kConvElems,
                        st.conv.data(), GdnLayerState::kConvElems * sizeof(float));
        }

        // L2 norm on Q (heads 0..15) and K (heads 16..31); V (48 heads) unnormalized
        for (size_t hk = 0; hk < 2 * kBonsaiGdnK; ++hk) {
            float * row = convolved + hk * kBonsaiGdnD;
            double ss = 0.0;
            for (size_t j = 0; j < kBonsaiGdnD; ++j) ss += double(row[j]) * double(row[j]);
            const double norm = std::max(std::sqrt(ss), double(kBonsaiEps));
            for (size_t j = 0; j < kBonsaiGdnD; ++j) row[j] = static_cast<float>(double(row[j]) / norm);
        }
        if (save_rb && (t + 1 < nt)) {
            std::memcpy(st.rb_convolved.data() + t * kBonsaiGdnC, convolved, kBonsaiGdnC * sizeof(float));
            std::memcpy(st.rb_alpha.data() + t * kBonsaiGdnH, scratch_.alpha_gdn.data() + t * kBonsaiGdnH, kBonsaiGdnH * sizeof(float));
            std::memcpy(st.rb_beta.data() + t * kBonsaiGdnH, scratch_.beta_gdn.data() + t * kBonsaiGdnH, kBonsaiGdnH * sizeof(float));
        }
    }

    // 3c. Parallel head-outer DeltaNet recurrence + gated output RMS across all 48 value heads:
    // Each head's 64 KiB state S is loaded from DRAM ONCE and stays 100% L2-resident across all nt tokens!
    const auto tr0 = profile_ ? Clk::now() : Clk::time_point{};
    if (profile_) prof_.gdn_conv_s += std::chrono::duration<double>(tr0 - tc0).count();
    std::atomic<bool> rec_bad{false};
    std::atomic<size_t> next_hd{0};
    pool.parallel_for([&](int /*tid*/, int /*nth*/) {
        std::array<double, kBonsaiGdnD> y{};
        while (true) {
            const size_t hd = next_hd.fetch_add(1, std::memory_order_relaxed);
            if (hd >= kBonsaiGdnH || rec_bad.load(std::memory_order_relaxed)) return;
            float * S = st.state.data() + hd * kBonsaiGdnD * kBonsaiGdnD;
            if (save_state_pos0) {
                std::memcpy(st.rb_state_prev.data() + hd * kBonsaiGdnD * kBonsaiGdnD,
                            S, kBonsaiGdnD * kBonsaiGdnD * sizeof(float));
            }
            for (size_t t = 0; t < nt; ++t) {
                const float * conv_t = scratch_.convolved.data() + t * kBonsaiGdnC;
                if (!gdn_head_step<true>(S, hd, conv_t,
                                         scratch_.alpha_gdn[t * kBonsaiGdnH + hd],
                                         scratch_.beta_gdn[t * kBonsaiGdnH + hd],
                                         w, inv_sqrt_d, &y)) {
                    rec_bad.store(true, std::memory_order_relaxed);
                    return;
                }
                double ss = 0.0;
                for (size_t j = 0; j < kBonsaiGdnD; ++j) ss += y[j] * y[j];
                const double inv_rms = 1.0 / std::sqrt(ss / double(kBonsaiGdnD) + double(kBonsaiEps));
                float * dst = scratch_.mixed.data() + t * kBonsaiGdnVdim + hd * kBonsaiGdnD;
                const float * zhd = scratch_.z_gdn.data() + t * kBonsaiGdnVdim + hd * kBonsaiGdnD;
                for (size_t j = 0; j < kBonsaiGdnD; ++j) {
                    const double zv = zhd[j];
                    if (!put_finite(y[j] * inv_rms * double(w.ssm_norm[j]) * (zv * sigmoid_d(zv)), dst[j])) {
                        rec_bad.store(true, std::memory_order_relaxed);
                        return;
                    }
                }
            }
        }
    });
    if (rec_bad.load(std::memory_order_relaxed)) return PtqStatus::nonfinite;
    if (profile_) prof_.gdn_rec_s += std::chrono::duration<double>(Clk::now() - tr0).count();

    if (save_rb) {
        st.rb_pos0 = int64_t(pos0);
        st.rb_nt = nt;
    } else {
        st.rb_pos0 = -1;
        st.rb_nt = 0;
    }

    // 4. GDN grouped output basis transform + ssm_out PTQ1_0 projection + residual add
    auto to0 = profile_ ? Clk::now() : Clk::time_point{};
    if (apply_basis_fast(shared_.basis_6144_gdn, BasisDirection::before_projection,
                         scratch_.mixed.data(), kBonsaiGdnVdim, nt, scratch_.rot_6144.data()) != BasisStatus::ok) {
        return PtqStatus::nonfinite;
    }
    auto to1 = profile_ ? Clk::now() : Clk::time_point{};
    rc = project_ptq1_parallel(pool, w.ssm_out, w.ssm_out_bytes, kBonsaiD, kBonsaiGdnVdim,
                               scratch_.rot_6144.data(), nt, scratch_.attn_out.data());
    if (rc != PtqStatus::ok) return rc;
    auto to2 = profile_ ? Clk::now() : Clk::time_point{};
    for (size_t i = 0; i < nt * kBonsaiD; ++i) {
        if (!put_finite(double(h[i]) + double(scratch_.attn_out[i]), h[i])) return PtqStatus::nonfinite;
    }
    if (profile_) {
        const auto to3 = Clk::now();
        prof_.basis_s    += std::chrono::duration<double>(to1 - to0).count();
        prof_.ptq_attn_s += std::chrono::duration<double>(to2 - to1).count();
        prof_.rms_res_s  += std::chrono::duration<double>(to3 - to2).count();
    }

    // 5. Post-attention RMSNorm + shared-basis FFN
    return run_ffn_block(pool, w, nt, h);
}

// ---------------------------------------------------------------- Text Full-Attention Layer
PtqStatus CpuTrunk::run_text_layer(WorkerPool & pool, int il, size_t pos0, size_t nt, float * h) {
    const auto & w = layers_[il];
    auto & st = text_states_[il];

    // 1. Attention RMSNorm + ONE shared 5120-wide forward Hadamard basis transform for QG, K, V
    using Clk = std::chrono::steady_clock;
    auto tt0 = profile_ ? Clk::now() : Clk::time_point{};
    auto rc = rms_norm_fast(h, kBonsaiD, nt, w.attn_norm, kBonsaiEps, scratch_.normed.data());
    if (rc != PtqStatus::ok) return rc;
    auto tt1 = profile_ ? Clk::now() : Clk::time_point{};
    if (apply_basis_fast(shared_.basis_5120, BasisDirection::before_projection,
                         scratch_.normed.data(), kBonsaiD, nt, scratch_.rot_5120.data()) != BasisStatus::ok) {
        return PtqStatus::nonfinite;
    }
    auto tt2 = profile_ ? Clk::now() : Clk::time_point{};

    // 2. Fused Q+gate (12288), K (1024), V (1024) — 1 quantize + 1 spin barrier
    const PtqProjTarget txt_targets[3] = {
        {w.attn_q, w.attn_q_bytes, 2 * kBonsaiTxtQdim, scratch_.qg.data()},
        {w.attn_k, w.attn_k_bytes, kBonsaiTxtKvdim,    scratch_.k.data()},
        {w.attn_v, w.attn_v_bytes, kBonsaiTxtKvdim,    scratch_.v.data()},
    };
    rc = project_ptq1_multi_parallel(pool, txt_targets, 3, kBonsaiD, scratch_.rot_5120.data(), nt);
    if (rc != PtqStatus::ok) return rc;
    auto tt3 = profile_ ? Clk::now() : Clk::time_point{};
    if (profile_) {
        prof_.rms_res_s  += std::chrono::duration<double>(tt1 - tt0).count();
        prof_.basis_s    += std::chrono::duration<double>(tt2 - tt1).count();
        prof_.ptq_attn_s += std::chrono::duration<double>(tt3 - tt2).count();
    }

    // 3. Interleaved Q/gate split + per-head Q/K RMSNorm + IMRoPE [p,p,p,0] (half-split NeoX)
    constexpr size_t half = kBonsaiRotDim / 2; // 32
    const float inv_step = std::pow(kBonsaiFreqBase, -2.0f / float(kBonsaiRotDim));
    for (size_t t = 0; t < nt; ++t) {
        std::array<float, half> cos_v{}, sin_v{};
        float theta = float(pos0 + t);
        for (size_t i = 0; i < half; ++i) {
            cos_v[i] = std::cos(theta);
            sin_v[i] = std::sin(theta);
            theta *= inv_step;
        }
        auto norm_rope = [&](const float * src, const float * nw, float * dst) -> bool {
            double ss = 0.0;
            for (size_t j = 0; j < kBonsaiTxtHd; ++j) ss += double(src[j]) * double(src[j]);
            const double inv = 1.0 / std::sqrt(ss / double(kBonsaiTxtHd) + double(kBonsaiEps));
            for (size_t j = 0; j < kBonsaiTxtHd; ++j) {
                if (!put_finite(double(src[j]) * inv * double(nw[j]), dst[j])) return false;
            }
            for (size_t i = 0; i < half; ++i) {
                const double a = dst[i], b = dst[i + half];
                if (!put_finite(a * cos_v[i] - b * sin_v[i], dst[i]) ||
                    !put_finite(a * sin_v[i] + b * cos_v[i], dst[i + half])) return false;
            }
            return true;
        };
        for (size_t qh = 0; qh < kBonsaiTxtHeads; ++qh) {
            const float * qg_h = scratch_.qg.data() + (t * kBonsaiTxtHeads + qh) * (2 * kBonsaiTxtHd);
            if (!norm_rope(qg_h, w.attn_q_norm, scratch_.q_rot.data() + (t * kBonsaiTxtHeads + qh) * kBonsaiTxtHd)) {
                return PtqStatus::nonfinite;
            }
            std::memcpy(scratch_.gate_txt.data() + (t * kBonsaiTxtHeads + qh) * kBonsaiTxtHd,
                        qg_h + kBonsaiTxtHd, kBonsaiTxtHd * sizeof(float));
        }
        for (size_t kh = 0; kh < kBonsaiTxtKv; ++kh) {
            if (!norm_rope(scratch_.k.data() + (t * kBonsaiTxtKv + kh) * kBonsaiTxtHd,
                           w.attn_k_norm,
                           scratch_.k_rot.data() + (t * kBonsaiTxtKv + kh) * kBonsaiTxtHd)) {
                return PtqStatus::nonfinite;
            }
        }
        // Write rotated K and V into position-indexed KV cache at pos0 + t
        const size_t dst_off = (pos0 + t) * kBonsaiTxtKvdim;
        if (st.kv_f32) {
            std::memcpy(st.k32.data() + dst_off, scratch_.k_rot.data() + t * kBonsaiTxtKvdim, kBonsaiTxtKvdim * sizeof(float));
            std::memcpy(st.v32.data() + dst_off, scratch_.v.data()     + t * kBonsaiTxtKvdim, kBonsaiTxtKvdim * sizeof(float));
        } else {
            for (size_t i = 0; i < kBonsaiTxtKvdim; ++i) {
                st.k16[dst_off + i] = f32_to_f16(scratch_.k_rot[t * kBonsaiTxtKvdim + i]);
                st.v16[dst_off + i] = f32_to_f16(scratch_.v[t * kBonsaiTxtKvdim + i]);
            }
        }
    }

    // 4. Parallel grouped Causal GQA: 6 Q heads share each KV head (convert KV cell once per group!)
    constexpr size_t gqa_ratio = kBonsaiTxtHeads / kBonsaiTxtKv; // 6
    const double kq_scale = 1.0 / std::sqrt(double(kBonsaiTxtHd));
    std::atomic<bool> attn_bad{false};

    pool.parallel_for([&](int tid, int nth) {
        const size_t n_tasks = kBonsaiTxtKv * nt;
        std::array<float, kBonsaiTxtHd> kbuf{}, vbuf{};
        for (size_t task = size_t(tid); task < n_tasks; task += size_t(nth)) {
            if (attn_bad.load(std::memory_order_relaxed)) return;
            const size_t t = task / kBonsaiTxtKv;
            const size_t kh = task % kBonsaiTxtKv;
            const size_t seq_len = pos0 + t + 1;

            std::array<std::array<double, kBonsaiTxtHd>, gqa_ratio> acc{};
            std::array<double, gqa_ratio> denom{};
            std::array<double, gqa_ratio> peak{};
            peak.fill(-std::numeric_limits<double>::infinity());

            for (size_t p = 0; p < seq_len; ++p) {
                const size_t kv_off = p * kBonsaiTxtKvdim + kh * kBonsaiTxtHd;
                const float * kp = nullptr;
                const float * vp = nullptr;
                if (st.kv_f32) {
                    kp = st.k32.data() + kv_off;
                    vp = st.v32.data() + kv_off;
                } else {
                    for (size_t j = 0; j < kBonsaiTxtHd; ++j) {
                        kbuf[j] = f16_to_f32(st.k16[kv_off + j]);
                        vbuf[j] = f16_to_f32(st.v16[kv_off + j]);
                    }
                    kp = kbuf.data();
                    vp = vbuf.data();
                }
                for (size_t g = 0; g < gqa_ratio; ++g) {
                    const size_t qh = kh * gqa_ratio + g;
                    const float * qp = scratch_.q_rot.data() + (t * kBonsaiTxtHeads + qh) * kBonsaiTxtHd;
                    double score = 0.0;
                    for (size_t j = 0; j < kBonsaiTxtHd; ++j) score += double(qp[j]) * double(kp[j]);
                    score *= kq_scale;
                    const double next_peak = std::max(peak[g], score);
                    const double carried = std::exp(peak[g] - next_peak);
                    const double add = std::exp(score - next_peak);
                    for (size_t j = 0; j < kBonsaiTxtHd; ++j) {
                        acc[g][j] = carried * acc[g][j] + add * double(vp[j]);
                    }
                    denom[g] = carried * denom[g] + add;
                    peak[g] = next_peak;
                }
            }
            for (size_t g = 0; g < gqa_ratio; ++g) {
                const size_t qh = kh * gqa_ratio + g;
                const size_t base = (t * kBonsaiTxtHeads + qh) * kBonsaiTxtHd;
                const float * gp = scratch_.gate_txt.data() + base;
                float * dst = scratch_.mixed.data() + base;
                const double inv_den = 1.0 / denom[g];
                for (size_t j = 0; j < kBonsaiTxtHd; ++j) {
                    if (!put_finite(acc[g][j] * inv_den * sigmoid_d(double(gp[j])), dst[j])) {
                        attn_bad.store(true, std::memory_order_relaxed);
                        return;
                    }
                }
            }
        }
    });
    if (attn_bad.load(std::memory_order_relaxed)) return PtqStatus::nonfinite;
    auto ta1 = profile_ ? Clk::now() : Clk::time_point{};
    if (profile_) prof_.text_attn_s += std::chrono::duration<double>(ta1 - tt3).count();

    // 5. Output basis transform + attn_output PTQ1_0 + residual add
    if (apply_basis_fast(shared_.basis_6144, BasisDirection::before_projection,
                         scratch_.mixed.data(), kBonsaiTxtQdim, nt, scratch_.rot_6144.data()) != BasisStatus::ok) {
        return PtqStatus::nonfinite;
    }
    auto ta2 = profile_ ? Clk::now() : Clk::time_point{};
    rc = project_ptq1_parallel(pool, w.attn_output, w.attn_output_bytes, kBonsaiD, kBonsaiTxtQdim,
                               scratch_.rot_6144.data(), nt, scratch_.attn_out.data());
    if (rc != PtqStatus::ok) return rc;
    auto ta3 = profile_ ? Clk::now() : Clk::time_point{};
    for (size_t i = 0; i < nt * kBonsaiD; ++i) {
        if (!put_finite(double(h[i]) + double(scratch_.attn_out[i]), h[i])) return PtqStatus::nonfinite;
    }
    if (profile_) {
        const auto ta4 = Clk::now();
        prof_.basis_s    += std::chrono::duration<double>(ta2 - ta1).count();
        prof_.ptq_attn_s += std::chrono::duration<double>(ta3 - ta2).count();
        prof_.rms_res_s  += std::chrono::duration<double>(ta4 - ta3).count();
    }

    // 6. Post-attention RMSNorm + shared-basis FFN
    return run_ffn_block(pool, w, nt, h);
}

PtqStatus CpuTrunk::forward_layers(WorkerPool & pool, size_t pos0, size_t nt, float * h,
                                   bool record_rollback,
                                   const std::function<void(int, const float *, size_t)> & on_layer) {
    if (pos0 != n_past_ || nt == 0 || nt > ptq_tile || pos0 + nt > n_ctx_) return PtqStatus::shape;
    for (int il = 0; il < n_cpu_layers_; ++il) {
        const auto rc = is_text_layer(il)
                            ? run_text_layer(pool, il, pos0, nt, h)
                            : run_gdn_layer(pool, il, pos0, nt, h, record_rollback);
        if (rc != PtqStatus::ok) return rc;
        if (on_layer) on_layer(il, h, nt);
    }
    n_past_ += nt;
    last_batch_ = nt;
    if (profile_) { prof_.calls += 1; prof_.tokens += nt; }
    return PtqStatus::ok;
}

bool CpuTrunk::can_rollback(size_t n_drop) const noexcept {
    if (n_drop == 0) return true;
    if (n_drop > last_batch_ || n_drop > n_past_) return false;
    const int64_t target_pos = int64_t(n_past_ - n_drop);
    for (int il = 0; il < n_cpu_layers_; ++il) {
        if (!is_text_layer(il) && !gdn_states_[il].has_pos(target_pos)) return false;
    }
    return true;
}

bool CpuTrunk::rollback(WorkerPool & pool, size_t n_drop) {
    if (!can_rollback(n_drop)) return false;
    if (n_drop == 0) return true;
    const int64_t target_pos = int64_t(n_past_ - n_drop);
    const double inv_sqrt_d = 1.0 / std::sqrt(double(kBonsaiGdnD));
    for (int il = 0; il < n_cpu_layers_; ++il) {
        if (is_text_layer(il)) continue;
        auto & st = gdn_states_[il];
        if (target_pos == 0) {
            std::fill(st.conv.begin(), st.conv.end(), 0.0f);
            std::fill(st.state.begin(), st.state.end(), 0.0f);
            st.rb_pos0 = -1;
            st.rb_nt = 0;
            continue;
        }
        if (!st.has_pos(target_pos)) return false;
        const size_t k = static_cast<size_t>(target_pos - st.rb_pos0); // 0 <= k < st.rb_nt
        std::memcpy(st.conv.data(), st.rb_conv.data() + k * GdnLayerState::kConvElems,
                    GdnLayerState::kConvElems * sizeof(float));
        const bool anchor_is_zero = (st.rb_pos0 == 0);
        const auto & w = layers_[il];
        std::atomic<bool> bad{false};
        std::atomic<size_t> next_hd{0};
        pool.parallel_for([&](int /*tid*/, int /*nth*/) {
            while (true) {
                const size_t hd = next_hd.fetch_add(1, std::memory_order_relaxed);
                if (hd >= kBonsaiGdnH || bad.load(std::memory_order_relaxed)) return;
                float * S = st.state.data() + hd * kBonsaiGdnD * kBonsaiGdnD;
                if (anchor_is_zero) {
                    std::memset(S, 0, kBonsaiGdnD * kBonsaiGdnD * sizeof(float));
                } else {
                    std::memcpy(S, st.rb_state_prev.data() + hd * kBonsaiGdnD * kBonsaiGdnD,
                                kBonsaiGdnD * kBonsaiGdnD * sizeof(float));
                }
                for (size_t t = 0; t < k; ++t) {
                    if (!gdn_head_step<false>(S, hd,
                                              st.rb_convolved.data() + t * kBonsaiGdnC,
                                              st.rb_alpha[t * kBonsaiGdnH + hd],
                                              st.rb_beta[t * kBonsaiGdnH + hd],
                                              w, inv_sqrt_d, nullptr)) {
                        bad.store(true, std::memory_order_relaxed);
                        return;
                    }
                }
            }
        });
        if (bad.load(std::memory_order_relaxed)) return false;
        st.rb_nt = k;
    }
    n_past_ = static_cast<size_t>(target_pos);
    last_batch_ -= n_drop;
    if (mtp_ready_) {
        if (n_past_ == 0) {
            std::fill(last_h_nextn_.begin(), last_h_nextn_.end(), 0.0f);
            last_h_count_ = 0;
            has_prev_h_ = false;
            mtp_n_past_ = 0;
        } else if (last_h_count_ > n_drop) {
            const size_t keep_idx = last_h_count_ - 1 - n_drop;
            std::memcpy(last_h_nextn_.data(), batch_h_nextn_.data() + keep_idx * kBonsaiD, kBonsaiD * sizeof(float));
            last_h_count_ -= n_drop;
            mtp_n_past_ = std::min(mtp_n_past_, n_past_ - 1);
        } else if (last_h_count_ == n_drop && has_prev_h_) {
            std::memcpy(last_h_nextn_.data(), prev_h_nextn_.data(), kBonsaiD * sizeof(float));
            last_h_count_ = 0;
            has_prev_h_ = false;
            mtp_n_past_ = std::min(mtp_n_past_, n_past_ - 1);
        } else {
            mtp_n_past_ = std::min(mtp_n_past_, n_past_ - 1);
        }
    }
    return true;
}

PtqStatus CpuTrunk::sync_mtp_kv(WorkerPool & pool, size_t pos0, size_t nt, const float * tile_embds) {
    if (!mtp_ready_ || !tile_embds) return PtqStatus::ok;
    const size_t new_n_past = pos0 + nt;
    if (new_n_past < 2) {
        std::memcpy(last_h_nextn_.data(), batch_h_nextn_.data(), kBonsaiD * sizeof(float));
        has_prev_h_ = false;
        return PtqStatus::ok;
    }

    const size_t start_p = (pos0 > 0 && has_prev_h_) ? (pos0 - 1) : pos0;
    const size_t end_p = new_n_past - 1;
    const size_t count = (end_p > start_p) ? (end_p - start_p) : 0;

    if (count > 0 && start_p == mtp_n_past_) {
        for (size_t i = 0; i < count; ++i) {
            const size_t p = start_p + i;
            const size_t embd_idx = (p + 1) - pos0;
            std::memcpy(mtp_e_tmp_.data() + i * kBonsaiD, tile_embds + embd_idx * kBonsaiD, kBonsaiD * sizeof(float));
            if (p + 1 == pos0) {
                std::memcpy(mtp_h_tmp_.data() + i * kBonsaiD, prev_h_nextn_.data(), kBonsaiD * sizeof(float));
            } else {
                const size_t h_idx = p - pos0;
                std::memcpy(mtp_h_tmp_.data() + i * kBonsaiD, batch_h_nextn_.data() + h_idx * kBonsaiD, kBonsaiD * sizeof(float));
            }
        }
        auto rc = rms_norm_fast(mtp_e_tmp_.data(), kBonsaiD, count, mtp_w_.enorm, kBonsaiEps, scratch_.normed.data());
        if (rc != PtqStatus::ok) return rc;
        rc = rms_norm_fast(mtp_h_tmp_.data(), kBonsaiD, count, mtp_w_.hnorm, kBonsaiEps, scratch_.rot_5120.data());
        if (rc != PtqStatus::ok) return rc;
        for (size_t i = 0; i < count; ++i) {
            std::memcpy(mtp_cat_.data() + i * (2 * kBonsaiD),           scratch_.normed.data()   + i * kBonsaiD, kBonsaiD * sizeof(float));
            std::memcpy(mtp_cat_.data() + i * (2 * kBonsaiD) + kBonsaiD, scratch_.rot_5120.data() + i * kBonsaiD, kBonsaiD * sizeof(float));
        }
        rc = project_q4_0_parallel(pool, mtp_w_.eh_proj, mtp_w_.eh_proj_bytes,
                                   kBonsaiD, 2 * kBonsaiD, mtp_cat_.data(), count, mtp_cur_.data());
        if (rc != PtqStatus::ok) return rc;
        rc = rms_norm_fast(mtp_cur_.data(), kBonsaiD, count, mtp_w_.attn_norm, kBonsaiEps, scratch_.normed.data());
        if (rc != PtqStatus::ok) return rc;
        const PtqProjTarget kv_targets[2] = {
            {mtp_w_.attn_k, mtp_w_.attn_k_bytes, kBonsaiTxtKvdim, scratch_.k.data()},
            {mtp_w_.attn_v, mtp_w_.attn_v_bytes, kBonsaiTxtKvdim, scratch_.v.data()},
        };
        rc = project_q4_0_multi_parallel(pool, kv_targets, 2, kBonsaiD, scratch_.normed.data(), count);
        if (rc != PtqStatus::ok) return rc;

        constexpr size_t half = kBonsaiRotDim / 2;
        const float inv_step = std::pow(kBonsaiFreqBase, -2.0f / float(kBonsaiRotDim));
        for (size_t t = 0; t < count; ++t) {
            std::array<float, half> cos_v{}, sin_v{};
            float theta = float(start_p + t);
            for (size_t i = 0; i < half; ++i) {
                cos_v[i] = std::cos(theta);
                sin_v[i] = std::sin(theta);
                theta *= inv_step;
            }
            for (size_t kh = 0; kh < kBonsaiTxtKv; ++kh) {
                const float * src = scratch_.k.data() + (t * kBonsaiTxtKv + kh) * kBonsaiTxtHd;
                float * dst = scratch_.k_rot.data() + (t * kBonsaiTxtKv + kh) * kBonsaiTxtHd;
                double ss = 0.0;
                for (size_t j = 0; j < kBonsaiTxtHd; ++j) ss += double(src[j]) * double(src[j]);
                const double inv = 1.0 / std::sqrt(ss / double(kBonsaiTxtHd) + double(kBonsaiEps));
                for (size_t j = 0; j < kBonsaiTxtHd; ++j) {
                    if (!put_finite(double(src[j]) * inv * double(mtp_w_.attn_k_norm[j]), dst[j])) {
                        return PtqStatus::nonfinite;
                    }
                }
                for (size_t i = 0; i < half; ++i) {
                    const double a = dst[i], b = dst[i + half];
                    if (!put_finite(a * cos_v[i] - b * sin_v[i], dst[i]) ||
                        !put_finite(a * sin_v[i] + b * cos_v[i], dst[i + half])) return PtqStatus::nonfinite;
                }
            }
            const size_t dst_off = (start_p + t) * kBonsaiTxtKvdim;
            if (mtp_kv_.kv_f32) {
                std::memcpy(mtp_kv_.k32.data() + dst_off, scratch_.k_rot.data() + t * kBonsaiTxtKvdim, kBonsaiTxtKvdim * sizeof(float));
                std::memcpy(mtp_kv_.v32.data() + dst_off, scratch_.v.data()     + t * kBonsaiTxtKvdim, kBonsaiTxtKvdim * sizeof(float));
            } else {
                for (size_t i = 0; i < kBonsaiTxtKvdim; ++i) {
                    mtp_kv_.k16[dst_off + i] = f32_to_f16(scratch_.k_rot[t * kBonsaiTxtKvdim + i]);
                    mtp_kv_.v16[dst_off + i] = f32_to_f16(scratch_.v[t * kBonsaiTxtKvdim + i]);
                }
            }
        }
        mtp_n_past_ = end_p;
    }

    std::memcpy(last_h_nextn_.data(), batch_h_nextn_.data() + (nt - 1) * kBonsaiD, kBonsaiD * sizeof(float));
    return PtqStatus::ok;
}

PtqStatus CpuTrunk::project_logits_and_sync_mtp(WorkerPool & pool, size_t pos0, size_t nt,
                                                const float * h_tile, const float * tile_embds,
                                                size_t rows_out, int32_t * out_ids, float * out_logits) {
    if (!h_tile || nt == 0 || nt > ptq_tile || rows_out > nt) return PtqStatus::shape;
    if (rows_out > 0 && !out_ids) return PtqStatus::shape;

    if (mtp_ready_) {
        if (pos0 > 0) {
            std::memcpy(prev_h_nextn_.data(), last_h_nextn_.data(), kBonsaiD * sizeof(float));
            has_prev_h_ = true;
        } else {
            has_prev_h_ = false;
        }
        auto rc = rms_norm_fast(h_tile, kBonsaiD, nt, shared_.output_norm, kBonsaiEps, batch_h_nextn_.data());
        if (rc != PtqStatus::ok) return rc;
        last_h_count_ = nt;
    }

    if (rows_out > 0) {
        const float * normed_tail = nullptr;
        if (mtp_ready_) {
            normed_tail = batch_h_nextn_.data() + (nt - rows_out) * kBonsaiD;
        } else {
            const float * tail_h = h_tile + (nt - rows_out) * kBonsaiD;
            auto rc = rms_norm_fast(tail_h, kBonsaiD, rows_out, shared_.output_norm, kBonsaiEps, scratch_.normed.data());
            if (rc != PtqStatus::ok) return rc;
            normed_tail = scratch_.normed.data();
        }
        if (apply_basis_fast(shared_.basis_5120, BasisDirection::before_projection,
                             normed_tail, kBonsaiD, rows_out, scratch_.rot_5120.data()) != BasisStatus::ok) {
            return PtqStatus::nonfinite;
        }
        float * dst = out_logits;
        if (!dst) {
            if (scratch_.logits_tmp.size() < rows_out * kBonsaiVocab) {
                scratch_.logits_tmp.resize(ptq_tile * kBonsaiVocab);
            }
            dst = scratch_.logits_tmp.data();
        }
        const auto th0 = profile_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        auto rc = project_ptq1_parallel(pool, shared_.output_weight, shared_.output_weight_bytes,
                                        kBonsaiVocab, kBonsaiD, scratch_.rot_5120.data(), rows_out, dst);
        if (rc != PtqStatus::ok) return rc;
        if (profile_) prof_.ptq_head_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - th0).count();
        for (size_t r = 0; r < rows_out; ++r) {
            const float * row = dst + r * kBonsaiVocab;
            int32_t best_id = 0;
            float best_val = row[0];
            for (size_t v = 1; v < kBonsaiVocab; ++v) {
                if (row[v] > best_val) {
                    best_val = row[v];
                    best_id = static_cast<int32_t>(v);
                }
            }
            out_ids[r] = best_id;
        }
    }

    if (mtp_ready_) {
        return sync_mtp_kv(pool, pos0, nt, tile_embds);
    }
    return PtqStatus::ok;
}

int CpuTrunk::draft_mtp(WorkerPool & pool, size_t anchor_pos, const float * anchor_embd,
                        int k, int32_t * out_tokens) {
    if (!mtp_ready_ || k <= 0 || !anchor_embd || !out_tokens) return 0;
    if (mtp_n_past_ != anchor_pos) return 0;
    const int max_steps = (max_rollback_ > 1) ? int(max_rollback_ - 1) : 0;
    const int steps = std::min(k, max_steps);
    if (steps <= 0 || anchor_pos + size_t(steps) >= n_ctx_) return 0;

    if (scratch_.logits_tmp.size() < kBonsaiVocab) {
        scratch_.logits_tmp.resize(ptq_tile * kBonsaiVocab);
    }
    std::vector<float> cur_embd(anchor_embd, anchor_embd + kBonsaiD);
    std::vector<float> cur_h = last_h_nextn_;

    constexpr size_t half = kBonsaiRotDim / 2;
    const float inv_step = std::pow(kBonsaiFreqBase, -2.0f / float(kBonsaiRotDim));
    constexpr size_t gqa_ratio = kBonsaiTxtHeads / kBonsaiTxtKv; // 6
    const double kq_scale = 1.0 / std::sqrt(double(kBonsaiTxtHd));

    for (int s = 0; s < steps; ++s) {
        const size_t pos = anchor_pos + size_t(s);
        const size_t seq_len = pos + 1;

        // 1. Mix anchor embedding + hidden state via eh_proj (unfolded Q4_0)
        if (rms_norm_fast(cur_embd.data(), kBonsaiD, 1, mtp_w_.enorm, kBonsaiEps, scratch_.normed.data()) != PtqStatus::ok) return s;
        if (rms_norm_fast(cur_h.data(),    kBonsaiD, 1, mtp_w_.hnorm, kBonsaiEps, scratch_.rot_5120.data()) != PtqStatus::ok) return s;
        std::memcpy(mtp_cat_.data(),           scratch_.normed.data(),   kBonsaiD * sizeof(float));
        std::memcpy(mtp_cat_.data() + kBonsaiD, scratch_.rot_5120.data(), kBonsaiD * sizeof(float));
        if (project_q4_0_parallel(pool, mtp_w_.eh_proj, mtp_w_.eh_proj_bytes,
                                  kBonsaiD, 2 * kBonsaiD, mtp_cat_.data(), 1, mtp_cur_.data()) != PtqStatus::ok) return s;

        // 2. Unfolded gated full-attention block 64 (Q4_0)
        if (rms_norm_fast(mtp_cur_.data(), kBonsaiD, 1, mtp_w_.attn_norm, kBonsaiEps, scratch_.normed.data()) != PtqStatus::ok) return s;
        const PtqProjTarget qkv_targets[3] = {
            {mtp_w_.attn_q, mtp_w_.attn_q_bytes, 2 * kBonsaiTxtQdim, scratch_.qg.data()},
            {mtp_w_.attn_k, mtp_w_.attn_k_bytes, kBonsaiTxtKvdim,    scratch_.k.data()},
            {mtp_w_.attn_v, mtp_w_.attn_v_bytes, kBonsaiTxtKvdim,    scratch_.v.data()},
        };
        if (project_q4_0_multi_parallel(pool, qkv_targets, 3, kBonsaiD, scratch_.normed.data(), 1) != PtqStatus::ok) return s;

        std::array<float, half> cos_v{}, sin_v{};
        float theta = float(pos);
        for (size_t i = 0; i < half; ++i) {
            cos_v[i] = std::cos(theta);
            sin_v[i] = std::sin(theta);
            theta *= inv_step;
        }
        auto norm_rope = [&](const float * src, const float * nw, float * dst) -> bool {
            double ss = 0.0;
            for (size_t j = 0; j < kBonsaiTxtHd; ++j) ss += double(src[j]) * double(src[j]);
            const double inv = 1.0 / std::sqrt(ss / double(kBonsaiTxtHd) + double(kBonsaiEps));
            for (size_t j = 0; j < kBonsaiTxtHd; ++j) {
                if (!put_finite(double(src[j]) * inv * double(nw[j]), dst[j])) return false;
            }
            for (size_t i = 0; i < half; ++i) {
                const double a = dst[i], b = dst[i + half];
                if (!put_finite(a * cos_v[i] - b * sin_v[i], dst[i]) ||
                    !put_finite(a * sin_v[i] + b * cos_v[i], dst[i + half])) return false;
            }
            return true;
        };
        for (size_t qh = 0; qh < kBonsaiTxtHeads; ++qh) {
            const float * qg_h = scratch_.qg.data() + qh * (2 * kBonsaiTxtHd);
            if (!norm_rope(qg_h, mtp_w_.attn_q_norm, scratch_.q_rot.data() + qh * kBonsaiTxtHd)) return s;
            std::memcpy(scratch_.gate_txt.data() + qh * kBonsaiTxtHd, qg_h + kBonsaiTxtHd, kBonsaiTxtHd * sizeof(float));
        }
        for (size_t kh = 0; kh < kBonsaiTxtKv; ++kh) {
            if (!norm_rope(scratch_.k.data() + kh * kBonsaiTxtHd, mtp_w_.attn_k_norm,
                           scratch_.k_rot.data() + kh * kBonsaiTxtHd)) return s;
        }
        const size_t dst_off = pos * kBonsaiTxtKvdim;
        if (mtp_kv_.kv_f32) {
            std::memcpy(mtp_kv_.k32.data() + dst_off, scratch_.k_rot.data(), kBonsaiTxtKvdim * sizeof(float));
            std::memcpy(mtp_kv_.v32.data() + dst_off, scratch_.v.data(),     kBonsaiTxtKvdim * sizeof(float));
        } else {
            for (size_t i = 0; i < kBonsaiTxtKvdim; ++i) {
                mtp_kv_.k16[dst_off + i] = f32_to_f16(scratch_.k_rot[i]);
                mtp_kv_.v16[dst_off + i] = f32_to_f16(scratch_.v[i]);
            }
        }

        std::atomic<bool> attn_bad{false};
        pool.parallel_for([&](int tid, int nth) {
            std::array<float, kBonsaiTxtHd> kbuf{}, vbuf{};
            for (size_t kh = size_t(tid); kh < kBonsaiTxtKv; kh += size_t(nth)) {
                if (attn_bad.load(std::memory_order_relaxed)) return;
                std::array<std::array<double, kBonsaiTxtHd>, gqa_ratio> acc{};
                std::array<double, gqa_ratio> denom{};
                std::array<double, gqa_ratio> peak{};
                peak.fill(-std::numeric_limits<double>::infinity());
                for (size_t p = 0; p < seq_len; ++p) {
                    const size_t kv_off = p * kBonsaiTxtKvdim + kh * kBonsaiTxtHd;
                    const float * kp = nullptr;
                    const float * vp = nullptr;
                    if (mtp_kv_.kv_f32) {
                        kp = mtp_kv_.k32.data() + kv_off;
                        vp = mtp_kv_.v32.data() + kv_off;
                    } else {
                        for (size_t j = 0; j < kBonsaiTxtHd; ++j) {
                            kbuf[j] = f16_to_f32(mtp_kv_.k16[kv_off + j]);
                            vbuf[j] = f16_to_f32(mtp_kv_.v16[kv_off + j]);
                        }
                        kp = kbuf.data();
                        vp = vbuf.data();
                    }
                    for (size_t g = 0; g < gqa_ratio; ++g) {
                        const size_t qh = kh * gqa_ratio + g;
                        const float * qp = scratch_.q_rot.data() + qh * kBonsaiTxtHd;
                        double score = 0.0;
                        for (size_t j = 0; j < kBonsaiTxtHd; ++j) score += double(qp[j]) * double(kp[j]);
                        score *= kq_scale;
                        const double next_peak = std::max(peak[g], score);
                        const double carried = std::exp(peak[g] - next_peak);
                        const double add = std::exp(score - next_peak);
                        for (size_t j = 0; j < kBonsaiTxtHd; ++j) {
                            acc[g][j] = carried * acc[g][j] + add * double(vp[j]);
                        }
                        denom[g] = carried * denom[g] + add;
                        peak[g] = next_peak;
                    }
                }
                for (size_t g = 0; g < gqa_ratio; ++g) {
                    const size_t qh = kh * gqa_ratio + g;
                    const size_t base = qh * kBonsaiTxtHd;
                    const float * gp = scratch_.gate_txt.data() + base;
                    float * dst = scratch_.mixed.data() + base;
                    const double inv_den = 1.0 / denom[g];
                    for (size_t j = 0; j < kBonsaiTxtHd; ++j) {
                        if (!put_finite(acc[g][j] * inv_den * sigmoid_d(double(gp[j])), dst[j])) {
                            attn_bad.store(true, std::memory_order_relaxed);
                            return;
                        }
                    }
                }
            }
        });
        if (attn_bad.load(std::memory_order_relaxed)) return s;

        if (project_q4_0_parallel(pool, mtp_w_.attn_output, mtp_w_.attn_output_bytes,
                                  kBonsaiD, kBonsaiTxtQdim, scratch_.mixed.data(), 1, scratch_.attn_out.data()) != PtqStatus::ok) return s;
        for (size_t i = 0; i < kBonsaiD; ++i) {
            if (!put_finite(double(mtp_cur_[i]) + double(scratch_.attn_out[i]), mtp_cur_[i])) return s;
        }

        // 3. Unfolded FFN block 64 (Q4_0)
        if (rms_norm_fast(mtp_cur_.data(), kBonsaiD, 1, mtp_w_.post_attn_norm, kBonsaiEps, scratch_.normed.data()) != PtqStatus::ok) return s;
        if (project_q4_0_swiglu_parallel(pool, mtp_w_.ffn_gate, mtp_w_.ffn_gate_bytes,
                                         mtp_w_.ffn_up, mtp_w_.ffn_up_bytes,
                                         kBonsaiFfn, kBonsaiD, scratch_.normed.data(), 1, scratch_.ffn_up.data()) != PtqStatus::ok) return s;
        if (project_q4_0_parallel(pool, mtp_w_.ffn_down, mtp_w_.ffn_down_bytes,
                                  kBonsaiD, kBonsaiFfn, scratch_.ffn_up.data(), 1, scratch_.ffn_down.data()) != PtqStatus::ok) return s;
        for (size_t i = 0; i < kBonsaiD; ++i) {
            if (!put_finite(double(mtp_cur_[i]) + double(scratch_.ffn_down[i]), mtp_cur_[i])) return s;
        }

        // 4. Shared head norm -> cur_h (next step's anchor) + forward-folded PTQ1_0 output head -> argmax
        if (rms_norm_fast(mtp_cur_.data(), kBonsaiD, 1, mtp_w_.shared_head_norm, kBonsaiEps, cur_h.data()) != PtqStatus::ok) return s;
        if (apply_basis_fast(shared_.basis_5120, BasisDirection::before_projection,
                             cur_h.data(), kBonsaiD, 1, scratch_.rot_5120.data()) != BasisStatus::ok) return s;
        if (project_ptq1_parallel(pool, shared_.output_weight, shared_.output_weight_bytes,
                                  kBonsaiVocab, kBonsaiD, scratch_.rot_5120.data(), 1, scratch_.logits_tmp.data()) != PtqStatus::ok) return s;

        int32_t best_id = 0;
        float best_val = scratch_.logits_tmp[0];
        for (size_t v = 1; v < kBonsaiVocab; ++v) {
            if (scratch_.logits_tmp[v] > best_val) {
                best_val = scratch_.logits_tmp[v];
                best_id = static_cast<int32_t>(v);
            }
        }
        out_tokens[s] = best_id;

        if (s + 1 < steps) {
            if (embed_tokens(&best_id, 1, cur_embd.data()) != PtqStatus::ok) return s + 1;
        }
    }
    return steps;
}

} // namespace wayra_bonsai
