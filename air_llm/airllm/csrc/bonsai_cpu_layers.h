#pragma once

// WayraLLM Level 3 native CPU trunk for Ternary Bonsai 2.5 27B (Qwen3.5 hybrid GDN + full attention).
//
// Runs trunk layers [0 .. n_cpu_layers-1] directly from read-only mmap'd GGUF weights (zero host pinning),
// plus inverse-folded token embedding lookup and (when n_cpu_layers == 64) final output_norm + forward-folded
// output.weight logit projection.
//
// Memory & Rollback:
//  - Single shared scratch workspace reused across all layers (~10 MiB).
//  - Full-attention layers (il % 4 == 3): position-indexed KV cache (FP16 default or FP32 exact mode);
//    rollback is O(1) position decrement (zero copies).
//  - GDN layers (il % 4 != 3): 1 committed state per layer + bounded per-token rollback ring
//    (`max_rollback` snapshots of the latest verification batch) so rejected speculative tokens restore
//    bit-identical conv1d + DeltaNet recurrence state.
#include "bonsai_basis.h"
#include "bonsai_ptq1.h"
#include "bonsai_ptq1_simd.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace wayra_bonsai {

// Pinned Ternary Bonsai 2.5 27B architectural constants (verified against publisher directory).
constexpr size_t kBonsaiD          = 5120;
constexpr size_t kBonsaiFfn        = 17408;
constexpr size_t kBonsaiVocab      = 248320;
constexpr size_t kBonsaiTrunk      = 64;
constexpr size_t kBonsaiMtpLayer   = 64;
constexpr size_t kBonsaiTxtHeads   = 24;
constexpr size_t kBonsaiTxtKv      = 4;
constexpr size_t kBonsaiTxtHd      = 256;
constexpr size_t kBonsaiTxtQdim    = kBonsaiTxtHeads * kBonsaiTxtHd;  // 6144
constexpr size_t kBonsaiTxtKvdim   = kBonsaiTxtKv * kBonsaiTxtHd;     // 1024
constexpr size_t kBonsaiRotDim     = 64;
constexpr float  kBonsaiFreqBase   = 10000000.0f;
constexpr float  kBonsaiEps        = 1e-6f;
constexpr size_t kBonsaiGdnH       = 48;
constexpr size_t kBonsaiGdnK       = 16;
constexpr size_t kBonsaiGdnD       = 128;
constexpr size_t kBonsaiGdnVdim    = kBonsaiGdnH * kBonsaiGdnD;       // 6144
constexpr size_t kBonsaiGdnKdim    = kBonsaiGdnK * kBonsaiGdnD;       // 2048
constexpr size_t kBonsaiGdnC       = kBonsaiGdnVdim + 2 * kBonsaiGdnKdim; // 10240
constexpr size_t kBonsaiConvTaps   = 4;
constexpr size_t kBonsaiHadamard   = 1024;

inline bool is_text_layer(int il) noexcept { return (il + 1) % 4 == 0; }

// Borrowed read-only mmap weight view for one trunk layer.
struct TrunkLayerViews {
    bool is_text = false;
    const float * attn_norm = nullptr;            // [5120]
    const float * post_attn_norm = nullptr;       // [5120]
    const uint8_t * ffn_gate = nullptr;           // PTQ1_0 [17408, 5120]
    const uint8_t * ffn_up = nullptr;             // PTQ1_0 [17408, 5120]
    const uint8_t * ffn_down = nullptr;           // PTQ1_0 [5120, 17408]
    size_t ffn_gate_bytes = 0, ffn_up_bytes = 0, ffn_down_bytes = 0;

    // Text full-attention weights (is_text == true)
    const uint8_t * attn_q = nullptr;             // PTQ1_0 [12288, 5120]
    const uint8_t * attn_k = nullptr;             // PTQ1_0 [1024, 5120]
    const uint8_t * attn_v = nullptr;             // PTQ1_0 [1024, 5120]
    const uint8_t * attn_output = nullptr;        // PTQ1_0 [5120, 6144]
    size_t attn_q_bytes = 0, attn_k_bytes = 0, attn_v_bytes = 0, attn_output_bytes = 0;
    const float * attn_q_norm = nullptr;          // [256]
    const float * attn_k_norm = nullptr;          // [256]

    // GDN linear-attention weights (is_text == false)
    const uint8_t * attn_qkv = nullptr;           // PTQ1_0 [10240, 5120]
    const uint8_t * attn_gate = nullptr;          // PTQ1_0 [6144, 5120]
    const uint8_t * ssm_out = nullptr;            // PTQ1_0 [5120, 6144] (gdn_v_grouped)
    size_t attn_qkv_bytes = 0, attn_gate_bytes = 0, ssm_out_bytes = 0;
    const float * ssm_alpha = nullptr;            // F32 [48, 5120] contiguous
    const float * ssm_beta = nullptr;             // F32 [48, 5120] contiguous
    const float * ssm_conv1d = nullptr;           // F32 [10240, 4] contiguous (oldest..newest)
    const float * ssm_norm = nullptr;             // F32 [128]
    const float * ssm_a = nullptr;                // F32 [48] already nonpositive (-exp(A_log))
    const float * ssm_dt_bias = nullptr;          // F32 [48]
};

struct SharedWeightViews {
    const uint8_t * token_embd = nullptr;         // PTQ1_0 [248320, 5120] inverse-folded
    size_t token_embd_bytes = 0;
    const float * output_norm = nullptr;          // F32 [5120]
    const uint8_t * output_weight = nullptr;      // PTQ1_0 [248320, 5120] forward-folded
    size_t output_weight_bytes = 0;
    FoldedBasis basis_5120{kBonsaiHadamard, nullptr, 0, 0, 0, 0};
    FoldedBasis basis_6144{kBonsaiHadamard, nullptr, 0, 0, 0, 0};
    FoldedBasis basis_6144_gdn{kBonsaiHadamard, nullptr, 0, kBonsaiGdnD, kBonsaiGdnK, kBonsaiGdnH / kBonsaiGdnK};
    FoldedBasis basis_17408{kBonsaiHadamard, nullptr, 0, 0, 0, 0};
};

// Read-only mmap views for optional MTP block 64 (all 8 matrix weights are Q4_0, unfolded).
struct MtpWeightViews {
    bool present = false;
    const uint8_t * eh_proj = nullptr;       // Q4_0 [5120, 10240]
    size_t eh_proj_bytes = 0;
    const float * enorm = nullptr;           // F32 [5120]
    const float * hnorm = nullptr;           // F32 [5120]
    const float * shared_head_norm = nullptr;// F32 [5120]
    const float * attn_norm = nullptr;       // F32 [5120]
    const float * post_attn_norm = nullptr;  // F32 [5120]
    const float * attn_q_norm = nullptr;     // F32 [256]
    const float * attn_k_norm = nullptr;     // F32 [256]
    const uint8_t * attn_q = nullptr;        // Q4_0 [12288, 5120]
    const uint8_t * attn_k = nullptr;        // Q4_0 [1024, 5120]
    const uint8_t * attn_v = nullptr;        // Q4_0 [1024, 5120]
    const uint8_t * attn_output = nullptr;   // Q4_0 [5120, 6144]
    const uint8_t * ffn_gate = nullptr;      // Q4_0 [17408, 5120]
    const uint8_t * ffn_up = nullptr;        // Q4_0 [17408, 5120]
    const uint8_t * ffn_down = nullptr;      // Q4_0 [5120, 17408]
    size_t attn_q_bytes = 0, attn_k_bytes = 0, attn_v_bytes = 0, attn_output_bytes = 0;
    size_t ffn_gate_bytes = 0, ffn_up_bytes = 0, ffn_down_bytes = 0;
};

// Reusable scratch buffers shared across all 64 CPU trunk layers (allocated once).
struct TrunkScratch {
    std::vector<float> normed;       // [ptq_tile * 5120]
    std::vector<float> rot_5120;     // [ptq_tile * 5120]
    std::vector<float> rot_6144;     // [ptq_tile * 6144]
    std::vector<float> rot_17408;    // [ptq_tile * 17408]
    std::vector<float> qg;           // [ptq_tile * 12288]
    std::vector<float> k;            // [ptq_tile * 1024]
    std::vector<float> v;            // [ptq_tile * 1024]
    std::vector<float> q_rot;        // [ptq_tile * 6144]
    std::vector<float> gate_txt;     // [ptq_tile * 6144]
    std::vector<float> k_rot;        // [ptq_tile * 1024]
    std::vector<float> qkv_gdn;      // [ptq_tile * 10240]
    std::vector<float> convolved;    // [ptq_tile * 10240]
    std::vector<float> z_gdn;        // [ptq_tile * 6144]
    std::vector<float> alpha_gdn;    // [ptq_tile * 48]
    std::vector<float> beta_gdn;     // [ptq_tile * 48]
    std::vector<float> mixed;        // [ptq_tile * 6144]
    std::vector<float> attn_out;     // [ptq_tile * 5120]
    std::vector<float> ffn_gate;     // [ptq_tile * 17408]
    std::vector<float> ffn_up;       // [ptq_tile * 17408]
    std::vector<float> ffn_down;     // [ptq_tile * 5120]
    std::vector<float> logits_tmp;   // lazily allocated [ptq_tile * 248320] for CPU head

    void allocate();
};

// Persistent per-layer state for one CPU GDN layer with compact replay rollback.
// Saves ONE pre-batch DeltaNet state snapshot (`rb_state_prev`, 3 MiB/layer instead of 27 MiB/layer!)
// plus tiny per-token conv snapshots and normalized replay inputs (qkv/alpha/beta, ~41 KiB/tok).
// Partial batch rollback restores `rb_state_prev` and replays accepted tokens in L2 (< 3 ms, bit-exact).
struct GdnLayerState {
    static constexpr size_t kConvElems  = (kBonsaiConvTaps - 1) * kBonsaiGdnC;         // 30,720
    static constexpr size_t kStateElems = kBonsaiGdnH * kBonsaiGdnD * kBonsaiGdnD;     // 786,432

    std::vector<float> conv;   // [3 * 10240] oldest..newest
    std::vector<float> state;  // [48 * 128 * 128]

    size_t max_rb = 0;
    int64_t rb_pos0 = -1;            // position of rb_state_prev (and rb_conv[0])
    size_t rb_nt = 0;                // valid batch span [rb_pos0 .. rb_pos0 + rb_nt]
    std::vector<float> rb_state_prev;// [kStateElems] snapshot at rb_pos0 (only 1 per layer!)
    std::vector<float> rb_conv;      // [(max_rb + 1) * kConvElems] conv at rb_pos0 + 0..rb_nt
    std::vector<float> rb_convolved; // [max_rb * kBonsaiGdnC] normalized qkv for replay t=0..rb_nt-2
    std::vector<float> rb_alpha;     // [max_rb * kBonsaiGdnH]
    std::vector<float> rb_beta;      // [max_rb * kBonsaiGdnH]

    void init(size_t max_rollback);
    void reset();
    bool has_pos(int64_t target_pos) const noexcept;
};

// Persistent KV cache for one CPU full-attention layer (FP16 default or FP32 exact).
struct TextLayerState {
    bool kv_f32 = false;
    size_t n_ctx = 0;
    std::vector<uint16_t> k16, v16; // [n_ctx * 1024] when !kv_f32
    std::vector<float>    k32, v32; // [n_ctx * 1024] when kv_f32

    void init(size_t ctx_len, bool use_f32);
    void reset();
};

class CpuTrunk {
public:
    CpuTrunk() = default;
    ~CpuTrunk();

    void init(int n_cpu_layers, size_t n_ctx, bool kv_f32, size_t max_rollback,
              const SharedWeightViews & shared,
              const std::array<TrunkLayerViews, kBonsaiTrunk> & layers,
              const MtpWeightViews & mtp = MtpWeightViews{},
              bool use_mtp = false);

    void reset();

    int n_cpu_layers() const noexcept { return n_cpu_layers_; }
    bool has_mtp() const noexcept { return mtp_ready_; }
    size_t n_ctx() const noexcept { return n_ctx_; }
    size_t n_past() const noexcept { return n_past_; }
    size_t max_rollback() const noexcept { return max_rollback_; }
    size_t last_batch_tokens() const noexcept { return last_batch_; }

    // Embed `nt` token IDs directly from mmap'd inverse-folded PTQ1_0 table into h[nt, 5120].
    PtqStatus embed_tokens(const int32_t * tokens, size_t nt, float * h_out) const noexcept;

    // Run CPU layers [0 .. n_cpu_layers-1] in-place on h[nt, 5120] starting at position `pos0`.
    // Must satisfy `pos0 == n_past_` and `1 <= nt <= ptq_tile`.
    // If `record_rollback` is true and `max_rollback_ > 0`, saves per-token GDN snapshots for
    // exact rollback of up to `min(nt, max_rollback_)` trailing tokens of this batch.
    // Optional `on_layer(il, h, nt)` fires after each layer completes (for Protocol §3 probes).
    PtqStatus forward_layers(WorkerPool & pool, size_t pos0, size_t nt, float * h,
                             bool record_rollback,
                             const std::function<void(int, const float *, size_t)> & on_layer = nullptr);

    // Non-destructive check whether rollback(n_drop) has all required snapshots.
    bool can_rollback(size_t n_drop) const noexcept;

    // Exact bit-identical rollback of `n_drop` tokens from the latest batch (0 <= n_drop <= last_batch_).
    // Returns false if `n_drop > last_batch_` or if required GDN snapshot was not recorded.
    bool rollback(WorkerPool & pool, size_t n_drop);

    // CPU final output_norm + forward-folded output.weight projection + optional CPU MTP KV-catchup.
    // Runs on tile [pos0 .. pos0+nt-1], projecting the last `rows_out` rows (0 <= rows_out <= nt).
    PtqStatus project_logits_and_sync_mtp(WorkerPool & pool, size_t pos0, size_t nt,
                                          const float * h_tile, const float * tile_embds,
                                          size_t rows_out, int32_t * out_ids, float * out_logits);

    // Proposes `k` chained greedy draft tokens (1 <= k < ptq_tile) using CPU MTP block 64 (Q4_0)
    // anchored at `anchor_pos = n_past - 1` with synchronized MTP KV rows `0 .. anchor_pos - 1`.
    int draft_mtp(WorkerPool & pool, size_t anchor_pos, const float * anchor_embd,
                  int k, int32_t * out_tokens);

private:
    PtqStatus run_ffn_block(WorkerPool & pool, const TrunkLayerViews & w, size_t nt, float * h);
    PtqStatus run_gdn_layer(WorkerPool & pool, int il, size_t pos0, size_t nt,
                            float * h, bool record_rollback);
    PtqStatus run_text_layer(WorkerPool & pool, int il, size_t pos0, size_t nt, float * h);
    PtqStatus sync_mtp_kv(WorkerPool & pool, size_t pos0, size_t nt, const float * tile_embds);

    int n_cpu_layers_ = 0;
    size_t n_ctx_ = 0;
    bool kv_f32_ = false;
    size_t max_rollback_ = 0;
    size_t n_past_ = 0;
    size_t last_batch_ = 0;

    SharedWeightViews shared_{};
    std::array<TrunkLayerViews, kBonsaiTrunk> layers_{};
    TrunkScratch scratch_{};
    std::vector<GdnLayerState> gdn_states_;   // indexed by il (allocated only for GDN layers < n_cpu_layers_)
    std::vector<TextLayerState> text_states_; // indexed by il (allocated only for Text layers < n_cpu_layers_)

    // Optional CPU-side MTP block 64 drafter state (active only in pure-CPU mode when use_mtp=true)
    MtpWeightViews mtp_w_{};
    bool mtp_ready_ = false;
    TextLayerState mtp_kv_{};
    size_t mtp_n_past_ = 0;
    std::vector<float> prev_h_nextn_;      // [5120] post-norm hidden state at pos0 - 1
    std::vector<float> last_h_nextn_;      // [5120] post-norm hidden state at n_past - 1
    std::vector<float> batch_h_nextn_;     // [ptq_tile * 5120]
    std::vector<float> mtp_e_tmp_;         // [ptq_tile * 5120]
    std::vector<float> mtp_h_tmp_;         // [ptq_tile * 5120]
    std::vector<float> mtp_cat_;           // [ptq_tile * 10240]
    std::vector<float> mtp_cur_;           // [ptq_tile * 5120]
    size_t last_h_count_ = 0;
    bool has_prev_h_ = false;

    bool profile_ = false;
    struct CpuProfileStats {
        double ptq_ffn_gu_s = 0.0;
        double ptq_ffn_down_s = 0.0;
        double ptq_attn_s = 0.0;
        double ptq_head_s = 0.0;
        double f32_ab_s = 0.0;
        double basis_s = 0.0;
        double gdn_conv_s = 0.0;
        double gdn_rec_s = 0.0;
        double text_attn_s = 0.0;
        double rms_res_s = 0.0;
        uint64_t calls = 0;
        uint64_t tokens = 0;
    } mutable prof_{};
};

} // namespace wayra_bonsai
