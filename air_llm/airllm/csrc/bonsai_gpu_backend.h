#pragma once

// WayraLLM Level 3 GGML GPU hybrid backend + MTP block 64 drafter for Ternary Bonsai 2.5 27B.
//
// Owns its own GGML compute graphs, GPU weight placement, GPU KV/GDN state, and rollback ring.
// NEVER creates a llama.cpp context or calls llama_decode. GGML provides GPU kernels & memory only.
//
// Placement under 4 GiB VRAM (e.g. Colab T4 / RX 6400):
//  - Trunk layers [0 .. n_cpu_layers-1] stay in pageable host mmap and by default stream their
//    PTQ1_0 weights through one shared ~85 MiB GPU staging slot (with an optional strictly bounded
//    8 MiB = 2 x 4 MiB pipelined CUDA bounce ring for ~7.5 GB/s H2D while keeping the entire model
//    bank pageable with VmPin = 0 kB / VmLck = 0 kB; set WAYRA_BONSAI_STREAM_GPU=0 for CpuTrunk).
//  - Trunk layers [n_cpu_layers .. 63], output_norm, output.weight, F16 Hadamard basis (2 MiB),
//    and optional MTP block 64 (~228 MiB Q4_0) reside permanently in GPU VRAM.
//  - GPU GDN rollback uses compact GPU-resident replay inputs (and GPU-resident pos0 state_prev
//    when max_vram_mib allows, with automatic host pos0 fallback when VRAM is tight).
//  - Greedy argmax executes on GPU via ggml_argmax (transfers 4..64 B over PCIe unless full logits requested).
//  - MTP KV cache stays synchronized with trunk prefill/decode via batched KV-catchup passes.
#include "bonsai_cpu_layers.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace wayra_bonsai {

constexpr size_t kMaxGpuRollback    = 10; // up to 9 speculative draft tokens + 1 anchor on GPU
constexpr size_t kMaxGpuPrefillTile = 32; // up to 32-token GPU prefill tiles (4x fewer PCIe streaming passes)

class BonsaiGpuBackend {
public:
    BonsaiGpuBackend() = default;
    ~BonsaiGpuBackend();

    BonsaiGpuBackend(const BonsaiGpuBackend &) = delete;
    BonsaiGpuBackend & operator=(const BonsaiGpuBackend &) = delete;

    // Initializes GPU device from `plugins_dir`, probes required GGML ops via ggml_backend_supports_op,
    // enforces `max_vram_mib` both pre-flight and post-alloc, and uploads trunk layers [n_cpu_layers .. 63]
    // + output head (+ optional MTP block 64). Throws std::runtime_error on any failure.
    void init(const char * plugins_dir,
              int n_cpu_layers,
              size_t n_ctx,
              bool kv_f32,
              size_t max_rollback,
              bool use_mtp,
              size_t max_vram_mib,
              const SharedWeightViews & shared,
              const std::array<TrunkLayerViews, kBonsaiTrunk> & layers,
              const MtpWeightViews & mtp);

    bool active() const noexcept { return gpu_ != nullptr; }
    bool has_mtp() const noexcept { return mtp_ready_; }
    bool streams_host_layers() const noexcept { return stream_host_layers_; }
    bool double_buffered_stream() const noexcept { return double_buf_stream_; }
    size_t max_rollback() const noexcept { return max_rollback_; }
    size_t max_tile() const noexcept { return max_tile_; }
    size_t vram_allocated_bytes() const noexcept { return vram_bytes_; }
    const std::string & device_name() const noexcept { return dev_name_; }

    void reset();

    // Runs GPU trunk layers [n_cpu_layers .. 63] on h_host[nt, 5120], then output_norm (+ optional
    // MTP KV-catchup using `tile_embds[nt, 5120]`) + forward-folded output.weight for the last
    // `rows_out` tokens (0 <= rows_out <= nt).
    // Writes greedy argmax IDs to out_ids[rows_out] (via GPU ggml_argmax when out_logits == nullptr)
    // and optional full logits to out_logits[rows_out * VOCAB].
    void forward_and_project(size_t pos0, size_t nt, float * h_host,
                             const float * tile_embds,
                             size_t rows_out, int32_t * out_ids, float * out_logits,
                             bool record_rollback,
                             const std::function<void(int, const float *, size_t)> & on_layer = nullptr);

    // Non-destructive check whether rollback(n_drop) has all required snapshots.
    bool can_rollback(size_t n_drop) const noexcept;

    // Exact rollback of `n_drop` tokens from the latest GPU batch (restores GPU GDN snapshots
    // from host rollback ring, restores MTP anchor hidden state, and decrements KV positions).
    bool rollback(size_t n_drop);

    // Proposes `k` chained greedy draft tokens (1 <= k <= 7) using MTP block 64 on GPU,
    // anchored at `anchor_pos = n_past - 1` with synchronized MTP KV rows `0 .. anchor_pos - 1`.
    // `embed_fn(token_id, out_5120)` supplies inverse-folded embeddings from CpuTrunk.
    int draft_mtp(size_t anchor_pos, const float * anchor_embd, int k,
                  int32_t * out_tokens,
                  const std::function<bool(int32_t, float *)> & embed_fn);

private:
    struct GpuLayerTensors {
        bool is_text = false;
        ggml_tensor * attn_norm = nullptr;
        ggml_tensor * post_attn_norm = nullptr;
        ggml_tensor * ffn_gate = nullptr;
        ggml_tensor * ffn_up = nullptr;
        ggml_tensor * ffn_down = nullptr;
        // Text
        ggml_tensor * attn_q = nullptr;
        ggml_tensor * attn_k = nullptr;
        ggml_tensor * attn_v = nullptr;
        ggml_tensor * attn_output = nullptr;
        ggml_tensor * attn_q_norm = nullptr;
        ggml_tensor * attn_k_norm = nullptr;
        // GDN
        ggml_tensor * attn_qkv = nullptr;
        ggml_tensor * attn_gate = nullptr;
        ggml_tensor * ssm_out = nullptr;
        ggml_tensor * ssm_alpha = nullptr;
        ggml_tensor * ssm_beta = nullptr;
        ggml_tensor * ssm_conv1d = nullptr;
        ggml_tensor * ssm_norm = nullptr;
        ggml_tensor * ssm_a = nullptr;
        ggml_tensor * ssm_dt_bias = nullptr;
    };

    struct GpuMtpTensors {
        ggml_tensor * eh_proj = nullptr;
        ggml_tensor * enorm = nullptr;
        ggml_tensor * hnorm = nullptr;
        ggml_tensor * shared_head_norm = nullptr;
        ggml_tensor * attn_norm = nullptr;
        ggml_tensor * post_attn_norm = nullptr;
        ggml_tensor * attn_q_norm = nullptr;
        ggml_tensor * attn_k_norm = nullptr;
        ggml_tensor * attn_q = nullptr;
        ggml_tensor * attn_k = nullptr;
        ggml_tensor * attn_v = nullptr;
        ggml_tensor * attn_output = nullptr;
        ggml_tensor * ffn_gate = nullptr;
        ggml_tensor * ffn_up = nullptr;
        ggml_tensor * ffn_down = nullptr;
    };

    struct GpuTextState {
        ggml_tensor * k = nullptr; // F16/F32 [1024, n_ctx]
        ggml_tensor * v = nullptr; // F16/F32 [1024, n_ctx]
    };

    struct GpuGdnState {
        ggml_tensor * conv = nullptr;       // F32 [3, 10240] in VRAM
        ggml_tensor * state = nullptr;      // F32 [128, 128, 48, 1] in VRAM
        // GPU-staged replay rollback tensors (eliminates 720 MiB/step synchronous D2H snapshots!)
        ggml_tensor * conv_prev = nullptr;  // F32 [3, 10240] in VRAM (pre-batch pos0)
        ggml_tensor * state_prev = nullptr; // F32 [128, 128, 48, 1] in VRAM iff gpu_rb_state_
        ggml_tensor * rb_qkv = nullptr;     // F32 [ptq_tile - 1, 10240] in VRAM
        ggml_tensor * rb_q = nullptr;       // F32 [128, 16, ptq_tile - 1, 1] in VRAM
        ggml_tensor * rb_k = nullptr;       // F32 [128, 16, ptq_tile - 1, 1] in VRAM
        ggml_tensor * rb_v = nullptr;       // F32 [128, 48, ptq_tile - 1, 1] in VRAM
        ggml_tensor * rb_g = nullptr;       // F32 [1, 48, ptq_tile - 1, 1] in VRAM
        ggml_tensor * rb_b = nullptr;       // F32 [1, 48, ptq_tile - 1, 1] in VRAM
        // Host fallback for pos0 state only when max_vram_mib cannot fit 144 MiB state_prev on GPU
        std::vector<float> host_state_prev;
    };

    struct AttnWeights {
        ggml_tensor * attn_norm = nullptr;
        ggml_tensor * attn_q = nullptr;
        ggml_tensor * attn_k = nullptr;
        ggml_tensor * attn_v = nullptr;
        ggml_tensor * attn_output = nullptr;
        ggml_tensor * attn_q_norm = nullptr;
        ggml_tensor * attn_k_norm = nullptr;
    };

    void probe_gpu_ops(bool check_gdn, bool check_text, bool check_mtp);
    ggml_tensor * build_hadamard(ggml_context * ctx, ggml_tensor * x,
                                 ggml_tensor * signs, bool gdn_grouped) const;
    ggml_tensor * build_rms(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w) const;
    ggml_tensor * build_gated_attn(ggml_context * ctx, ggml_cgraph * gf,
                                   ggml_tensor * x_in, const AttnWeights & aw,
                                   GpuTextState & kv, size_t nkv, size_t nt,
                                   bool folded, bool kv_only) const;
    ggml_tensor * build_ffn(ggml_context * ctx, ggml_tensor * x,
                            ggml_tensor * post_norm, ggml_tensor * w_gate,
                            ggml_tensor * w_up, ggml_tensor * w_down, bool folded) const;
    void upload_attn_meta(size_t pos0, size_t nt, bool upload_mask = true) const;
    void upload_stream_layer(int il, bool sync_gpu) const;
    ggml_tensor * build_gdn_layer(ggml_context * ctx, ggml_cgraph * gf, int il,
                                  ggml_tensor * h_in, size_t nt, bool record_rollback);
    ggml_tensor * build_text_layer(ggml_context * ctx, ggml_cgraph * gf, int il,
                                   ggml_tensor * h_in, size_t pos0, size_t nt);
    void run_gpu_layer_chunk(int il_start, int il_end, size_t pos0, size_t nt, bool record_rollback);
    void launch_gpu_layer_async(int il, size_t pos0, size_t nt, bool record_rollback,
                                ggml_backend_event_t ev, ggml_context *& ctx_out);
    void run_gpu_head(size_t nt, size_t rows_out, int32_t * out_ids, float * out_logits);
    void sync_mtp_kv(size_t pos0, size_t nt, const float * tile_embds);

    // Strictly bounded 8 MiB (2 x 4 MiB) pipelined CUDA bounce ring for streaming pageable mmap
    // layer weights at ~7.5 GB/s without pinning the model bank (zero link-time CUDA dependency;
    // gracefully falls back to ggml_backend_tensor_set on non-CUDA backends or if disabled).
    struct BounceCopyDesc {
        void * dst = nullptr;
        const void * src = nullptr;
        size_t bytes = 0;
    };
    struct CudaBounceH2D {
        static constexpr size_t kMaxChunkBytes = 4ULL << 20; // hard ceiling 4 MiB/slot (<= 8 MiB total)
        static constexpr size_t kSlots = 2;
        using cudaError_t = int;
        using cudaStream_t = void *;
        using fn_cudaHostAlloc = cudaError_t (*)(void **, size_t, unsigned int);
        using fn_cudaFreeHost = cudaError_t (*)(void *);
        using fn_cudaMemcpyAsync = cudaError_t (*)(void *, const void *, size_t, int, cudaStream_t);
        using fn_cudaStreamCreateWithFlags = cudaError_t (*)(cudaStream_t *, unsigned int);
        using fn_cudaStreamDestroy = cudaError_t (*)(cudaStream_t);
        using fn_cudaStreamSynchronize = cudaError_t (*)(cudaStream_t);

        void * lib = nullptr;
        void * buf[kSlots] = {nullptr, nullptr};
        cudaStream_t stream[kSlots] = {nullptr, nullptr};
        size_t chunk_bytes = 4ULL << 20; // default 4 MiB/slot (8 MiB total bounded, ~7.5 GB/s H2D via DDIO)
        fn_cudaHostAlloc p_host_alloc = nullptr;
        fn_cudaFreeHost p_free_host = nullptr;
        fn_cudaMemcpyAsync p_memcpy_async = nullptr;
        fn_cudaStreamCreateWithFlags p_stream_create = nullptr;
        fn_cudaStreamDestroy p_stream_destroy = nullptr;
        fn_cudaStreamSynchronize p_stream_sync = nullptr;
        bool ready = false;

        bool init(const char * backend_name) noexcept;
        void shutdown() noexcept;
        bool upload_batch(const BounceCopyDesc * descs, size_t n_descs) const noexcept;
    } bounce_h2d_{};

    ggml_backend_t gpu_ = nullptr;
    ggml_gallocr_t galloc_ = nullptr;
    ggml_context * wctx_ = nullptr;
    ggml_backend_buffer_t wbuf_ = nullptr;
    ggml_context * sctx_ = nullptr;
    ggml_backend_buffer_t sbuf_ = nullptr;
    ggml_backend_event_t stream_ev_[2] = {nullptr, nullptr};

    std::string dev_name_;
    int n_cpu_layers_ = int(kBonsaiTrunk);
    int first_gpu_layer_ = int(kBonsaiTrunk);
    bool stream_host_layers_ = false;
    bool double_buf_stream_ = false;
    std::array<TrunkLayerViews, kBonsaiTrunk> host_layers_{};
    size_t n_ctx_ = 0;
    bool kv_f32_ = false;
    size_t max_rollback_ = 0;
    size_t max_tile_ = ptq_tile;
    bool gpu_rb_state_ = false;
    bool mtp_ready_ = false;
    bool gpu_supports_argmax_ = false;
    size_t vram_bytes_ = 0;
    size_t n_past_ = 0;
    size_t last_batch_ = 0;
    int64_t rb_pos0_ = -1;
    size_t rb_nt_ = 0;
    size_t mtp_n_past_ = 0;

    // Shared GPU weights & Hadamard basis
    ggml_tensor * w_hmat_ = nullptr;       // F16 [1024, 1024] exact +/-2^-5 normalized Sylvester Hadamard
    ggml_tensor * w_signs_5120_ = nullptr; // F32 [5120]
    ggml_tensor * w_signs_6144_ = nullptr; // F32 [6144]
    ggml_tensor * w_signs_17408_ = nullptr;// F32 [17408]
    ggml_tensor * w_output_norm_ = nullptr;// F32 [5120]
    ggml_tensor * w_output_ = nullptr;     // PTQ1_0 [5120, 248320]

    // One or two PTQ1_0 staging slots for streaming host mmap layers [0 .. n_cpu_layers_-1].
    // When double_buf_stream_ is true, slot (il & 1) overlaps H2D of layer il+1 with GPU compute of layer il.
    // GDN attention (24.06 MiB) and Text attention (21.88 MiB) alias the same backing attn_raw buffer.
    struct StreamWeightSlot {
        ggml_tensor * ffn_gate = nullptr;
        ggml_tensor * ffn_up = nullptr;
        ggml_tensor * ffn_down = nullptr;
        ggml_tensor * attn_raw = nullptr;
        ggml_tensor * attn_qkv = nullptr;
        ggml_tensor * attn_gate = nullptr;
        ggml_tensor * ssm_out = nullptr;
        ggml_tensor * attn_q = nullptr;
        ggml_tensor * attn_k = nullptr;
        ggml_tensor * attn_v = nullptr;
        ggml_tensor * attn_output = nullptr;
        size_t off_qkv = 0, off_gate = 0, off_ssm_out = 0;
        size_t off_q = 0, off_k = 0, off_v = 0, off_attn_out = 0;
    };
    std::array<StreamWeightSlot, 2> stream_w_{};

    // GPU layer weights & states (indexed by il)
    std::array<GpuLayerTensors, kBonsaiTrunk> gpu_layers_{};
    std::array<GpuGdnState, kBonsaiTrunk> gpu_gdn_{};
    std::array<GpuTextState, kBonsaiTrunk> gpu_text_{};

    // MTP block 64 weights & KV state
    GpuMtpTensors mtp_w_{};
    GpuTextState mtp_kv_{};

    // Persistent GPU I/O activation buffers (avoid per-step VRAM alloc)
    ggml_tensor * io_h_ = nullptr;         // F32 [5120, ptq_tile]
    ggml_tensor * io_h_nextn_ = nullptr;   // F32 [5120, ptq_tile]
    ggml_tensor * io_pos_ = nullptr;       // I32 [ptq_tile * 4] (MRoPE [p,p,p,0] per token)
    ggml_tensor * io_cells_ = nullptr;     // I32 [ptq_tile]
    ggml_tensor * io_mask_ = nullptr;      // F16 [n_ctx, ptq_tile]
    ggml_tensor * io_logits_ = nullptr;    // F32 [248320, ptq_tile]
    ggml_tensor * io_argmax_ = nullptr;    // I32 [ptq_tile]
    ggml_tensor * io_mtp_embd_ = nullptr;  // F32 [5120, ptq_tile]
    ggml_tensor * io_mtp_h_ = nullptr;     // F32 [5120, ptq_tile]

    // Host staging buffers for MTP hidden-state anchoring and GDN rollback snapshotting
    std::vector<float> prev_h_nextn_;      // [5120] post-norm hidden state at pos0 - 1
    std::vector<float> last_h_nextn_;      // [5120] post-norm hidden state at n_past - 1
    std::vector<float> batch_h_nextn_;     // [ptq_tile * 5120] post-norm hidden states of last batch
    size_t last_h_count_ = 0;
    bool has_prev_h_ = false;
    std::vector<float> host_mtp_e_tmp_;    // [ptq_tile * 5120] reused MTP catchup scratch
    std::vector<float> host_mtp_h_tmp_;    // [ptq_tile * 5120] reused MTP catchup scratch
    std::vector<float> host_logits_tmp_;   // lazily allocated only if !gpu_supports_argmax_

    // Opt-in microsecond phase profiler (enabled only when WAYRA_BONSAI_PROFILE=1).
    bool profile_ = false;
    struct ProfileStats {
        double h2d_stream_s = 0.0;
        uint64_t h2d_stream_bytes = 0;
        double gdn_pos0_d2h_s = 0.0;
        uint64_t gdn_pos0_d2h_bytes = 0;
        double gdn_build_s = 0.0;
        double gdn_compute_s = 0.0;
        double gdn_inter_d2h_s = 0.0;
        uint64_t gdn_inter_d2h_bytes = 0;
        double gdn_inter_memcpy_s = 0.0;
        double text_build_s = 0.0;
        double text_compute_s = 0.0;
        double head_s = 0.0;
        double mtp_sync_s = 0.0;
        double mtp_draft_s = 0.0;
        double rollback_s = 0.0;
        uint64_t forward_calls = 0;
        uint64_t forward_tokens = 0;
        uint64_t rollback_calls = 0;
        uint64_t draft_calls = 0;
    } mutable prof_{};
};

} // namespace wayra_bonsai
