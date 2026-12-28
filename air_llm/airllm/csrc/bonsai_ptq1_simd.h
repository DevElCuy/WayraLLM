#pragma once

// High-performance multi-threaded AVX2+FMA+F16C (with scalar fallback) kernels for
// WayraLLM's Level 3 native Ternary Bonsai 2.5 27B engine.
//
// Owns:
//  - Thread pool pinned to real physical cores (matching wayra_muse.cpp's real_cores)
//  - Vectorized normalized Sylvester Walsh-Hadamard butterfly (forward + inverse + GDN grouped)
//  - Multi-token packed PTQ1_0 GEMV/GEMM (reads each 28-byte ternary block once for up to 8 tokens)
//  - Exact fail-closed nonfinite binary16 scale rejection (never silently zeroes NaN scales)
//  - Direct single-row inverse-folded PTQ1_0 token embedding lookup (no whole-table unpack)
//  - Vectorized contiguous FP32 matmul (for unrotated ssm_alpha / ssm_beta projections)
#include "bonsai_basis.h"
#include "bonsai_ptq1.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace wayra_bonsai {

// Reusable low-overhead parallel-for worker pool.
// When requested_threads == 0: pins tid 0..n_phys-1 to distinct physical cores (used by default
// for DRAM-bound NT=1 GEMV and GDN recurrence) and tid n_phys..n_smt-1 to SMT siblings (woken
// ONLY when use_smt=true for ALU-bound NT>=2 PTQ1_0 GEMM, staying completely asleep otherwise).
class WorkerPool {
public:
    explicit WorkerPool(int requested_threads = 0);
    ~WorkerPool();

    WorkerPool(const WorkerPool &) = delete;
    WorkerPool & operator=(const WorkerPool &) = delete;

    int num_threads() const noexcept { return n_phys_threads_; }
    int num_smt_threads() const noexcept { return n_smt_threads_; }

    // Runs fn(tid, run_threads) across workers (calling thread participates as tid=0).
    // If use_smt=true and SMT siblings are available (and caller did not cap requested_threads),
    // activates all n_smt_threads_; otherwise activates only n_phys_threads_ physical cores.
    void parallel_for(const std::function<void(int, int)> & fn, bool use_smt = false);

private:
    void worker_loop(int tid, int cpu_id, bool is_smt);

    int n_phys_threads_ = 1;
    int n_smt_threads_ = 1;
    int run_threads_ = 1;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_phys_;
    std::condition_variable cv_smt_;
    const std::function<void(int, int)> * current_fn_ = nullptr;
    std::atomic<uint64_t> epoch_phys_{0};
    std::atomic<uint64_t> epoch_smt_{0};
    std::atomic<int> active_{0};
    std::atomic<int> sleeping_phys_{0};
    std::atomic<int> sleeping_smt_{0};
    std::atomic<bool> stop_{false};
};

// Vectorized Sylvester Walsh-Hadamard butterfly (block=1024, AVX2 accelerated when available).
// Identical mathematical contract to bonsai_basis.h::apply_basis.
// Forward: H(D(P(x))). Inverse (embedding lookup): D(H(x)).
BasisStatus apply_basis_fast(const FoldedBasis & spec, BasisDirection direction,
                             const float * input, size_t width, size_t rows,
                             float * output) noexcept;

// Multi-threaded AVX2 packed PTQ1_0 projection:
//   weights:     [out_rows, cols/128 * 28] packed PTQ1_0 bytes (read-only mmap)
//   activations: [nt, cols] token-major FP32 (already in weight's rotated basis), 1 <= nt <= ptq_tile
//   output:      [nt, out_rows] token-major FP32
// Unpacks each 28-byte block once and accumulates across all nt tokens simultaneously.
// Returns PtqStatus::nonfinite if any binary16 weight scale or output is nonfinite.
PtqStatus project_ptq1_parallel(WorkerPool & pool,
                                const uint8_t * weights, size_t weight_bytes,
                                size_t out_rows, size_t cols,
                                const float * activations, size_t nt,
                                float * output) noexcept;

// One target projection inside a fused multi-projection sharing the same rotated activations.
struct PtqProjTarget {
    const uint8_t * weights = nullptr;
    size_t weight_bytes = 0;
    size_t out_rows = 0;
    float * output = nullptr;
};

// Fused multi-target PTQ1_0 projection: quantizes activations ONCE and executes all targets
// inside ONE parallel_for barrier (e.g. GDN qkv+gate or Text q+k+v).
PtqStatus project_ptq1_multi_parallel(WorkerPool & pool,
                                      const PtqProjTarget * targets, size_t n_targets,
                                      size_t cols, const float * activations, size_t nt) noexcept;

// Fused FFN gate + up + SwiGLU: quantizes activations ONCE, computes gate & up rows in ONE
// parallel_for barrier, and writes silu(gate) * up directly to `output` in registers.
PtqStatus project_ptq1_swiglu_parallel(WorkerPool & pool,
                                       const uint8_t * w_gate, size_t gate_bytes,
                                       const uint8_t * w_up, size_t up_bytes,
                                       size_t out_rows, size_t cols,
                                       const float * activations, size_t nt,
                                       float * output) noexcept;

// Contiguous FP32 matrix projection (unrotated):
//   weights:     [out_rows, cols] row-major FP32 (GGUF ne[0]=cols, ne[1]=out_rows)
//   activations: [nt, cols] token-major FP32
//   output:      [nt, out_rows] token-major FP32
PtqStatus project_f32_parallel(WorkerPool & pool,
                               const float * weights, size_t out_rows, size_t cols,
                               const float * activations, size_t nt,
                               float * output) noexcept;

// Direct single-token inverse-folded PTQ1_0 embedding lookup:
// Reads only row `token_id` from mmap'd `token_embd.weight` [vocab, d], dequantizes its
// `d/128` PTQ1_0 blocks (fail-closed on nonfinite scale), and applies inverse Hadamard D(H(x)).
PtqStatus embed_ptq1_lookup(const uint8_t * embd_weights, size_t embd_bytes,
                            size_t vocab_size, size_t d,
                            const FoldedBasis & inv_basis,
                            const int32_t * token_ids, size_t nt,
                            float * output) noexcept;

// Fast vectorized RMSNorm: out[t, i] = x[t, i] * rsqrt(mean(x^2) + eps) * w[i]
PtqStatus rms_norm_fast(const float * x, size_t width, size_t nt,
                        const float * weights, float eps, float * out) noexcept;

// Q4_0 block layout (GGML_TYPE_Q4_0: 32 weights per 18-byte block = 2 B FP16 scale + 16 B nibbles).
constexpr size_t q4_0_weights = 32;
constexpr size_t q4_0_bytes   = 18;

// Multi-threaded AVX2 Q4_0 x Q8_0 projections for CPU-side unfolded MTP block 64.
// Exact fail-closed FP16 NaN/Inf scale rejection; supports 1 <= nt <= ptq_tile.
PtqStatus project_q4_0_parallel(WorkerPool & pool,
                                const uint8_t * weights, size_t weight_bytes,
                                size_t out_rows, size_t cols,
                                const float * activations, size_t nt,
                                float * output) noexcept;

PtqStatus project_q4_0_multi_parallel(WorkerPool & pool,
                                      const PtqProjTarget * targets, size_t n_targets,
                                      size_t cols, const float * activations, size_t nt) noexcept;

PtqStatus project_q4_0_swiglu_parallel(WorkerPool & pool,
                                       const uint8_t * w_gate, size_t gate_bytes,
                                       const uint8_t * w_up, size_t up_bytes,
                                       size_t out_rows, size_t cols,
                                       const float * activations, size_t nt,
                                       float * output) noexcept;

} // namespace wayra_bonsai
