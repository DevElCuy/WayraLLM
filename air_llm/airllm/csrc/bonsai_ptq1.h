#pragma once

// WayraLLM's scalar streaming projection for PrismML's PTQ1_0 GGUF format.
// Format reference: PrismML-Eng/llama.cpp @ 30256a29ac568755d53fc5ee2eea3facd0a780a9,
// ggml-common.h block_ptq1_0 and ggml-quants.c dequantize_row_ptq1_0 (MIT).
// Not a model runner: activations must already be in the weight's input basis.
#include <cstddef>
#include <cstdint>

namespace wayra_bonsai {

constexpr size_t ptq_weights = 128;
constexpr size_t ptq_bytes = 28;
constexpr size_t ptq_tile = 8;

enum class PtqStatus { ok, shape, extent, nonfinite };

// W[out_rows, cols] contains packed little-endian blocks in output-row order.
// X[nt, cols] and Y[out_rows, nt] are contiguous FP32 buffers. Byte/element
// counts must match exactly. Buffers must not overlap. Output is incomplete
// on error and must not be used. Each packed row is read once per input tile;
// no whole matrix or row is expanded to float. This is a correctness baseline.
PtqStatus project_ptq1(const uint8_t * weights, size_t weight_bytes, size_t out_rows,
                      size_t cols, const float * activations, size_t input_count,
                      size_t nt, float * output, size_t output_count) noexcept;

} // namespace wayra_bonsai
