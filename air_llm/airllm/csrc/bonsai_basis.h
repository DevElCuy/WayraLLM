#pragma once

#include <cstddef>
#include <cstdint>

namespace wayra_bonsai {

constexpr size_t basis_max_width = 65536;
enum class BasisStatus { ok, shape, extent, nonfinite };
enum class BasisDirection { before_projection, after_embedding_lookup };

// All features are in physical contiguous order. When enabled, a GDN output
// projection needs [hd,key_head,repeat] -> [hd,repeat,key_head] before signs/H.
struct FoldedBasis {
    size_t block;
    const int8_t * signs = nullptr;
    size_t sign_count = 0;
    size_t head_width = 0;
    size_t key_heads = 0;
    size_t repeats = 0;
};

// Forward matmul input: H(D(P(x))). Embedding lookup: D(H(x)), no permutation.
// Each normalized Sylvester block is independent. No matrices are materialized.
// Input and output spans must be distinct (no overlapping storage).
BasisStatus apply_basis(const FoldedBasis & spec, BasisDirection direction,
                        const float * input, size_t input_count, size_t width, size_t rows,
                        float * output, size_t output_count);

} // namespace wayra_bonsai
