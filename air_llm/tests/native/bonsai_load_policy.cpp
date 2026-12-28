// Offline GGUF-metadata and former pin-option regression. Requires local GGUF headers/lib only.
#include "wayra_llama_load_policy.h"

#include <cassert>
#include <cstdlib>
#include <regex>

int main() {
    llama_model_params params{};
    unsetenv("WAYRA_PIN_HOST_LAYERS");
    assert(!wayra_llama_load::use_pageable_host(params) && params.no_host);
    assert(setenv("WAYRA_PIN_HOST_LAYERS", "0", 1) == 0);
    assert(!wayra_llama_load::use_pageable_host(params) && params.no_host);
    for (const char * val : {"1", "malformed", "-1"}) {
        assert(setenv("WAYRA_PIN_HOST_LAYERS", val, 1) == 0);
        for (const char * ceiling : {"", "1", "6000"}) {
            assert(setenv("WAYRA_PIN_HOST_MAX_MIB", ceiling, 1) == 0);
            assert(wayra_llama_load::use_pageable_host(params));
        }
    }

    auto ctx = gguf_init_empty();
    assert(wayra_llama_load::repeat_layers(ctx) == -1); // missing architecture
    gguf_set_val_u32(ctx, "general.architecture", 64);
    assert(wayra_llama_load::repeat_layers(ctx) == -1); // wrong architecture type
    gguf_set_val_str(ctx, "general.architecture", "qwen35");
    assert(wayra_llama_load::repeat_layers(ctx) == -1); // missing block count
    gguf_set_val_str(ctx, "qwen35.block_count", "65");
    assert(wayra_llama_load::repeat_layers(ctx) == -1); // wrong block count type
    gguf_set_val_u32(ctx, "qwen35.block_count", 65);
    assert(wayra_llama_load::repeat_layers(ctx) == 65); // not all models have MTP
    gguf_set_val_u32(ctx, "qwen35.nextn_predict_layers", 1);
    assert(wayra_llama_load::repeat_layers(ctx) == 64);
    gguf_set_val_str(ctx, "qwen35.nextn_predict_layers", "1");
    assert(wayra_llama_load::repeat_layers(ctx) == -1); // wrong nextn type
    gguf_set_val_u32(ctx, "qwen35.nextn_predict_layers", 66);
    assert(wayra_llama_load::repeat_layers(ctx) == -1); // underflow avoided
    gguf_set_val_u32(ctx, "qwen35.block_count", UINT32_MAX);
    assert(wayra_llama_load::repeat_layers(ctx) == -1); // bounded regex
    gguf_free(ctx);

    const std::regex host_matrices(wayra_llama_load::host_matrix_pattern(36));
    assert(std::regex_match("blk.0.ffn_up.weight", host_matrices));
    assert(std::regex_match("blk.35.attn_qkv.weight", host_matrices));
    assert(!std::regex_match("blk.36.ffn_up.weight", host_matrices));
    assert(!std::regex_match("blk.0.attn_norm.weight", host_matrices));
}
