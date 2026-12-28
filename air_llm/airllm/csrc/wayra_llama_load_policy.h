#pragma once

#include "gguf.h"
#include "llama.h"

#include <cstdlib>
#include <memory>
#include <string>

namespace wayra_llama_load {

// The runtime cannot account for all pinned allocations before load. Reject
// former experimental requests instead of treating file size as a RAM bound.
inline const char * use_pageable_host(llama_model_params & params) {
    const char * pin = std::getenv("WAYRA_PIN_HOST_LAYERS");
    if (pin && pin[0] != '\0' && std::string(pin) != "0") {
        return "WAYRA_PIN_HOST_LAYERS is no longer supported; unset it to use pageable mmap";
    }
    params.no_host = true;
    return nullptr;
}

inline int32_t repeat_layers(const gguf_context * gctx) {
    if (!gctx) {
        return -1;
    }
    const int64_t k_arch = gguf_find_key(gctx, "general.architecture");
    if (k_arch < 0 || gguf_get_kv_type(gctx, k_arch) != GGUF_TYPE_STRING) {
        return -1;
    }
    const std::string arch = gguf_get_val_str(gctx, k_arch);
    if (arch.empty()) {
        return -1;
    }
    const int64_t k_blk = gguf_find_key(gctx, (arch + ".block_count").c_str());
    const int64_t k_nextn = gguf_find_key(gctx, (arch + ".nextn_predict_layers").c_str());
    if (k_blk < 0 || gguf_get_kv_type(gctx, k_blk) != GGUF_TYPE_UINT32 ||
        (k_nextn >= 0 && gguf_get_kv_type(gctx, k_nextn) != GGUF_TYPE_UINT32)) {
        return -1;
    }
    const uint32_t total = gguf_get_val_u32(gctx, k_blk);
    const uint32_t nextn = k_nextn < 0 ? 0 : gguf_get_val_u32(gctx, k_nextn);
    // Cap the generated layer-name regex as well as preventing overflow.
    if (total > 4096 || nextn >= total) {
        return -1;
    }
    return static_cast<int32_t>(total - nextn);
}

inline int32_t peek_repeat_layers(const char * path) {
    const gguf_init_params opts = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
    const std::unique_ptr<gguf_context, decltype(&gguf_free)> parsed(gguf_init_from_file(path, opts), gguf_free);
    return repeat_layers(parsed.get());
}

// The caller has validated block_count and selected 0 < n_host <= 4096.
inline std::string host_matrix_pattern(int32_t n_host) {
    std::string pattern = "^blk\\.(";
    for (int32_t i = 0; i < n_host; ++i) {
        if (i > 0) pattern += '|';
        pattern += std::to_string(i);
    }
    return pattern + ")\\.(ffn_gate|ffn_up|ffn_down|ffn_gate_up|attn_qkv|attn_gate|ssm_in|ssm_out|attn_q|attn_k|attn_v|attn_output)\\.weight$";
}

} // namespace wayra_llama_load
