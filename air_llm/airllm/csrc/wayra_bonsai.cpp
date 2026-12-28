// WayraLLM Level 3 Native Ternary Bonsai 2.5 27B Engine (`libwayra_bonsai.so`).
//
// Architecture (WAYRALLM_MODEL_PROTOCOL.md §1 Level 3):
//  - Zero llama.cpp execution: NEVER creates a llama_context or calls llama_decode.
//  - Reads GGUF directly via mmap (PROT_READ, MAP_SHARED; zero mlock, zero host pinning)
//    with fail-closed validation of architecture, prism.hadamard metadata, explicit sign tables,
//    tensor dtypes/shapes/byte bounds, and nonpositive ssm_a decay parameters.
//  - Trunk layers [0 .. cpu_layers-1] stay in read-only pageable mmap and stream through a single
//    ~107 MiB GPU staging slot when GPU is active (or execute on CpuTrunk with AVX2/AVX-512 when
//    CPU-only or WAYRA_BONSAI_STREAM_GPU=0).
//  - Trunk layers [cpu_layers .. 63], output head, and optional MTP block 64 stay GPU-resident on
//    WayraLLM-owned GGML GPU graphs (BonsaiGpuBackend) within a strict VRAM budget.
//  - Links libllama ONLY for vocab-only GGUF tokenization (`vocab_only = true`).
#include "wayra_bonsai.h"

#include "bonsai_cpu_layers.h"
#ifndef WAYRA_BONSAI_CPU_ONLY
#include "bonsai_gpu_backend.h"
#endif
#include "bonsai_ptq1_simd.h"

#include "ggml.h"
#include "gguf.h"
#include "llama.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unordered_set>
#include <unistd.h>
#include <vector>

namespace wayra_bonsai {
namespace {

constexpr int32_t kWbnInterfaceVersion = 1;
constexpr size_t  kMaxCpuRollback = ptq_tile; // 8-token exact rollback on CPU trunk
constexpr int     kGgmlTypePtq1_0 = int(GGML_TYPE_PTQ1_0); // PrismML GGML_TYPE_PTQ1_0

using Clock = std::chrono::steady_clock;
double elapsed_s(Clock::time_point t0) noexcept {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

[[noreturn]] void wbn_fail(const std::string & msg) {
    throw std::runtime_error("wayra_bonsai: " + msg);
}

// Fail-closed reader and validator for a verified Ternary Bonsai 2.5 27B GGUF file.
// Uses read-only pageable mmap (never mlock / cudaHostRegister).
struct BonsaiGgufFile {
    gguf_context * g = nullptr;
    ggml_context * meta = nullptr;
    uint8_t * base = nullptr;
    size_t file_size = 0;
    size_t data_offset = 0;
    int fd = -1;

    std::vector<int8_t> signs_5120;
    std::vector<int8_t> signs_6144;
    std::vector<int8_t> signs_17408;

    SharedWeightViews shared{};
    std::array<TrunkLayerViews, kBonsaiTrunk> layers{};
    MtpWeightViews mtp{};

    BonsaiGgufFile() = default;
    ~BonsaiGgufFile() {
        if (base && base != MAP_FAILED) munmap(base, file_size);
        if (fd >= 0) close(fd);
        if (g) gguf_free(g);
        if (meta) ggml_free(meta);
    }

    BonsaiGgufFile(const BonsaiGgufFile &) = delete;
    BonsaiGgufFile & operator=(const BonsaiGgufFile &) = delete;

    void open_and_validate(const char * path) {
        if (!path || !path[0]) wbn_fail("empty model path");

        gguf_init_params params{true, &meta};
        g = gguf_init_from_file(path, params);
        if (!g) wbn_fail(std::string("failed to parse GGUF header: ") + path);

        fd = ::open(path, O_RDONLY);
        if (fd < 0) wbn_fail(std::string("failed to open GGUF file: ") + path);
        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size <= 0) wbn_fail(std::string("failed to stat GGUF file: ") + path);
        file_size = static_cast<size_t>(st.st_size);
        data_offset = gguf_get_data_offset(g);
        if (data_offset >= file_size) wbn_fail("GGUF data offset exceeds file size");

        void * mapped = ::mmap(nullptr, file_size, PROT_READ, MAP_SHARED, fd, 0);
        if (mapped == MAP_FAILED) wbn_fail("mmap failed for GGUF file");
        base = static_cast<uint8_t *>(mapped);

        validate_file_boundaries();
        validate_metadata();
        bind_tensors();
    }

    // Supply-chain boundary check: verify every GGUF tensor lies inside file_size and reject
    // unreferenced trailing payload bytes beyond alignment padding after the final tensor.
    void validate_file_boundaries() const {
        const int64_t n_tensors = gguf_get_n_tensors(g);
        if (n_tensors <= 0) wbn_fail("GGUF contains no tensors");
        const size_t align = std::max<size_t>(1, gguf_get_alignment(g));
        size_t max_end = data_offset;
        for (int64_t i = 0; i < n_tensors; ++i) {
            const size_t rel_off = gguf_get_tensor_offset(g, i);
            const size_t nbytes = gguf_get_tensor_size(g, i);
            if (rel_off > file_size - data_offset) wbn_fail("GGUF tensor offset exceeds file size");
            const size_t abs_off = data_offset + rel_off;
            if (nbytes == 0 || nbytes > file_size - abs_off) wbn_fail("GGUF tensor extent exceeds file size");
            const size_t end = abs_off + nbytes;
            if (end > max_end) max_end = end;
        }
        const size_t rem = max_end % align;
        const size_t pad = rem ? (align - rem) : 0;
        const size_t aligned_end = (pad <= file_size - max_end) ? (max_end + pad) : file_size;
        if (file_size > aligned_end) {
            wbn_fail("GGUF has " + std::to_string(file_size - aligned_end) +
                     " unreferenced trailing bytes after last tensor boundary (rejected fail-closed)");
        }
    }

    int64_t require_key(const char * key) const {
        const int64_t id = gguf_find_key(g, key);
        if (id < 0) wbn_fail(std::string("missing required GGUF metadata key: ") + key);
        return id;
    }

    std::string get_str(const char * key) const {
        const int64_t id = require_key(key);
        if (gguf_get_kv_type(g, id) != GGUF_TYPE_STRING) {
            wbn_fail(std::string("expected STRING metadata for ") + key);
        }
        return std::string(gguf_get_val_str(g, id));
    }

    int64_t get_int(const char * key) const {
        const int64_t id = require_key(key);
        switch (gguf_get_kv_type(g, id)) {
            case GGUF_TYPE_UINT32: return static_cast<int64_t>(gguf_get_val_u32(g, id));
            case GGUF_TYPE_INT32:  return static_cast<int64_t>(gguf_get_val_i32(g, id));
            case GGUF_TYPE_UINT64: return static_cast<int64_t>(gguf_get_val_u64(g, id));
            case GGUF_TYPE_INT64:  return gguf_get_val_i64(g, id);
            default: wbn_fail(std::string("expected integer metadata for ") + key);
        }
    }

    bool get_bool_opt(const char * key, bool fallback) const {
        const int64_t id = gguf_find_key(g, key);
        if (id < 0) return fallback;
        if (gguf_get_kv_type(g, id) != GGUF_TYPE_BOOL) {
            wbn_fail(std::string("expected BOOL metadata for ") + key);
        }
        return gguf_get_val_bool(g, id);
    }

    void validate_metadata() {
        const std::string arch = get_str("general.architecture");
        if (arch != "qwen35") wbn_fail("expected general.architecture=qwen35, got " + arch);

        if (get_int("qwen35.embedding_length") != int64_t(kBonsaiD)) wbn_fail("unexpected embedding_length");
        if (get_int("qwen35.feed_forward_length") != int64_t(kBonsaiFfn)) wbn_fail("unexpected feed_forward_length");
        if (get_int("qwen35.block_count") < int64_t(kBonsaiTrunk)) wbn_fail("unexpected block_count (< 64)");
        if (get_int("qwen35.attention.head_count") != int64_t(kBonsaiTxtHeads)) wbn_fail("unexpected head_count");
        if (get_int("qwen35.attention.head_count_kv") != int64_t(kBonsaiTxtKv)) wbn_fail("unexpected head_count_kv");
        if (get_int("qwen35.attention.key_length") != int64_t(kBonsaiTxtHd)) wbn_fail("unexpected key_length");
        if (get_int("qwen35.attention.value_length") != int64_t(kBonsaiTxtHd)) wbn_fail("unexpected value_length");
        if (get_int("qwen35.full_attention_interval") != 4) wbn_fail("unexpected full_attention_interval");
        if (get_int("qwen35.ssm.conv_kernel") != int64_t(kBonsaiConvTaps)) wbn_fail("unexpected ssm.conv_kernel");
        if (get_int("qwen35.ssm.state_size") != int64_t(kBonsaiGdnD)) wbn_fail("unexpected ssm.state_size");
        if (get_int("qwen35.ssm.group_count") != int64_t(kBonsaiGdnK)) wbn_fail("unexpected ssm.group_count");
        if (get_int("qwen35.ssm.time_step_rank") != int64_t(kBonsaiGdnH)) wbn_fail("unexpected ssm.time_step_rank");
        if (get_int("qwen35.ssm.inner_size") != int64_t(kBonsaiGdnVdim)) wbn_fail("unexpected ssm.inner_size");
        if (get_int("qwen35.rope.dimension_count") != int64_t(kBonsaiRotDim)) wbn_fail("unexpected rope.dimension_count");

        // Validate prism.hadamard folding contract
        if (get_int("prism.hadamard.version") != 1) wbn_fail("expected prism.hadamard.version=1");
        if (get_bool_opt("prism.hadamard.tied_output", false)) wbn_fail("tied_output is unsupported");
        if (get_int("prism.hadamard.block_size") != int64_t(kBonsaiHadamard)) wbn_fail("unexpected hadamard block_size");
        if (get_str("prism.hadamard.transform") != "normalized-sylvester-walsh-hadamard") {
            wbn_fail("unexpected prism.hadamard.transform");
        }
        if (get_str("prism.hadamard.axis") != "input-last-dimension") {
            wbn_fail("unexpected prism.hadamard.axis");
        }
        if (get_str("prism.hadamard.sign_mode") != "explicit") {
            wbn_fail("expected prism.hadamard.sign_mode=explicit");
        }
        if (!get_bool_opt("prism.hadamard.gdn_v_grouped", false)) {
            wbn_fail("expected prism.hadamard.gdn_v_grouped=true");
        }

        // Load explicit sign tables (5120, 6144, 17408)
        const int64_t sw_id = require_key("prism.hadamard.sign_widths");
        const int64_t sv_id = require_key("prism.hadamard.sign_values");
        if (gguf_get_kv_type(g, sw_id) != GGUF_TYPE_ARRAY || gguf_get_arr_type(g, sw_id) != GGUF_TYPE_INT32) {
            wbn_fail("prism.hadamard.sign_widths must be INT32 array");
        }
        if (gguf_get_kv_type(g, sv_id) != GGUF_TYPE_ARRAY || gguf_get_arr_type(g, sv_id) != GGUF_TYPE_INT32) {
            wbn_fail("prism.hadamard.sign_values must be INT32 array");
        }
        const size_t n_widths = gguf_get_arr_n(g, sw_id);
        const size_t n_values = gguf_get_arr_n(g, sv_id);
        const auto * widths = static_cast<const int32_t *>(gguf_get_arr_data(g, sw_id));
        const auto * values = static_cast<const int32_t *>(gguf_get_arr_data(g, sv_id));

        size_t off = 0;
        for (size_t i = 0; i < n_widths; ++i) {
            const int32_t w = widths[i];
            if (w <= 0 || size_t(w) % kBonsaiHadamard != 0 || size_t(w) > n_values - off) {
                wbn_fail("invalid prism.hadamard sign width or length");
            }
            std::vector<int8_t> table(static_cast<size_t>(w));
            for (int32_t j = 0; j < w; ++j) {
                const int32_t s = values[off + size_t(j)];
                if (s != 1 && s != -1) wbn_fail("prism.hadamard sign value must be +/-1");
                table[size_t(j)] = static_cast<int8_t>(s);
            }
            off += static_cast<size_t>(w);
            if (w == int32_t(kBonsaiD))          signs_5120  = std::move(table);
            else if (w == int32_t(kBonsaiTxtQdim)) signs_6144 = std::move(table);
            else if (w == int32_t(kBonsaiFfn))   signs_17408 = std::move(table);
        }
        if (off != n_values) wbn_fail("prism.hadamard.sign_values trailing bytes mismatch");
        if (signs_5120.size() != kBonsaiD || signs_6144.size() != kBonsaiTxtQdim || signs_17408.size() != kBonsaiFfn) {
            wbn_fail("missing required sign tables for widths 5120, 6144, 17408");
        }

        // Verify token_embd.weight is declared inverse-folded and output.weight forward-folded
        const int64_t inv_id = require_key("prism.hadamard.inverse_weight_names");
        const int64_t fwd_id = require_key("prism.hadamard.weight_names");
        if (gguf_get_kv_type(g, inv_id) != GGUF_TYPE_ARRAY || gguf_get_arr_type(g, inv_id) != GGUF_TYPE_STRING ||
            gguf_get_kv_type(g, fwd_id) != GGUF_TYPE_ARRAY || gguf_get_arr_type(g, fwd_id) != GGUF_TYPE_STRING) {
            wbn_fail("prism.hadamard weight name lists must be STRING arrays");
        }
        bool has_inv_embd = false;
        for (size_t i = 0; i < gguf_get_arr_n(g, inv_id); ++i) {
            if (std::string(gguf_get_arr_str(g, inv_id, i)) == "token_embd.weight") has_inv_embd = true;
        }
        if (!has_inv_embd) wbn_fail("token_embd.weight missing from prism.hadamard.inverse_weight_names");
        bool has_fwd_out = false;
        for (size_t i = 0; i < gguf_get_arr_n(g, fwd_id); ++i) {
            if (std::string(gguf_get_arr_str(g, fwd_id, i)) == "output.weight") has_fwd_out = true;
        }
        if (!has_fwd_out) wbn_fail("output.weight missing from prism.hadamard.weight_names");
    }

    const uint8_t * require_tensor(const std::string & name, int want_type,
                                   int64_t ne0, int64_t ne1, size_t * out_bytes = nullptr) const {
        const int64_t tid = gguf_find_tensor(g, name.c_str());
        if (tid < 0) wbn_fail("missing tensor: " + name);
        const int ttype = static_cast<int>(gguf_get_tensor_type(g, tid));
        if (ttype != want_type) {
            wbn_fail("tensor " + name + " dtype mismatch: got " + std::to_string(ttype) +
                     " expected " + std::to_string(want_type));
        }
        const int64_t * ne = gguf_get_tensor_ne(g, tid);
        if (ne[0] != ne0 || ne[1] != ne1 || ne[2] != 1 || ne[3] != 1) {
            wbn_fail("tensor " + name + " shape mismatch: got [" + std::to_string(ne[0]) + "," +
                     std::to_string(ne[1]) + "] expected [" + std::to_string(ne0) + "," + std::to_string(ne1) + "]");
        }
        const size_t rel_off = gguf_get_tensor_offset(g, tid);
        const size_t nbytes = gguf_get_tensor_size(g, tid);
        if (rel_off > file_size - data_offset) wbn_fail("tensor offset out of bounds: " + name);
        const size_t abs_off = data_offset + rel_off;
        if (nbytes == 0 || nbytes > file_size - abs_off) wbn_fail("tensor extent out of bounds: " + name);
        if (want_type == kGgmlTypePtq1_0) {
            if (ne0 <= 0 || size_t(ne0) % ptq_weights != 0) wbn_fail("PTQ1_0 ne0 not multiple of 128 for " + name);
            const size_t expected = (size_t(ne0) / ptq_weights) * ptq_bytes * size_t(ne1);
            if (nbytes != expected) wbn_fail("PTQ1_0 byte count mismatch for " + name);
        } else if (want_type == GGML_TYPE_Q4_0) {
            if (ne0 <= 0 || size_t(ne0) % 32 != 0) wbn_fail("Q4_0 ne0 not multiple of 32 for " + name);
            const size_t expected = (size_t(ne0) / 32) * 18 * size_t(ne1);
            if (nbytes != expected) wbn_fail("Q4_0 byte count mismatch for " + name);
        } else if (want_type == GGML_TYPE_F32) {
            const size_t expected = size_t(ne0) * size_t(ne1) * sizeof(float);
            if (nbytes != expected) wbn_fail("F32 byte count mismatch for " + name);
        }
        if (out_bytes) *out_bytes = nbytes;
        return base + abs_off;
    }

    const float * require_f32_finite(const std::string & name, int64_t ne0, int64_t ne1 = 1,
                                     bool require_nonpositive = false) const {
        const auto * p = reinterpret_cast<const float *>(require_tensor(name, GGML_TYPE_F32, ne0, ne1));
        const size_t count = static_cast<size_t>(ne0) * static_cast<size_t>(ne1);
        for (size_t i = 0; i < count; ++i) {
            if (!std::isfinite(p[i])) wbn_fail("nonfinite F32 value in " + name);
            if (require_nonpositive && p[i] > 0.0f) wbn_fail("positive decay value in " + name);
        }
        return p;
    }

    void bind_tensors() {
        shared.basis_5120     = FoldedBasis{kBonsaiHadamard, signs_5120.data(),  signs_5120.size(),  0, 0, 0};
        shared.basis_6144     = FoldedBasis{kBonsaiHadamard, signs_6144.data(),  signs_6144.size(),  0, 0, 0};
        shared.basis_6144_gdn = FoldedBasis{kBonsaiHadamard, signs_6144.data(),  signs_6144.size(),
                                            kBonsaiGdnD, kBonsaiGdnK, kBonsaiGdnH / kBonsaiGdnK};
        shared.basis_17408    = FoldedBasis{kBonsaiHadamard, signs_17408.data(), signs_17408.size(), 0, 0, 0};

        shared.token_embd    = require_tensor("token_embd.weight", kGgmlTypePtq1_0, kBonsaiD, kBonsaiVocab, &shared.token_embd_bytes);
        shared.output_norm   = require_f32_finite("output_norm.weight", kBonsaiD);
        shared.output_weight = require_tensor("output.weight", kGgmlTypePtq1_0, kBonsaiD, kBonsaiVocab, &shared.output_weight_bytes);

        for (int il = 0; il < int(kBonsaiTrunk); ++il) {
            const std::string p = "blk." + std::to_string(il) + ".";
            auto & lv = layers[il];
            lv.is_text = is_text_layer(il);
            lv.attn_norm      = require_f32_finite(p + "attn_norm.weight", kBonsaiD);
            lv.post_attn_norm = require_f32_finite(p + "post_attention_norm.weight", kBonsaiD);
            lv.ffn_gate = require_tensor(p + "ffn_gate.weight", kGgmlTypePtq1_0, kBonsaiD, kBonsaiFfn, &lv.ffn_gate_bytes);
            lv.ffn_up   = require_tensor(p + "ffn_up.weight",   kGgmlTypePtq1_0, kBonsaiD, kBonsaiFfn, &lv.ffn_up_bytes);
            lv.ffn_down = require_tensor(p + "ffn_down.weight", kGgmlTypePtq1_0, kBonsaiFfn, kBonsaiD, &lv.ffn_down_bytes);

            if (lv.is_text) {
                lv.attn_q      = require_tensor(p + "attn_q.weight",      kGgmlTypePtq1_0, kBonsaiD, 2 * kBonsaiTxtQdim, &lv.attn_q_bytes);
                lv.attn_k      = require_tensor(p + "attn_k.weight",      kGgmlTypePtq1_0, kBonsaiD, kBonsaiTxtKvdim,    &lv.attn_k_bytes);
                lv.attn_v      = require_tensor(p + "attn_v.weight",      kGgmlTypePtq1_0, kBonsaiD, kBonsaiTxtKvdim,    &lv.attn_v_bytes);
                lv.attn_output = require_tensor(p + "attn_output.weight", kGgmlTypePtq1_0, kBonsaiTxtQdim, kBonsaiD,     &lv.attn_output_bytes);
                lv.attn_q_norm = require_f32_finite(p + "attn_q_norm.weight", kBonsaiTxtHd);
                lv.attn_k_norm = require_f32_finite(p + "attn_k_norm.weight", kBonsaiTxtHd);
            } else {
                lv.attn_qkv    = require_tensor(p + "attn_qkv.weight",  kGgmlTypePtq1_0, kBonsaiD, kBonsaiGdnC,    &lv.attn_qkv_bytes);
                lv.attn_gate   = require_tensor(p + "attn_gate.weight", kGgmlTypePtq1_0, kBonsaiD, kBonsaiGdnVdim, &lv.attn_gate_bytes);
                lv.ssm_out     = require_tensor(p + "ssm_out.weight",   kGgmlTypePtq1_0, kBonsaiGdnVdim, kBonsaiD, &lv.ssm_out_bytes);
                lv.ssm_alpha   = require_f32_finite(p + "ssm_alpha.weight", kBonsaiD, kBonsaiGdnH);
                lv.ssm_beta    = require_f32_finite(p + "ssm_beta.weight",  kBonsaiD, kBonsaiGdnH);
                lv.ssm_conv1d  = require_f32_finite(p + "ssm_conv1d.weight", kBonsaiConvTaps, kBonsaiGdnC);
                lv.ssm_norm    = require_f32_finite(p + "ssm_norm.weight", kBonsaiGdnD);
                lv.ssm_a       = require_f32_finite(p + "ssm_a", kBonsaiGdnH, 1, /*require_nonpositive=*/true);
                lv.ssm_dt_bias = require_f32_finite(p + "ssm_dt.bias", kBonsaiGdnH);
            }
        }

        if (gguf_find_tensor(g, "blk.64.nextn.eh_proj.weight") >= 0) {
            const std::string p = "blk.64.";
            mtp.present          = true;
            mtp.eh_proj          = require_tensor(p + "nextn.eh_proj.weight", GGML_TYPE_Q4_0, 2 * kBonsaiD, kBonsaiD, &mtp.eh_proj_bytes);
            mtp.enorm            = require_f32_finite(p + "nextn.enorm.weight", kBonsaiD);
            mtp.hnorm            = require_f32_finite(p + "nextn.hnorm.weight", kBonsaiD);
            mtp.shared_head_norm = require_f32_finite(p + "nextn.shared_head_norm.weight", kBonsaiD);
            mtp.attn_norm        = require_f32_finite(p + "attn_norm.weight", kBonsaiD);
            mtp.post_attn_norm   = require_f32_finite(p + "post_attention_norm.weight", kBonsaiD);
            mtp.attn_q_norm      = require_f32_finite(p + "attn_q_norm.weight", kBonsaiTxtHd);
            mtp.attn_k_norm      = require_f32_finite(p + "attn_k_norm.weight", kBonsaiTxtHd);
            mtp.attn_q           = require_tensor(p + "attn_q.weight",      GGML_TYPE_Q4_0, kBonsaiD, 2 * kBonsaiTxtQdim, &mtp.attn_q_bytes);
            mtp.attn_k           = require_tensor(p + "attn_k.weight",      GGML_TYPE_Q4_0, kBonsaiD, kBonsaiTxtKvdim,    &mtp.attn_k_bytes);
            mtp.attn_v           = require_tensor(p + "attn_v.weight",      GGML_TYPE_Q4_0, kBonsaiD, kBonsaiTxtKvdim,    &mtp.attn_v_bytes);
            mtp.attn_output      = require_tensor(p + "attn_output.weight", GGML_TYPE_Q4_0, kBonsaiTxtQdim, kBonsaiD,     &mtp.attn_output_bytes);
            mtp.ffn_gate         = require_tensor(p + "ffn_gate.weight",    GGML_TYPE_Q4_0, kBonsaiD, kBonsaiFfn,         &mtp.ffn_gate_bytes);
            mtp.ffn_up           = require_tensor(p + "ffn_up.weight",      GGML_TYPE_Q4_0, kBonsaiD, kBonsaiFfn,         &mtp.ffn_up_bytes);
            mtp.ffn_down         = require_tensor(p + "ffn_down.weight",    GGML_TYPE_Q4_0, kBonsaiFfn, kBonsaiD,         &mtp.ffn_down_bytes);
        }
    }
};

struct WbnStats {
    double cpu_s = 0.0;
    double gpu_s = 0.0;
    double mtp_s = 0.0;
    uint64_t passes = 0;
    uint64_t tokens = 0;
    uint64_t drafted = 0;
    uint64_t accepted = 0;
    uint64_t rollbacks = 0;
};

// Fail-closed RAII guard matching wayra_muse.cpp: if an in-flight graph/state mutation throws,
// the session is permanently marked needs_reopen so no partial state can ever be reused.
struct MutationGuard {
    bool & poisoned;
    bool committed = false;
    explicit MutationGuard(bool & p) : poisoned(p) { poisoned = true; }
    void commit() noexcept { committed = true; poisoned = false; }
    ~MutationGuard() { if (!committed) poisoned = true; }
};

struct WbnSession {
    BonsaiGgufFile gguf;
    WorkerPool pool;
    CpuTrunk cpu;
#ifndef WAYRA_BONSAI_CPU_ONLY
    BonsaiGpuBackend gpu;
#endif
    WbnStats stats{};
    size_t n_ctx = 0;
    size_t n_past = 0;
    size_t last_batch = 0;
    size_t max_rb = kMaxCpuRollback;
    size_t prefill_tile = ptq_tile;
    int cpu_layers = int(kBonsaiTrunk);
    int cpu_trunk_layers = int(kBonsaiTrunk);
    bool needs_reopen = false;
    std::vector<float> h_tile;    // [prefill_tile * kBonsaiD]
    std::vector<float> embd_tile; // [prefill_tile * kBonsaiD] preserved for MTP KV-catchup
    std::string dev_label = "cpu";

    WbnSession(const char * model_path, const char * plugins_dir,
               int32_t ctx_len, int32_t threads, int32_t req_cpu_layers,
               bool kv_f32, bool use_mtp, int32_t max_vram_mib)
        : pool(threads) {
        if (ctx_len < 1 || ctx_len > 131072) wbn_fail("n_ctx must be in 1..131072");
        if (req_cpu_layers < 0 || req_cpu_layers > int32_t(kBonsaiTrunk)) {
            wbn_fail("cpu_layers must be in 0..64");
        }
        n_ctx = static_cast<size_t>(ctx_len);
        cpu_layers = req_cpu_layers;

        gguf.open_and_validate(model_path);

#ifndef WAYRA_BONSAI_CPU_ONLY
        const bool want_gpu = (cpu_layers < int(kBonsaiTrunk));
        if (want_gpu) {
            const size_t vram_budget = max_vram_mib > 0 ? static_cast<size_t>(max_vram_mib) : 3900;
            gpu.init(plugins_dir ? plugins_dir : "",
                     cpu_layers, n_ctx, kv_f32, kMaxGpuRollback, use_mtp, vram_budget,
                     gguf.shared, gguf.layers, gguf.mtp);
            if (!gpu.device_name().empty()) dev_label = gpu.device_name();
        }
        cpu_trunk_layers = gpu.streams_host_layers() ? 0 : cpu_layers;
        if (gpu.active()) {
            max_rb = gpu.max_rollback();
            prefill_tile = gpu.max_tile();
        }
#else
        if (cpu_layers < int(kBonsaiTrunk)) {
            wbn_fail("CPU-only build requires cpu_layers=64");
        }
        cpu_trunk_layers = cpu_layers;
        (void)plugins_dir;
        (void)max_vram_mib;
#endif
        const bool cpu_mtp = (!gpu_active() && use_mtp && gguf.mtp.present);
        cpu.init(cpu_trunk_layers, n_ctx, kv_f32, std::min(max_rb, kMaxCpuRollback),
                 gguf.shared, gguf.layers, gguf.mtp, cpu_mtp);
        h_tile.resize(prefill_tile * kBonsaiD);
        if (has_mtp()) embd_tile.resize(prefill_tile * kBonsaiD);
    }

    bool gpu_active() const noexcept {
#ifndef WAYRA_BONSAI_CPU_ONLY
        return gpu.active();
#else
        return false;
#endif
    }

    bool has_mtp() const noexcept {
#ifndef WAYRA_BONSAI_CPU_ONLY
        if (gpu.has_mtp()) return true;
#endif
        return cpu.has_mtp();
    }

    int64_t vram_bytes() const noexcept {
#ifndef WAYRA_BONSAI_CPU_ONLY
        return static_cast<int64_t>(gpu.vram_allocated_bytes());
#else
        return 0;
#endif
    }

    void reset() {
        MutationGuard guard(needs_reopen);
        cpu.reset();
#ifndef WAYRA_BONSAI_CPU_ONLY
        if (gpu.active()) gpu.reset();
#endif
        n_past = 0;
        last_batch = 0;
        guard.commit();
    }

    void decode_impl(const int32_t * tokens, int32_t n_tokens, int32_t rows_out,
                     int32_t * out_ids, float * out_logits, float * out_residuals) {
        if (!tokens || n_tokens < 1) wbn_fail("n_tokens must be >= 1");
        if (rows_out < 0 || rows_out > n_tokens || size_t(rows_out) > max_rb) {
            wbn_fail("rows_out must be in 0..min(n_tokens, max_rollback)");
        }
        if (rows_out > 0 && !out_ids) wbn_fail("out_ids is required when rows_out > 0");
        const size_t total = static_cast<size_t>(n_tokens);
        if (n_past + total > n_ctx) wbn_fail("context window exceeded");
        for (size_t i = 0; i < total; ++i) {
            if (tokens[i] < 0 || size_t(tokens[i]) >= kBonsaiVocab) {
                wbn_fail("token ID out of vocabulary range");
            }
        }

        MutationGuard guard(needs_reopen);

        // Partition `total` tokens into <= prefill_tile chunks (32 on GPU, 8 on CPU) such that
        // the final tile holds at least `rows_out` tokens. Rollback snapshots are recorded on
        // the final tile whenever `nt <= max_rb` (always true for decode & speculative batches).
        size_t offset = 0;
        while (offset < total) {
            const size_t remaining = total - offset;
            size_t nt = std::min(remaining, prefill_tile);
            if (remaining > prefill_tile && remaining - nt < size_t(rows_out)) {
                // Shrink penultimate tile slightly so the final tile contains all `rows_out` rows.
                nt = remaining - size_t(rows_out);
            }
            const bool is_last_tile = (offset + nt == total);
            const size_t tile_rows = is_last_tile ? static_cast<size_t>(rows_out) : 0;
            const bool record_rb = is_last_tile && (nt <= max_rb);

            std::function<void(int, const float *, size_t)> tap;
            if (is_last_tile && out_residuals) {
                tap = [out_residuals](int il, const float * h_buf, size_t n_in_tile) {
                    const float * last_row = h_buf + (n_in_tile - 1) * kBonsaiD;
                    std::memcpy(out_residuals + size_t(il) * kBonsaiD, last_row, kBonsaiD * sizeof(float));
                };
            }

            const auto t_cpu0 = Clock::now();
            if (cpu.embed_tokens(tokens + offset, nt, h_tile.data()) != PtqStatus::ok) {
                wbn_fail("token embedding failed (nonfinite scale or bounds error)");
            }
            const float * embd_ptr = nullptr;
            if (has_mtp()) {
                std::memcpy(embd_tile.data(), h_tile.data(), nt * kBonsaiD * sizeof(float));
                embd_ptr = embd_tile.data();
            }
            if (cpu_trunk_layers > 0) {
                if (cpu.forward_layers(pool, n_past, nt, h_tile.data(), record_rb, tap) != PtqStatus::ok) {
                    wbn_fail("CPU trunk layer failed (nonfinite activation/scale)");
                }
            }
            stats.cpu_s += elapsed_s(t_cpu0);

            if (gpu_active()) {
#ifndef WAYRA_BONSAI_CPU_ONLY
                const auto t_gpu0 = Clock::now();
                gpu.forward_and_project(n_past, nt, h_tile.data(), embd_ptr, tile_rows, out_ids, out_logits, record_rb, tap);
                stats.gpu_s += elapsed_s(t_gpu0);
#endif
            } else if (tile_rows > 0 || cpu.has_mtp()) {
                const auto t_head0 = Clock::now();
                if (cpu.project_logits_and_sync_mtp(pool, n_past, nt, h_tile.data(), embd_ptr,
                                                    tile_rows, out_ids, out_logits) != PtqStatus::ok) {
                    wbn_fail("CPU output logit projection / MTP sync failed");
                }
                stats.cpu_s += elapsed_s(t_head0);
            }

            n_past += nt;
            offset += nt;
            stats.passes += 1;
            stats.tokens += nt;
            last_batch = nt;
        }

        guard.commit();
    }

    void rollback(int32_t n_drop) {
        if (n_drop < 0) wbn_fail("n_drop must be >= 0");
        if (n_drop == 0) return;
        const size_t drop = static_cast<size_t>(n_drop);
        if (drop > last_batch || drop > n_past || drop > max_rb) {
            wbn_fail("cannot rollback " + std::to_string(n_drop) + " tokens (last_batch=" +
                     std::to_string(last_batch) + ")");
        }
        // Non-destructive pre-check BEFORE arming MutationGuard so invalid rollback requests
        // never poison a healthy session.
        if (cpu_trunk_layers > 0 && !cpu.can_rollback(drop)) {
            wbn_fail("CPU rollback snapshot unavailable for n_drop=" + std::to_string(n_drop));
        }
#ifndef WAYRA_BONSAI_CPU_ONLY
        if (gpu.active() && !gpu.can_rollback(drop)) {
            wbn_fail("GPU rollback snapshot unavailable for n_drop=" + std::to_string(n_drop));
        }
#endif
        MutationGuard guard(needs_reopen);
        if (cpu_trunk_layers > 0 && !cpu.rollback(pool, drop)) {
            wbn_fail("CPU rollback failed");
        }
#ifndef WAYRA_BONSAI_CPU_ONLY
        if (gpu.active() && !gpu.rollback(drop)) {
            wbn_fail("GPU rollback failed");
        }
#endif
        n_past -= drop;
        last_batch -= drop;
        stats.rollbacks += 1;
        guard.commit();
    }

    int32_t draft_mtp(int32_t anchor_token, int32_t k, int32_t * out_tokens) {
        if (!has_mtp()) return 0;
        if (k < 1 || size_t(k) >= max_rb) wbn_fail("MTP draft k out of range for max_rollback");
        if (anchor_token < 0 || size_t(anchor_token) >= kBonsaiVocab) wbn_fail("invalid anchor_token");
        if (n_past == 0 || !out_tokens) wbn_fail("MTP requires non-empty context and valid out_tokens");

        const auto t0 = Clock::now();
        std::vector<float> anchor_embd(kBonsaiD);
        if (cpu.embed_tokens(&anchor_token, 1, anchor_embd.data()) != PtqStatus::ok) {
            wbn_fail("MTP anchor embedding failed");
        }
        int made = 0;
#ifndef WAYRA_BONSAI_CPU_ONLY
        if (gpu.has_mtp()) {
            auto embed_cb = [this](int32_t tid, float * dst) -> bool {
                if (tid < 0 || size_t(tid) >= kBonsaiVocab) return false;
                return cpu.embed_tokens(&tid, 1, dst) == PtqStatus::ok;
            };
            made = gpu.draft_mtp(n_past - 1, anchor_embd.data(), k, out_tokens, embed_cb);
        } else
#endif
        if (cpu.has_mtp()) {
            made = cpu.draft_mtp(pool, n_past - 1, anchor_embd.data(), k, out_tokens);
        }
        stats.mtp_s += elapsed_s(t0);
        return static_cast<int32_t>(made);
    }
};

// Vocab-only GGUF tokenizer handle (links libllama ONLY for vocab_only = true; zero weights/VRAM).
struct WbnVocab {
    llama_model * model = nullptr;
    const llama_vocab * vocab = nullptr;
    std::string chat_template;

    explicit WbnVocab(const char * path) {
        if (!path || !path[0]) wbn_fail("empty vocab model path");
        auto params = llama_model_default_params();
        params.vocab_only = true;
        params.n_gpu_layers = 0;
        model = llama_model_load_from_file(path, params);
        if (!model) wbn_fail(std::string("failed to load GGUF vocabulary: ") + path);
        vocab = llama_model_get_vocab(model);
        if (!vocab) {
            llama_model_free(model);
            model = nullptr;
            wbn_fail("GGUF model has no vocabulary");
        }
        const char * tmpl = llama_model_chat_template(model, nullptr);
        if (tmpl) {
            constexpr size_t kMaxTemplateBytes = 65536;
            const size_t len = strnlen(tmpl, kMaxTemplateBytes + 1);
            if (len > kMaxTemplateBytes) {
                llama_model_free(model);
                model = nullptr;
                wbn_fail("GGUF tokenizer.chat_template exceeds 64 KiB safety limit");
            }
            chat_template.assign(tmpl, len);
        }
    }

    ~WbnVocab() {
        if (model) llama_model_free(model);
    }

    WbnVocab(const WbnVocab &) = delete;
    WbnVocab & operator=(const WbnVocab &) = delete;
};

} // namespace
} // namespace wayra_bonsai

static thread_local std::string g_wbn_err;

#define WBN_GUARD(bad_ret, ...)                               \
    try {                                                     \
        __VA_ARGS__                                           \
    } catch (const std::exception & e) {                      \
        g_wbn_err = e.what();                                 \
        return (bad_ret);                                     \
    } catch (...) {                                           \
        g_wbn_err = "wayra_bonsai: unknown native exception"; \
        return (bad_ret);                                     \
    }

static wayra_bonsai::WbnSession & require_session(void * h) {
    if (!h) wayra_bonsai::wbn_fail("session handle is closed");
    auto & s = *static_cast<wayra_bonsai::WbnSession *>(h);
    if (s.needs_reopen) wayra_bonsai::wbn_fail("session poisoned after fatal error; close and reopen");
    return s;
}

static wayra_bonsai::WbnVocab & require_vocab(void * h) {
    if (!h) wayra_bonsai::wbn_fail("vocab handle is closed");
    return *static_cast<wayra_bonsai::WbnVocab *>(h);
}

extern "C" {

int32_t wbn_interface(void) {
    return wayra_bonsai::kWbnInterfaceVersion;
}

const char * wbn_error(void) {
    return g_wbn_err.c_str();
}

void * wbn_open(const char * model_path,
                const char * plugins_dir,
                int32_t n_ctx,
                int32_t threads,
                int32_t cpu_layers,
                int32_t kv_f32,
                int32_t use_mtp,
                int32_t max_vram_mib) {
    WBN_GUARD(nullptr,
        return new wayra_bonsai::WbnSession(
            model_path, plugins_dir, n_ctx, threads, cpu_layers,
            kv_f32 != 0, use_mtp != 0, max_vram_mib);
    )
}

void wbn_close(void * handle) {
    delete static_cast<wayra_bonsai::WbnSession *>(handle);
}

int32_t wbn_reset(void * handle) {
    WBN_GUARD(1,
        require_session(handle).reset();
        return 0;
    )
}

int32_t wbn_needs_reopen(void * handle) {
    return (!handle || static_cast<wayra_bonsai::WbnSession *>(handle)->needs_reopen) ? 1 : 0;
}

int32_t wbn_n_vocab(void * handle) {
    return handle ? static_cast<int32_t>(wayra_bonsai::kBonsaiVocab) : 0;
}

int32_t wbn_n_ctx(void * handle) {
    return handle ? static_cast<int32_t>(static_cast<wayra_bonsai::WbnSession *>(handle)->n_ctx) : 0;
}

int32_t wbn_n_past(void * handle) {
    return handle ? static_cast<int32_t>(static_cast<wayra_bonsai::WbnSession *>(handle)->n_past) : 0;
}

int32_t wbn_cpu_layers(void * handle) {
    return handle ? static_cast<int32_t>(static_cast<wayra_bonsai::WbnSession *>(handle)->cpu_layers) : 0;
}

int32_t wbn_has_mtp(void * handle) {
    return (handle && static_cast<wayra_bonsai::WbnSession *>(handle)->has_mtp()) ? 1 : 0;
}

int32_t wbn_max_rollback(void * handle) {
    return handle ? static_cast<int32_t>(static_cast<wayra_bonsai::WbnSession *>(handle)->max_rb) : 0;
}

int64_t wbn_vram_bytes(void * handle) {
    return handle ? static_cast<wayra_bonsai::WbnSession *>(handle)->vram_bytes() : 0;
}

const char * wbn_device_name(void * handle) {
    return handle ? static_cast<wayra_bonsai::WbnSession *>(handle)->dev_label.c_str() : "";
}

int32_t wbn_decode(void * handle,
                   const int32_t * tokens,
                   int32_t n_tokens,
                   int32_t rows_out,
                   int32_t * out_ids,
                   float * out_logits) {
    WBN_GUARD(1,
        require_session(handle).decode_impl(tokens, n_tokens, rows_out, out_ids, out_logits, nullptr);
        return 0;
    )
}

int32_t wbn_decode_with_residuals(void * handle,
                                  const int32_t * tokens,
                                  int32_t n_tokens,
                                  int32_t * out_ids,
                                  float * out_logits,
                                  float * out_residuals) {
    WBN_GUARD(1,
        require_session(handle).decode_impl(tokens, n_tokens, 1, out_ids, out_logits, out_residuals);
        return 0;
    )
}

int32_t wbn_rollback(void * handle, int32_t n_drop) {
    WBN_GUARD(1,
        require_session(handle).rollback(n_drop);
        return 0;
    )
}

int32_t wbn_draft_mtp(void * handle,
                      int32_t anchor_token,
                      int32_t k,
                      int32_t * out_tokens) {
    WBN_GUARD(-1,
        return require_session(handle).draft_mtp(anchor_token, k, out_tokens);
    )
}

void wbn_stats(void * handle, double * out_stats) {
    if (!out_stats) return;
    if (!handle) {
        std::fill_n(out_stats, 8, 0.0);
        return;
    }
    const auto & s = static_cast<wayra_bonsai::WbnSession *>(handle)->stats;
    out_stats[0] = s.cpu_s;
    out_stats[1] = s.gpu_s;
    out_stats[2] = s.mtp_s;
    out_stats[3] = static_cast<double>(s.passes);
    out_stats[4] = static_cast<double>(s.tokens);
    out_stats[5] = static_cast<double>(s.drafted);
    out_stats[6] = static_cast<double>(s.accepted);
    out_stats[7] = static_cast<double>(s.rollbacks);
}

void wbn_note_speculative(void * handle, int32_t drafted, int32_t accepted) {
    if (!handle) return;
    auto & s = static_cast<wayra_bonsai::WbnSession *>(handle)->stats;
    if (drafted > 0) s.drafted += static_cast<uint64_t>(drafted);
    if (accepted > 0) s.accepted += static_cast<uint64_t>(accepted);
}

// ---------------- Vocab-only GGUF tokenizer API ----------------

void * wbn_vocab_open(const char * model_path) {
    WBN_GUARD(nullptr,
        return new wayra_bonsai::WbnVocab(model_path);
    )
}

void wbn_vocab_close(void * vocab_handle) {
    delete static_cast<wayra_bonsai::WbnVocab *>(vocab_handle);
}

int32_t wbn_vocab_tokenize(void * vocab_handle,
                           const char * text,
                           int32_t text_len,
                           int32_t add_special,
                           int32_t parse_special,
                           int32_t * out_tokens,
                           int32_t max_tokens) {
    WBN_GUARD(std::numeric_limits<int32_t>::min(),
        auto & v = require_vocab(vocab_handle);
        if (!text && text_len != 0) wayra_bonsai::wbn_fail("null text with nonzero length");
        return llama_tokenize(v.vocab, text ? text : "", text_len, out_tokens, max_tokens,
                              add_special != 0, parse_special != 0);
    )
}

int32_t wbn_vocab_token_to_piece(void * vocab_handle,
                                 int32_t token_id,
                                 int32_t special,
                                 char * out_buf,
                                 int32_t buf_cap) {
    WBN_GUARD(std::numeric_limits<int32_t>::min(),
        auto & v = require_vocab(vocab_handle);
        return llama_token_to_piece(v.vocab, token_id, out_buf, buf_cap, 0, special != 0);
    )
}

int32_t wbn_vocab_eog_ids(void * vocab_handle, int32_t * out_ids, int32_t cap) {
    WBN_GUARD(-1,
        auto & v = require_vocab(vocab_handle);
        const int32_t n_vocab = llama_vocab_n_tokens(v.vocab);
        int32_t count = 0;
        for (int32_t tid = 0; tid < n_vocab; ++tid) {
            if (llama_vocab_is_eog(v.vocab, tid)) {
                if (out_ids && count < cap) out_ids[count] = tid;
                ++count;
            }
        }
        return count;
    )
}

const char * wbn_vocab_chat_template(void * vocab_handle) {
    if (!vocab_handle) return "";
    return static_cast<wayra_bonsai::WbnVocab *>(vocab_handle)->chat_template.c_str();
}

int32_t wbn_vocab_bos_id(void * vocab_handle) {
    WBN_GUARD(-1,
        return static_cast<int32_t>(llama_vocab_bos(require_vocab(vocab_handle).vocab));
    )
}

int32_t wbn_vocab_add_bos(void * vocab_handle) {
    WBN_GUARD(0,
        return llama_vocab_get_add_bos(require_vocab(vocab_handle).vocab) ? 1 : 0;
    )
}

} // extern "C"
