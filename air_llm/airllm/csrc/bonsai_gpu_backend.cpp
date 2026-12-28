#include "bonsai_gpu_backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <limits>
#include <stdexcept>

namespace wayra_bonsai {
namespace {

[[noreturn]] void gpu_fail(const std::string & msg) {
    throw std::runtime_error("wayra_bonsai(gpu): " + msg);
}

// Build normalized 1024x1024 Sylvester Walsh-Hadamard matrix in F16 (symmetric).
// Every entry is +/- 1/sqrt(1024) = +/- 1/32 = +/- 2^-5, which is 100% bit-exact in binary16!
std::vector<ggml_fp16_t> make_sylvester_hadamard_f16(size_t n) {
    std::vector<float> h(n * n, 1.0f);
    for (size_t step = 1; step < n; step <<= 1) {
        for (size_t r = 0; r < step; ++r) {
            for (size_t c = 0; c < step; ++c) {
                const float v = h[r * n + c];
                h[r * n + (c + step)] = v;
                h[(r + step) * n + c] = v;
                h[(r + step) * n + (c + step)] = -v;
            }
        }
    }
    const float inv = 1.0f / std::sqrt(float(n));
    std::vector<ggml_fp16_t> out(n * n);
    for (size_t i = 0; i < h.size(); ++i) out[i] = ggml_fp32_to_fp16(h[i] * inv);
    return out;
}

std::vector<float> signs_to_f32(const int8_t * s, size_t n) {
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = float(s[i]);
    return out;
}

ggml_fp16_t f32_to_ggml_fp16(float x) {
    return ggml_fp32_to_fp16(x);
}

// Load first available GPU backend plugin from plugins_dir (CUDA, HIP, or Vulkan).
ggml_backend_t open_gpu_backend(const char * plugins_dir, std::string & dev_name_out) {
    if (plugins_dir && plugins_dir[0] != '\0') {
        const std::filesystem::path dir(plugins_dir);
        for (const char * lib : {"libggml-cuda.so", "libggml-hip.so", "libggml-vulkan.so"}) {
            const auto p = dir / lib;
            if (std::filesystem::is_regular_file(p)) {
                ggml_backend_load(p.c_str());
            }
        }
    }
    const size_t n_dev = ggml_backend_dev_count();
    for (size_t i = 0; i < n_dev; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const auto type = ggml_backend_dev_type(dev);
        if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
            if (be) {
                dev_name_out = ggml_backend_dev_description(dev);
                return be;
            }
        }
    }
    return nullptr;
}

} // namespace

bool BonsaiGpuBackend::CudaBounceH2D::init(const char * backend_name) noexcept {
    shutdown();
    if (!backend_name || std::strncmp(backend_name, "CUDA", 4) != 0) return false;
    if (const char * env = std::getenv("WAYRA_BONSAI_BOUNCE_H2D"); env && env[0] != '\0') {
        std::string v(env);
        for (char & c : v) {
            if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        }
        if (v == "0" || v == "false" || v == "off" || v == "no") return false;
    }

    const char * names[] = {"libcudart.so.12", "libcudart.so", "libcudart.so.13"};
    for (const char * nm : names) {
        lib = dlopen(nm, RTLD_LAZY | RTLD_NOLOAD);
        if (lib) break;
    }
    if (!lib) {
        for (const char * nm : names) {
            lib = dlopen(nm, RTLD_LAZY);
            if (lib) break;
        }
    }
    if (!lib) return false;

    p_host_alloc    = reinterpret_cast<fn_cudaHostAlloc>(dlsym(lib, "cudaHostAlloc"));
    p_free_host     = reinterpret_cast<fn_cudaFreeHost>(dlsym(lib, "cudaFreeHost"));
    p_memcpy_async  = reinterpret_cast<fn_cudaMemcpyAsync>(dlsym(lib, "cudaMemcpyAsync"));
    p_stream_create = reinterpret_cast<fn_cudaStreamCreateWithFlags>(dlsym(lib, "cudaStreamCreateWithFlags"));
    p_stream_destroy= reinterpret_cast<fn_cudaStreamDestroy>(dlsym(lib, "cudaStreamDestroy"));
    p_stream_sync   = reinterpret_cast<fn_cudaStreamSynchronize>(dlsym(lib, "cudaStreamSynchronize"));
    if (!p_host_alloc || !p_free_host || !p_memcpy_async || !p_stream_create || !p_stream_destroy || !p_stream_sync) {
        shutdown();
        return false;
    }

    chunk_bytes = 4ULL << 20; // default 4 MiB/slot = 8 MiB total bounded (empirically +4-6% over 2 MiB)
    if (const char * mb = std::getenv("WAYRA_BONSAI_BOUNCE_MIB"); mb && mb[0] >= '1' && mb[0] <= '4' && mb[1] == '\0') {
        chunk_bytes = static_cast<size_t>(mb[0] - '0') << 20;
    }
    if (chunk_bytes > kMaxChunkBytes) chunk_bytes = kMaxChunkBytes;

    constexpr unsigned int kCudaStreamNonBlocking = 1;
    for (size_t i = 0; i < kSlots; ++i) {
        if (p_host_alloc(&buf[i], chunk_bytes, 0) != 0 || !buf[i]) {
            shutdown();
            return false;
        }
        if (p_stream_create(&stream[i], kCudaStreamNonBlocking) != 0 || !stream[i]) {
            shutdown();
            return false;
        }
    }
    ready = true;
    return true;
}

void BonsaiGpuBackend::CudaBounceH2D::shutdown() noexcept {
    if (ready && p_stream_sync) {
        for (size_t i = 0; i < kSlots; ++i) {
            if (stream[i]) p_stream_sync(stream[i]);
        }
    }
    for (size_t i = 0; i < kSlots; ++i) {
        if (stream[i] && p_stream_destroy) p_stream_destroy(stream[i]);
        stream[i] = nullptr;
        if (buf[i] && p_free_host) p_free_host(buf[i]);
        buf[i] = nullptr;
    }
    if (lib) {
        dlclose(lib);
        lib = nullptr;
    }
    p_host_alloc = nullptr;
    p_free_host = nullptr;
    p_memcpy_async = nullptr;
    p_stream_create = nullptr;
    p_stream_destroy = nullptr;
    p_stream_sync = nullptr;
    ready = false;
}

bool BonsaiGpuBackend::CudaBounceH2D::upload_batch(const BounceCopyDesc * descs, size_t n_descs) const noexcept {
    if (!ready) return false;
    auto sync_all = [&]() noexcept {
        for (size_t s = 0; s < kSlots; ++s) {
            if (stream[s]) p_stream_sync(stream[s]);
        }
    };
    constexpr int kCudaMemcpyHostToDevice = 1;
    size_t cur = 0;
    for (size_t i = 0; i < n_descs; ++i) {
        const auto & d = descs[i];
        if (!d.dst || !d.src) {
            sync_all();
            return false;
        }
        auto * dst_u8 = static_cast<uint8_t *>(d.dst);
        const auto * src_u8 = static_cast<const uint8_t *>(d.src);
        for (size_t off = 0; off < d.bytes; off += chunk_bytes) {
            const size_t len = std::min(chunk_bytes, d.bytes - off);
            if (p_stream_sync(stream[cur]) != 0) {
                sync_all();
                return false;
            }
            std::memcpy(buf[cur], src_u8 + off, len);
            if (p_memcpy_async(dst_u8 + off, buf[cur], len, kCudaMemcpyHostToDevice, stream[cur]) != 0) {
                sync_all();
                return false;
            }
            cur ^= 1;
        }
    }
    bool ok = true;
    for (size_t s = 0; s < kSlots; ++s) {
        if (stream[s] && p_stream_sync(stream[s]) != 0) ok = false;
    }
    return ok;
}

BonsaiGpuBackend::~BonsaiGpuBackend() {
    if (gpu_) ggml_backend_synchronize(gpu_);
    bounce_h2d_.shutdown();
    if (profile_ && prof_.forward_calls > 0) {
        const double total = prof_.h2d_stream_s + prof_.gdn_pos0_d2h_s + prof_.gdn_build_s +
                             prof_.gdn_compute_s + prof_.gdn_inter_d2h_s + prof_.gdn_inter_memcpy_s +
                             prof_.text_build_s + prof_.text_compute_s + prof_.head_s +
                             prof_.mtp_sync_s + prof_.mtp_draft_s + prof_.rollback_s;
        const double h2d_gbs = prof_.h2d_stream_s > 0 ? (double(prof_.h2d_stream_bytes) / 1e9 / prof_.h2d_stream_s) : 0.0;
        const double d2h_bytes = double(prof_.gdn_pos0_d2h_bytes + prof_.gdn_inter_d2h_bytes);
        const double d2h_s = prof_.gdn_pos0_d2h_s + prof_.gdn_inter_d2h_s;
        const double d2h_gbs = d2h_s > 0 ? (d2h_bytes / 1e9 / d2h_s) : 0.0;
        std::fprintf(stderr,
            "\n[wayra_bonsai PROFILE] calls=%llu tokens=%llu rollbacks=%llu drafts=%llu total=%.3fs (wbuf=%.1f MiB sbuf=%.1f MiB)\n"
            "  h2d_stream       : %7.3fs (%5.1f%%)  %.2f GB @ %.2f GB/s\n"
            "  gdn_compute      : %7.3fs (%5.1f%%)\n"
            "  gdn_build+alloc  : %7.3fs (%5.1f%%)\n"
            "  gdn_pos0_d2h     : %7.3fs (%5.1f%%)  %.2f GB\n"
            "  gdn_inter_d2h    : %7.3fs (%5.1f%%)  %.2f GB  (combined D2H %.2f GB/s)\n"
            "  gdn_inter_memcpy : %7.3fs (%5.1f%%)\n"
            "  text_compute     : %7.3fs (%5.1f%%)\n"
            "  text_build+alloc : %7.3fs (%5.1f%%)\n"
            "  head             : %7.3fs (%5.1f%%)\n"
            "  mtp_sync         : %7.3fs (%5.1f%%)\n"
            "  mtp_draft        : %7.3fs (%5.1f%%)\n"
            "  rollback_h2d     : %7.3fs (%5.1f%%)\n",
            (unsigned long long)prof_.forward_calls, (unsigned long long)prof_.forward_tokens,
            (unsigned long long)prof_.rollback_calls, (unsigned long long)prof_.draft_calls,
            total,
            wbuf_ ? double(ggml_backend_buffer_get_size(wbuf_)) / (1024.0 * 1024.0) : 0.0,
            sbuf_ ? double(ggml_backend_buffer_get_size(sbuf_)) / (1024.0 * 1024.0) : 0.0,
            prof_.h2d_stream_s, 100.0 * prof_.h2d_stream_s / std::max(1e-9, total), double(prof_.h2d_stream_bytes) / 1e9, h2d_gbs,
            prof_.gdn_compute_s, 100.0 * prof_.gdn_compute_s / std::max(1e-9, total),
            prof_.gdn_build_s, 100.0 * prof_.gdn_build_s / std::max(1e-9, total),
            prof_.gdn_pos0_d2h_s, 100.0 * prof_.gdn_pos0_d2h_s / std::max(1e-9, total), double(prof_.gdn_pos0_d2h_bytes) / 1e9,
            prof_.gdn_inter_d2h_s, 100.0 * prof_.gdn_inter_d2h_s / std::max(1e-9, total), double(prof_.gdn_inter_d2h_bytes) / 1e9, d2h_gbs,
            prof_.gdn_inter_memcpy_s, 100.0 * prof_.gdn_inter_memcpy_s / std::max(1e-9, total),
            prof_.text_compute_s, 100.0 * prof_.text_compute_s / std::max(1e-9, total),
            prof_.text_build_s, 100.0 * prof_.text_build_s / std::max(1e-9, total),
            prof_.head_s, 100.0 * prof_.head_s / std::max(1e-9, total),
            prof_.mtp_sync_s, 100.0 * prof_.mtp_sync_s / std::max(1e-9, total),
            prof_.mtp_draft_s, 100.0 * prof_.mtp_draft_s / std::max(1e-9, total),
            prof_.rollback_s, 100.0 * prof_.rollback_s / std::max(1e-9, total));
    }
    if (stream_ev_[0]) ggml_backend_event_free(stream_ev_[0]);
    if (stream_ev_[1]) ggml_backend_event_free(stream_ev_[1]);
    if (galloc_) ggml_gallocr_free(galloc_);
    if (sbuf_) ggml_backend_buffer_free(sbuf_);
    if (sctx_) ggml_free(sctx_);
    if (wbuf_) ggml_backend_buffer_free(wbuf_);
    if (wctx_) ggml_free(wctx_);
    if (gpu_) ggml_backend_free(gpu_);
}

void BonsaiGpuBackend::probe_gpu_ops(bool check_gdn, bool check_text, bool check_mtp) {
    const size_t nodes = 96;
    ggml_context * ctx = ggml_init({ggml_tensor_overhead() * nodes, nullptr, true});
    if (!ctx) gpu_fail("ggml_init failed during GPU op probe");
    auto cleanup = [&]() { ggml_free(ctx); };

    auto require_op = [&](ggml_tensor * op, const char * label) {
        if (!ggml_backend_supports_op(gpu_, op)) {
            cleanup();
            gpu_fail(std::string("GPU backend '") + dev_name_ + "' does not support required op: " + label);
        }
    };

    // Always needed: PTQ1_0 & F16 mul_mat + swiglu_split; GPU argmax is optional with host fallback.
    ggml_tensor * w_ptq = ggml_new_tensor_2d(ctx, GGML_TYPE_PTQ1_0, 128, 32);
    ggml_tensor * w_f16 = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 128, 32);
    ggml_tensor * x_f32 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 128, 1);
    ggml_tensor * mm_ptq = ggml_mul_mat(ctx, w_ptq, x_f32);
    require_op(mm_ptq, "mul_mat(GGML_TYPE_PTQ1_0)");
    require_op(ggml_mul_mat(ctx, w_f16, x_f32), "mul_mat(GGML_TYPE_F16)");
    require_op(ggml_swiglu_split(ctx, x_f32, x_f32), "ggml_swiglu_split");
    gpu_supports_argmax_ = ggml_backend_supports_op(gpu_, ggml_argmax(ctx, mm_ptq));

    if (check_gdn) {
        ggml_tensor * conv_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kBonsaiConvTaps, kBonsaiGdnC);
        ggml_tensor * conv_w  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kBonsaiConvTaps, kBonsaiGdnC);
        require_op(ggml_ssm_conv(ctx, conv_in, conv_w), "ggml_ssm_conv");
        require_op(ggml_l2_norm(ctx, x_f32, kBonsaiEps), "ggml_l2_norm");

        ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, kBonsaiGdnD, kBonsaiGdnK, 1, 1);
        ggml_tensor * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, kBonsaiGdnD, kBonsaiGdnK, 1, 1);
        ggml_tensor * v = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, kBonsaiGdnD, kBonsaiGdnH, 1, 1);
        ggml_tensor * g = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, kBonsaiGdnH, 1, 1);
        ggml_tensor * b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, kBonsaiGdnH, 1, 1);
        ggml_tensor * s = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, kBonsaiGdnD, kBonsaiGdnD, kBonsaiGdnH, 1);
        require_op(ggml_gated_delta_net(ctx, q, k, v, g, b, s, 1), "ggml_gated_delta_net");
    }

    if (check_text || check_mtp) {
        int sections[4] = {11, 11, 10, 0};
        ggml_tensor * qr = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kBonsaiTxtHd, kBonsaiTxtKv, 1);
        ggml_tensor * pr = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4);
        require_op(ggml_rope_multi(ctx, qr, pr, nullptr, int(kBonsaiRotDim), sections, 40,
                                   0, kBonsaiFreqBase, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f),
                   "ggml_rope_multi(IMRoPE=40)");

        const ggml_type kv_t = kv_f32_ ? GGML_TYPE_F32 : GGML_TYPE_F16;
        ggml_tensor * kc = ggml_new_tensor_2d(ctx, kv_t, kBonsaiTxtKvdim, 16);
        ggml_tensor * kr = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kBonsaiTxtKvdim, 1);
        ggml_tensor * ix = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
        require_op(ggml_set_rows(ctx, kc, kr, ix), "ggml_set_rows(kv_type, I32)");

        ggml_tensor * qf = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, kBonsaiTxtHd, 1, kBonsaiTxtHeads, 1);
        ggml_tensor * kf = ggml_new_tensor_4d(ctx, kv_t, kBonsaiTxtHd, 16, kBonsaiTxtKv, 1);
        ggml_tensor * vf = ggml_new_tensor_4d(ctx, kv_t, kBonsaiTxtHd, 16, kBonsaiTxtKv, 1);
        ggml_tensor * mf = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 16, 1);
        require_op(ggml_flash_attn_ext(ctx, qf, kf, vf, mf, 1.0f / 16.0f, 0.0f, 0.0f),
                   kv_f32_ ? "ggml_flash_attn_ext(F32 KV; retry with kv_f32=false)" : "ggml_flash_attn_ext(F16 KV)");
    }

    if (check_mtp) {
        ggml_tensor * w_q4 = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, 128, 32);
        require_op(ggml_mul_mat(ctx, w_q4, x_f32), "mul_mat(GGML_TYPE_Q4_0 for MTP)");
    }

    cleanup();
}

void BonsaiGpuBackend::init(const char * plugins_dir,
                            int n_cpu_layers,
                            size_t n_ctx,
                            bool kv_f32,
                            size_t max_rollback,
                            bool use_mtp,
                            size_t max_vram_mib,
                            const SharedWeightViews & shared,
                            const std::array<TrunkLayerViews, kBonsaiTrunk> & layers,
                            const MtpWeightViews & mtp) {
    n_cpu_layers_ = n_cpu_layers;
    n_ctx_ = n_ctx;
    kv_f32_ = kv_f32;

    const bool want_mtp = use_mtp && mtp.present;
    const bool need_gpu = (n_cpu_layers_ < int(kBonsaiTrunk)) || want_mtp;
    if (!need_gpu) return;

    const char * prof_env = std::getenv("WAYRA_BONSAI_PROFILE");
    profile_ = (prof_env && prof_env[0] == '1');
    const char * stream_env = std::getenv("WAYRA_BONSAI_STREAM_GPU");
    bool stream_disabled = false;
    if (stream_env && stream_env[0] != '\0') {
        std::string v(stream_env);
        for (char & c : v) {
            if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        }
        stream_disabled = (v == "0" || v == "false" || v == "off" || v == "no");
    }
    stream_host_layers_ = (n_cpu_layers_ > 0 && n_cpu_layers_ < int(kBonsaiTrunk)) && !stream_disabled;
    first_gpu_layer_ = stream_host_layers_ ? 0 : n_cpu_layers_;
    host_layers_ = layers;

    // When GPU executes all 64 trunk layers (resident or streamed), allow up to 16-token
    // speculative rollback (n_draft <= 15) and 32-token prefill tiles (4x fewer PCIe passes).
    // When CpuTrunk executes lower layers, clamp to ptq_tile (8) to match CPU SIMD/rollback limits.
    const bool gpu_owns_all_layers = (first_gpu_layer_ == 0);
    max_rollback_ = std::min<size_t>(max_rollback, gpu_owns_all_layers ? kMaxGpuRollback : ptq_tile);
    max_tile_     = gpu_owns_all_layers ? kMaxGpuPrefillTile : ptq_tile;

    gpu_ = open_gpu_backend(plugins_dir, dev_name_);
    if (!gpu_) {
        gpu_fail("no GGML GPU backend plugin available in plugins_dir for requested GPU layers/MTP");
    }
    if (stream_host_layers_) {
        bounce_h2d_.init(ggml_backend_name(gpu_));
    }

    bool has_gpu_gdn = false;
    bool has_gpu_text = false;
    for (int il = first_gpu_layer_; il < int(kBonsaiTrunk); ++il) {
        if (layers[il].is_text) has_gpu_text = true;
        else has_gpu_gdn = true;
    }

    // Probe required GGML ops before allocating VRAM so unsupported plugins fail cleanly.
    probe_gpu_ops(has_gpu_gdn, has_gpu_text, want_mtp);

    // Pre-flight VRAM footprint estimate (resident weights + aliased PTQ1_0 stream slot +
    // KV/GDN live states + compact GPU replay rollback tensors + IO buffers + scratch headroom).
    size_t n_gpu_gdn = 0;
    for (int il = first_gpu_layer_; il < int(kBonsaiTrunk); ++il) {
        if (!layers[il].is_text) ++n_gpu_gdn;
    }

    size_t est_bytes = 2 * (1ULL << 20); // F16 Hadamard 1024x1024 (2 MiB) + sign vectors
    est_bytes += shared.output_weight_bytes + kBonsaiD * sizeof(float);
    const size_t gdn_attn_bytes = layers[0].attn_qkv_bytes + layers[0].attn_gate_bytes + layers[0].ssm_out_bytes;
    const size_t txt_attn_bytes = layers[3].attn_q_bytes + layers[3].attn_k_bytes + layers[3].attn_v_bytes + layers[3].attn_output_bytes;
    const size_t stream_slot_bytes =
        layers[0].ffn_gate_bytes + layers[0].ffn_up_bytes + layers[0].ffn_down_bytes +
        std::max(gdn_attn_bytes, txt_attn_bytes);
    if (stream_host_layers_) {
        // One reusable PTQ1_0 staging slot (~84 MiB; GDN and Text attention weights alias attn_raw).
        est_bytes += stream_slot_bytes;
    }
    const size_t rb_slots_gpu = (max_rollback_ > 1) ? (max_rollback_ - 1) : 0;
    const size_t per_gdn_rb_inputs =
        (GdnLayerState::kConvElems +
         rb_slots_gpu * (kBonsaiGdnC + 2 * kBonsaiGdnK * kBonsaiGdnD + kBonsaiGdnH * kBonsaiGdnD + 2 * kBonsaiGdnH)) *
        sizeof(float);
    for (int il = first_gpu_layer_; il < int(kBonsaiTrunk); ++il) {
        const auto & w = layers[il];
        const bool resident = (il >= n_cpu_layers_);
        if (resident) {
            est_bytes += w.ffn_gate_bytes + w.ffn_up_bytes + w.ffn_down_bytes;
        }
        est_bytes += 2 * kBonsaiD * sizeof(float);
        if (w.is_text) {
            if (resident) {
                est_bytes += w.attn_q_bytes + w.attn_k_bytes + w.attn_v_bytes + w.attn_output_bytes;
            }
            est_bytes += 2 * kBonsaiTxtHd * sizeof(float);
            est_bytes += 2 * n_ctx_ * kBonsaiTxtKvdim * (kv_f32_ ? 4 : 2);
        } else {
            if (resident) {
                est_bytes += w.attn_qkv_bytes + w.attn_gate_bytes + w.ssm_out_bytes;
            }
            est_bytes += (2 * kBonsaiGdnH * kBonsaiD + kBonsaiConvTaps * kBonsaiGdnC + kBonsaiGdnD + 2 * kBonsaiGdnH) * sizeof(float);
            est_bytes += (GdnLayerState::kConvElems + GdnLayerState::kStateElems) * sizeof(float);
            if (max_rollback_ > 0) est_bytes += per_gdn_rb_inputs;
        }
    }
    if (want_mtp) {
        est_bytes += mtp.eh_proj_bytes + mtp.attn_q_bytes + mtp.attn_k_bytes + mtp.attn_v_bytes +
                     mtp.attn_output_bytes + mtp.ffn_gate_bytes + mtp.ffn_up_bytes + mtp.ffn_down_bytes;
        est_bytes += (5 * kBonsaiD + 2 * kBonsaiTxtHd) * sizeof(float); // MTP F32 norms
        est_bytes += 2 * n_ctx_ * kBonsaiTxtKvdim * (kv_f32_ ? 4 : 2);  // MTP KV cache
    }
    // Persistent GPU I/O buffers (io_logits_ allocated only when !gpu_supports_argmax_).
    est_bytes += 4 * kBonsaiD * max_tile_ * sizeof(float);
    if (!gpu_supports_argmax_) {
        est_bytes += kBonsaiVocab * std::max(max_rollback_, size_t(1)) * sizeof(float);
    }
    est_bytes += n_ctx_ * max_tile_ * sizeof(ggml_fp16_t);
    est_bytes += 48 * (1ULL << 20); // ggml_gallocr compute graph scratch headroom (K_snaps=1, fuse=1)

    // Auto-enable GPU-resident pos0 state_prev (144 MiB for 48 GDN layers -> ZERO PCIe D2H/H2D
    // on forward & rollback!) whenever it fits comfortably inside max_vram_mib (leaving ~105 MiB
    // for CUDA driver context). Optional override: WAYRA_BONSAI_GPU_RB_STATE=0|1.
    const size_t state_prev_bytes = (max_rollback_ > 0) ? (n_gpu_gdn * GdnLayerState::kStateElems * sizeof(float)) : 0;
    const char * rb_env = std::getenv("WAYRA_BONSAI_GPU_RB_STATE");
    if (max_rollback_ == 0 || n_gpu_gdn == 0) {
        gpu_rb_state_ = false;
    } else if (rb_env && rb_env[0] == '0') {
        gpu_rb_state_ = false;
    } else if (rb_env && rb_env[0] == '1') {
        gpu_rb_state_ = true;
    } else if (max_vram_mib == 0) {
        gpu_rb_state_ = true;
    } else {
        // Reserve ~110 MiB for CUDA runtime context above est_bytes (which already includes 48 MiB scratch).
        gpu_rb_state_ = (est_bytes + state_prev_bytes + 110 * (1ULL << 20)) <= max_vram_mib * (1ULL << 20);
    }
    if (gpu_rb_state_) est_bytes += state_prev_bytes;

    // Auto-enable double-buffered async H2D+compute streaming (+84.5 MiB for a 2nd stream slot)
    // whenever bounce_h2d_ is active and it fits inside max_vram_mib alongside gpu_rb_state_.
    const char * db_env = std::getenv("WAYRA_BONSAI_DOUBLE_BUF");
    if (!stream_host_layers_ || !bounce_h2d_.ready || n_cpu_layers_ < 2) {
        double_buf_stream_ = false;
    } else if (db_env && db_env[0] == '0') {
        double_buf_stream_ = false;
    } else if (db_env && db_env[0] == '1') {
        double_buf_stream_ = true;
    } else if (max_vram_mib == 0) {
        double_buf_stream_ = true;
    } else {
        double_buf_stream_ = (est_bytes + stream_slot_bytes + 110 * (1ULL << 20)) <= max_vram_mib * (1ULL << 20);
    }
    if (double_buf_stream_) {
        ggml_backend_dev_t dev = ggml_backend_get_device(gpu_);
        stream_ev_[0] = dev ? ggml_backend_event_new(dev) : nullptr;
        stream_ev_[1] = dev ? ggml_backend_event_new(dev) : nullptr;
        if (!stream_ev_[0] || !stream_ev_[1]) {
            if (stream_ev_[0]) { ggml_backend_event_free(stream_ev_[0]); stream_ev_[0] = nullptr; }
            if (stream_ev_[1]) { ggml_backend_event_free(stream_ev_[1]); stream_ev_[1] = nullptr; }
            double_buf_stream_ = false;
        } else {
            est_bytes += stream_slot_bytes;
        }
    }

    if (max_vram_mib > 0 && est_bytes > max_vram_mib * (1ULL << 20)) {
        gpu_fail("estimated GPU footprint (" + std::to_string(est_bytes >> 20) +
                 " MiB) exceeds max_vram_mib (" + std::to_string(max_vram_mib) +
                 " MiB); increase cpu_layers or reduce n_ctx");
    }

    // 1. Allocate GPU weight context & upload tensors
    const size_t max_w_tensors = 80 + size_t(kBonsaiTrunk - first_gpu_layer_) * 16 + (want_mtp ? 20 : 0);
    wctx_ = ggml_init({ggml_tensor_overhead() * max_w_tensors, nullptr, true});
    if (!wctx_) gpu_fail("ggml_init failed for GPU weights");

    w_hmat_        = ggml_new_tensor_2d(wctx_, GGML_TYPE_F16, kBonsaiHadamard, kBonsaiHadamard);
    w_signs_5120_  = ggml_new_tensor_1d(wctx_, GGML_TYPE_F32, kBonsaiD);
    w_signs_6144_  = ggml_new_tensor_1d(wctx_, GGML_TYPE_F32, kBonsaiTxtQdim);
    w_signs_17408_ = ggml_new_tensor_1d(wctx_, GGML_TYPE_F32, kBonsaiFfn);
    w_output_norm_ = ggml_new_tensor_1d(wctx_, GGML_TYPE_F32, kBonsaiD);
    w_output_      = ggml_new_tensor_2d(wctx_, GGML_TYPE_PTQ1_0, kBonsaiD, kBonsaiVocab);

    const size_t n_stream_slots = stream_host_layers_ ? (double_buf_stream_ ? 2 : 1) : 0;
    const size_t gdn_elems = kBonsaiD * kBonsaiGdnC + kBonsaiD * kBonsaiGdnVdim + kBonsaiGdnVdim * kBonsaiD;
    const size_t txt_elems = kBonsaiD * (2 * kBonsaiTxtQdim) + 2 * kBonsaiD * kBonsaiTxtKvdim + kBonsaiTxtQdim * kBonsaiD;
    for (size_t s = 0; s < n_stream_slots; ++s) {
        stream_w_[s].ffn_gate = ggml_new_tensor_2d(wctx_, GGML_TYPE_PTQ1_0, kBonsaiD, kBonsaiFfn);
        stream_w_[s].ffn_up   = ggml_new_tensor_2d(wctx_, GGML_TYPE_PTQ1_0, kBonsaiD, kBonsaiFfn);
        stream_w_[s].ffn_down = ggml_new_tensor_2d(wctx_, GGML_TYPE_PTQ1_0, kBonsaiFfn, kBonsaiD);
        stream_w_[s].attn_raw = ggml_new_tensor_1d(wctx_, GGML_TYPE_PTQ1_0, std::max(gdn_elems, txt_elems));
    }

    for (int il = first_gpu_layer_; il < int(kBonsaiTrunk); ++il) {
        auto & g = gpu_layers_[il];
        const bool resident = (il >= n_cpu_layers_);
        const size_t s = double_buf_stream_ ? size_t(il & 1) : 0;
        g.is_text = layers[il].is_text;
        g.attn_norm      = ggml_new_tensor_1d(wctx_, GGML_TYPE_F32, kBonsaiD);
        g.post_attn_norm = ggml_new_tensor_1d(wctx_, GGML_TYPE_F32, kBonsaiD);
        g.ffn_gate       = resident ? ggml_new_tensor_2d(wctx_, GGML_TYPE_PTQ1_0, kBonsaiD, kBonsaiFfn) : stream_w_[s].ffn_gate;
        g.ffn_up         = resident ? ggml_new_tensor_2d(wctx_, GGML_TYPE_PTQ1_0, kBonsaiD, kBonsaiFfn) : stream_w_[s].ffn_up;
        g.ffn_down       = resident ? ggml_new_tensor_2d(wctx_, GGML_TYPE_PTQ1_0, kBonsaiFfn, kBonsaiD) : stream_w_[s].ffn_down;
        if (g.is_text) {
            if (resident) {
                g.attn_q      = ggml_new_tensor_2d(wctx_, GGML_TYPE_PTQ1_0, kBonsaiD, 2 * kBonsaiTxtQdim);
                g.attn_k      = ggml_new_tensor_2d(wctx_, GGML_TYPE_PTQ1_0, kBonsaiD, kBonsaiTxtKvdim);
                g.attn_v      = ggml_new_tensor_2d(wctx_, GGML_TYPE_PTQ1_0, kBonsaiD, kBonsaiTxtKvdim);
                g.attn_output = ggml_new_tensor_2d(wctx_, GGML_TYPE_PTQ1_0, kBonsaiTxtQdim, kBonsaiD);
            }
            g.attn_q_norm = ggml_new_tensor_1d(wctx_, GGML_TYPE_F32, kBonsaiTxtHd);
            g.attn_k_norm = ggml_new_tensor_1d(wctx_, GGML_TYPE_F32, kBonsaiTxtHd);
        } else {
            if (resident) {
                g.attn_qkv    = ggml_new_tensor_2d(wctx_, GGML_TYPE_PTQ1_0, kBonsaiD, kBonsaiGdnC);
                g.attn_gate   = ggml_new_tensor_2d(wctx_, GGML_TYPE_PTQ1_0, kBonsaiD, kBonsaiGdnVdim);
                g.ssm_out     = ggml_new_tensor_2d(wctx_, GGML_TYPE_PTQ1_0, kBonsaiGdnVdim, kBonsaiD);
            }
            g.ssm_alpha   = ggml_new_tensor_2d(wctx_, GGML_TYPE_F32, kBonsaiD, kBonsaiGdnH);
            g.ssm_beta    = ggml_new_tensor_2d(wctx_, GGML_TYPE_F32, kBonsaiD, kBonsaiGdnH);
            g.ssm_conv1d  = ggml_new_tensor_2d(wctx_, GGML_TYPE_F32, kBonsaiConvTaps, kBonsaiGdnC);
            g.ssm_norm    = ggml_new_tensor_1d(wctx_, GGML_TYPE_F32, kBonsaiGdnD);
            g.ssm_a       = ggml_new_tensor_1d(wctx_, GGML_TYPE_F32, kBonsaiGdnH);
            g.ssm_dt_bias = ggml_new_tensor_1d(wctx_, GGML_TYPE_F32, kBonsaiGdnH);
        }
    }

    if (want_mtp) {
        mtp_w_.eh_proj          = ggml_new_tensor_2d(wctx_, GGML_TYPE_Q4_0, 2 * kBonsaiD, kBonsaiD);
        mtp_w_.enorm            = ggml_new_tensor_1d(wctx_, GGML_TYPE_F32, kBonsaiD);
        mtp_w_.hnorm            = ggml_new_tensor_1d(wctx_, GGML_TYPE_F32, kBonsaiD);
        mtp_w_.shared_head_norm = ggml_new_tensor_1d(wctx_, GGML_TYPE_F32, kBonsaiD);
        mtp_w_.attn_norm        = ggml_new_tensor_1d(wctx_, GGML_TYPE_F32, kBonsaiD);
        mtp_w_.post_attn_norm   = ggml_new_tensor_1d(wctx_, GGML_TYPE_F32, kBonsaiD);
        mtp_w_.attn_q_norm      = ggml_new_tensor_1d(wctx_, GGML_TYPE_F32, kBonsaiTxtHd);
        mtp_w_.attn_k_norm      = ggml_new_tensor_1d(wctx_, GGML_TYPE_F32, kBonsaiTxtHd);
        mtp_w_.attn_q           = ggml_new_tensor_2d(wctx_, GGML_TYPE_Q4_0, kBonsaiD, 2 * kBonsaiTxtQdim);
        mtp_w_.attn_k           = ggml_new_tensor_2d(wctx_, GGML_TYPE_Q4_0, kBonsaiD, kBonsaiTxtKvdim);
        mtp_w_.attn_v           = ggml_new_tensor_2d(wctx_, GGML_TYPE_Q4_0, kBonsaiD, kBonsaiTxtKvdim);
        mtp_w_.attn_output      = ggml_new_tensor_2d(wctx_, GGML_TYPE_Q4_0, kBonsaiTxtQdim, kBonsaiD);
        mtp_w_.ffn_gate         = ggml_new_tensor_2d(wctx_, GGML_TYPE_Q4_0, kBonsaiD, kBonsaiFfn);
        mtp_w_.ffn_up           = ggml_new_tensor_2d(wctx_, GGML_TYPE_Q4_0, kBonsaiD, kBonsaiFfn);
        mtp_w_.ffn_down         = ggml_new_tensor_2d(wctx_, GGML_TYPE_Q4_0, kBonsaiFfn, kBonsaiD);
        mtp_ready_ = true;
    }

    wbuf_ = ggml_backend_alloc_ctx_tensors(wctx_, gpu_);
    if (!wbuf_) gpu_fail("failed to allocate GPU weight buffer");

    // Create aliased GDN & Text PTQ1_0 views onto stream_w_[s].attn_raw AFTER wbuf_ allocation (-21.9 MiB/slot).
    if (stream_host_layers_) {
        auto ptq_row = [](size_t ne0) -> size_t { return (ne0 / ptq_weights) * ptq_bytes; };
        for (size_t s = 0; s < n_stream_slots; ++s) {
            auto & sw = stream_w_[s];
            sw.off_qkv     = 0;
            sw.off_gate    = sw.off_qkv  + ptq_row(kBonsaiD) * kBonsaiGdnC;
            sw.off_ssm_out = sw.off_gate + ptq_row(kBonsaiD) * kBonsaiGdnVdim;
            sw.attn_qkv    = ggml_view_2d(wctx_, sw.attn_raw, kBonsaiD, kBonsaiGdnC, ptq_row(kBonsaiD), sw.off_qkv);
            sw.attn_gate   = ggml_view_2d(wctx_, sw.attn_raw, kBonsaiD, kBonsaiGdnVdim, ptq_row(kBonsaiD), sw.off_gate);
            sw.ssm_out     = ggml_view_2d(wctx_, sw.attn_raw, kBonsaiGdnVdim, kBonsaiD, ptq_row(kBonsaiGdnVdim), sw.off_ssm_out);

            sw.off_q        = 0;
            sw.off_k        = sw.off_q + ptq_row(kBonsaiD) * (2 * kBonsaiTxtQdim);
            sw.off_v        = sw.off_k + ptq_row(kBonsaiD) * kBonsaiTxtKvdim;
            sw.off_attn_out = sw.off_v + ptq_row(kBonsaiD) * kBonsaiTxtKvdim;
            sw.attn_q       = ggml_view_2d(wctx_, sw.attn_raw, kBonsaiD, 2 * kBonsaiTxtQdim, ptq_row(kBonsaiD), sw.off_q);
            sw.attn_k       = ggml_view_2d(wctx_, sw.attn_raw, kBonsaiD, kBonsaiTxtKvdim, ptq_row(kBonsaiD), sw.off_k);
            sw.attn_v       = ggml_view_2d(wctx_, sw.attn_raw, kBonsaiD, kBonsaiTxtKvdim, ptq_row(kBonsaiD), sw.off_v);
            sw.attn_output  = ggml_view_2d(wctx_, sw.attn_raw, kBonsaiTxtQdim, kBonsaiD, ptq_row(kBonsaiTxtQdim), sw.off_attn_out);
        }

        for (int il = first_gpu_layer_; il < n_cpu_layers_; ++il) {
            auto & g = gpu_layers_[il];
            const auto & sw = stream_w_[double_buf_stream_ ? size_t(il & 1) : 0];
            if (g.is_text) {
                g.attn_q      = sw.attn_q;
                g.attn_k      = sw.attn_k;
                g.attn_v      = sw.attn_v;
                g.attn_output = sw.attn_output;
            } else {
                g.attn_qkv  = sw.attn_qkv;
                g.attn_gate = sw.attn_gate;
                g.ssm_out   = sw.ssm_out;
            }
        }
    }

    // Upload weights
    const auto hmat = make_sylvester_hadamard_f16(kBonsaiHadamard);
    const auto s5120 = signs_to_f32(shared.basis_5120.signs, kBonsaiD);
    const auto s6144 = signs_to_f32(shared.basis_6144.signs, kBonsaiTxtQdim);
    const auto s17408 = signs_to_f32(shared.basis_17408.signs, kBonsaiFfn);
    ggml_backend_tensor_set(w_hmat_, hmat.data(), 0, hmat.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(w_signs_5120_, s5120.data(), 0, s5120.size() * sizeof(float));
    ggml_backend_tensor_set(w_signs_6144_, s6144.data(), 0, s6144.size() * sizeof(float));
    ggml_backend_tensor_set(w_signs_17408_, s17408.data(), 0, s17408.size() * sizeof(float));
    ggml_backend_tensor_set(w_output_norm_, shared.output_norm, 0, kBonsaiD * sizeof(float));
    ggml_backend_tensor_set(w_output_, shared.output_weight, 0, shared.output_weight_bytes);

    for (int il = first_gpu_layer_; il < int(kBonsaiTrunk); ++il) {
        const auto & src = layers[il];
        auto & dst = gpu_layers_[il];
        const bool resident = (il >= n_cpu_layers_);
        ggml_backend_tensor_set(dst.attn_norm, src.attn_norm, 0, kBonsaiD * sizeof(float));
        ggml_backend_tensor_set(dst.post_attn_norm, src.post_attn_norm, 0, kBonsaiD * sizeof(float));
        if (resident) {
            ggml_backend_tensor_set(dst.ffn_gate, src.ffn_gate, 0, src.ffn_gate_bytes);
            ggml_backend_tensor_set(dst.ffn_up, src.ffn_up, 0, src.ffn_up_bytes);
            ggml_backend_tensor_set(dst.ffn_down, src.ffn_down, 0, src.ffn_down_bytes);
        }
        if (src.is_text) {
            if (resident) {
                ggml_backend_tensor_set(dst.attn_q, src.attn_q, 0, src.attn_q_bytes);
                ggml_backend_tensor_set(dst.attn_k, src.attn_k, 0, src.attn_k_bytes);
                ggml_backend_tensor_set(dst.attn_v, src.attn_v, 0, src.attn_v_bytes);
                ggml_backend_tensor_set(dst.attn_output, src.attn_output, 0, src.attn_output_bytes);
            }
            ggml_backend_tensor_set(dst.attn_q_norm, src.attn_q_norm, 0, kBonsaiTxtHd * sizeof(float));
            ggml_backend_tensor_set(dst.attn_k_norm, src.attn_k_norm, 0, kBonsaiTxtHd * sizeof(float));
        } else {
            if (resident) {
                ggml_backend_tensor_set(dst.attn_qkv, src.attn_qkv, 0, src.attn_qkv_bytes);
                ggml_backend_tensor_set(dst.attn_gate, src.attn_gate, 0, src.attn_gate_bytes);
                ggml_backend_tensor_set(dst.ssm_out, src.ssm_out, 0, src.ssm_out_bytes);
            }
            ggml_backend_tensor_set(dst.ssm_alpha, src.ssm_alpha, 0, kBonsaiGdnH * kBonsaiD * sizeof(float));
            ggml_backend_tensor_set(dst.ssm_beta, src.ssm_beta, 0, kBonsaiGdnH * kBonsaiD * sizeof(float));
            ggml_backend_tensor_set(dst.ssm_conv1d, src.ssm_conv1d, 0, kBonsaiConvTaps * kBonsaiGdnC * sizeof(float));
            ggml_backend_tensor_set(dst.ssm_norm, src.ssm_norm, 0, kBonsaiGdnD * sizeof(float));
            ggml_backend_tensor_set(dst.ssm_a, src.ssm_a, 0, kBonsaiGdnH * sizeof(float));
            ggml_backend_tensor_set(dst.ssm_dt_bias, src.ssm_dt_bias, 0, kBonsaiGdnH * sizeof(float));
        }
    }
    if (mtp_ready_) {
        ggml_backend_tensor_set(mtp_w_.eh_proj, mtp.eh_proj, 0, mtp.eh_proj_bytes);
        ggml_backend_tensor_set(mtp_w_.enorm, mtp.enorm, 0, kBonsaiD * sizeof(float));
        ggml_backend_tensor_set(mtp_w_.hnorm, mtp.hnorm, 0, kBonsaiD * sizeof(float));
        ggml_backend_tensor_set(mtp_w_.shared_head_norm, mtp.shared_head_norm, 0, kBonsaiD * sizeof(float));
        ggml_backend_tensor_set(mtp_w_.attn_norm, mtp.attn_norm, 0, kBonsaiD * sizeof(float));
        ggml_backend_tensor_set(mtp_w_.post_attn_norm, mtp.post_attn_norm, 0, kBonsaiD * sizeof(float));
        ggml_backend_tensor_set(mtp_w_.attn_q_norm, mtp.attn_q_norm, 0, kBonsaiTxtHd * sizeof(float));
        ggml_backend_tensor_set(mtp_w_.attn_k_norm, mtp.attn_k_norm, 0, kBonsaiTxtHd * sizeof(float));
        ggml_backend_tensor_set(mtp_w_.attn_q, mtp.attn_q, 0, mtp.attn_q_bytes);
        ggml_backend_tensor_set(mtp_w_.attn_k, mtp.attn_k, 0, mtp.attn_k_bytes);
        ggml_backend_tensor_set(mtp_w_.attn_v, mtp.attn_v, 0, mtp.attn_v_bytes);
        ggml_backend_tensor_set(mtp_w_.attn_output, mtp.attn_output, 0, mtp.attn_output_bytes);
        ggml_backend_tensor_set(mtp_w_.ffn_gate, mtp.ffn_gate, 0, mtp.ffn_gate_bytes);
        ggml_backend_tensor_set(mtp_w_.ffn_up, mtp.ffn_up, 0, mtp.ffn_up_bytes);
        ggml_backend_tensor_set(mtp_w_.ffn_down, mtp.ffn_down, 0, mtp.ffn_down_bytes);
    }

    // 2. Allocate persistent GPU KV/GDN live state + GPU replay rollback tensors + I/O buffers
    const size_t max_s_tensors = 32 + size_t(kBonsaiTrunk - first_gpu_layer_) * 10 + 8;
    sctx_ = ggml_init({ggml_tensor_overhead() * max_s_tensors, nullptr, true});
    if (!sctx_) gpu_fail("ggml_init failed for GPU state");

    const ggml_type kv_type = kv_f32_ ? GGML_TYPE_F32 : GGML_TYPE_F16;
    for (int il = first_gpu_layer_; il < int(kBonsaiTrunk); ++il) {
        if (is_text_layer(il)) {
            gpu_text_[il].k = ggml_new_tensor_2d(sctx_, kv_type, kBonsaiTxtKvdim, n_ctx_);
            gpu_text_[il].v = ggml_new_tensor_2d(sctx_, kv_type, kBonsaiTxtKvdim, n_ctx_);
        } else {
            auto & gs = gpu_gdn_[il];
            gs.conv  = ggml_new_tensor_2d(sctx_, GGML_TYPE_F32, kBonsaiConvTaps - 1, kBonsaiGdnC);
            gs.state = ggml_new_tensor_4d(sctx_, GGML_TYPE_F32, kBonsaiGdnD, kBonsaiGdnD, kBonsaiGdnH, 1);
            if (max_rollback_ > 0) {
                gs.conv_prev = ggml_new_tensor_2d(sctx_, GGML_TYPE_F32, kBonsaiConvTaps - 1, kBonsaiGdnC);
                if (gpu_rb_state_) {
                    gs.state_prev = ggml_new_tensor_4d(sctx_, GGML_TYPE_F32, kBonsaiGdnD, kBonsaiGdnD, kBonsaiGdnH, 1);
                } else {
                    gs.host_state_prev.assign(GdnLayerState::kStateElems, 0.0f);
                }
                const size_t n_rb = (max_rollback_ > 1) ? (max_rollback_ - 1) : 1;
                gs.rb_qkv = ggml_new_tensor_2d(sctx_, GGML_TYPE_F32, n_rb, kBonsaiGdnC);
                gs.rb_q   = ggml_new_tensor_4d(sctx_, GGML_TYPE_F32, kBonsaiGdnD, kBonsaiGdnK, n_rb, 1);
                gs.rb_k   = ggml_new_tensor_4d(sctx_, GGML_TYPE_F32, kBonsaiGdnD, kBonsaiGdnK, n_rb, 1);
                gs.rb_v   = ggml_new_tensor_4d(sctx_, GGML_TYPE_F32, kBonsaiGdnD, kBonsaiGdnH, n_rb, 1);
                gs.rb_g   = ggml_new_tensor_4d(sctx_, GGML_TYPE_F32, 1, kBonsaiGdnH, n_rb, 1);
                gs.rb_b   = ggml_new_tensor_4d(sctx_, GGML_TYPE_F32, 1, kBonsaiGdnH, n_rb, 1);
            }
        }
    }
    if (mtp_ready_) {
        mtp_kv_.k = ggml_new_tensor_2d(sctx_, kv_type, kBonsaiTxtKvdim, n_ctx_);
        mtp_kv_.v = ggml_new_tensor_2d(sctx_, kv_type, kBonsaiTxtKvdim, n_ctx_);
    }

    io_h_        = ggml_new_tensor_2d(sctx_, GGML_TYPE_F32, kBonsaiD, max_tile_);
    io_h_nextn_  = ggml_new_tensor_2d(sctx_, GGML_TYPE_F32, kBonsaiD, max_tile_);
    io_pos_      = ggml_new_tensor_1d(sctx_, GGML_TYPE_I32, max_tile_ * 4);
    io_cells_    = ggml_new_tensor_1d(sctx_, GGML_TYPE_I32, max_tile_);
    io_mask_     = ggml_new_tensor_2d(sctx_, GGML_TYPE_F16, n_ctx_, max_tile_);
    if (!gpu_supports_argmax_) {
        io_logits_ = ggml_new_tensor_2d(sctx_, GGML_TYPE_F32, kBonsaiVocab, std::max(max_rollback_, size_t(1)));
    }
    io_argmax_   = ggml_new_tensor_1d(sctx_, GGML_TYPE_I32, max_tile_);
    io_mtp_embd_ = ggml_new_tensor_2d(sctx_, GGML_TYPE_F32, kBonsaiD, max_tile_);
    io_mtp_h_    = ggml_new_tensor_2d(sctx_, GGML_TYPE_F32, kBonsaiD, max_tile_);

    sbuf_ = ggml_backend_alloc_ctx_tensors(sctx_, gpu_);
    if (!sbuf_) gpu_fail("failed to allocate GPU state buffer");

    galloc_ = ggml_gallocr_new(ggml_backend_get_default_buffer_type(gpu_));
    if (!galloc_) gpu_fail("failed to create ggml_gallocr for GPU");

    vram_bytes_ = ggml_backend_buffer_get_size(wbuf_) + ggml_backend_buffer_get_size(sbuf_);
    if (max_vram_mib > 0 && vram_bytes_ > max_vram_mib * (1ULL << 20)) {
        gpu_fail("allocated GPU buffers (" + std::to_string(vram_bytes_ >> 20) +
                 " MiB) exceeded max_vram_mib (" + std::to_string(max_vram_mib) + " MiB)");
    }

    prev_h_nextn_.assign(kBonsaiD, 0.0f);
    last_h_nextn_.assign(kBonsaiD, 0.0f);
    batch_h_nextn_.assign(max_tile_ * kBonsaiD, 0.0f);
    if (mtp_ready_) {
        host_mtp_e_tmp_.resize(max_tile_ * kBonsaiD);
        host_mtp_h_tmp_.resize(max_tile_ * kBonsaiD);
    }
    reset();
}

void BonsaiGpuBackend::reset() {
    if (!gpu_) return;
    ggml_backend_synchronize(gpu_);
    ggml_backend_buffer_clear(sbuf_, 0);
    for (int il = first_gpu_layer_; il < int(kBonsaiTrunk); ++il) {
        if (!is_text_layer(il) && !gpu_gdn_[il].host_state_prev.empty()) {
            std::fill(gpu_gdn_[il].host_state_prev.begin(), gpu_gdn_[il].host_state_prev.end(), 0.0f);
        }
    }
    std::fill(prev_h_nextn_.begin(), prev_h_nextn_.end(), 0.0f);
    std::fill(last_h_nextn_.begin(), last_h_nextn_.end(), 0.0f);
    std::fill(batch_h_nextn_.begin(), batch_h_nextn_.end(), 0.0f);
    last_h_count_ = 0;
    has_prev_h_ = false;
    n_past_ = 0;
    last_batch_ = 0;
    rb_pos0_ = -1;
    rb_nt_ = 0;
    mtp_n_past_ = 0;
}

ggml_tensor * BonsaiGpuBackend::build_rms(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w) const {
    return ggml_mul(ctx, ggml_rms_norm(ctx, x, kBonsaiEps), w);
}

ggml_tensor * BonsaiGpuBackend::build_hadamard(ggml_context * ctx, ggml_tensor * x,
                                               ggml_tensor * signs, bool gdn_grouped) const {
    const int64_t width = x->ne[0];
    const int64_t nt = x->ne[1];
    ggml_tensor * cur = ggml_is_contiguous(x) ? x : ggml_cont(ctx, x);
    if (gdn_grouped) {
        // [hd=128, nk=16, rep=3, nt] -> [hd=128, rep=3, nk=16, nt] -> [6144, nt]
        cur = ggml_reshape_4d(ctx, cur, kBonsaiGdnD, kBonsaiGdnK, kBonsaiGdnH / kBonsaiGdnK, nt);
        cur = ggml_cont(ctx, ggml_permute(ctx, cur, 0, 2, 1, 3));
        cur = ggml_reshape_2d(ctx, cur, width, nt);
    }
    cur = ggml_mul(ctx, cur, signs);
    const int64_t n_blocks = width / int64_t(kBonsaiHadamard);
    cur = ggml_reshape_2d(ctx, cur, kBonsaiHadamard, n_blocks * nt);
    cur = ggml_mul_mat(ctx, w_hmat_, cur);
    return ggml_reshape_2d(ctx, cur, width, nt);
}

ggml_tensor * BonsaiGpuBackend::build_ffn(ggml_context * ctx, ggml_tensor * x,
                                          ggml_tensor * post_norm, ggml_tensor * w_gate,
                                          ggml_tensor * w_up, ggml_tensor * w_down, bool folded) const {
    ggml_tensor * normed = build_rms(ctx, x, post_norm);
    ggml_tensor * in_gu = folded ? build_hadamard(ctx, normed, w_signs_5120_, false) : normed;
    ggml_tensor * gate = ggml_mul_mat(ctx, w_gate, in_gu);
    ggml_tensor * up   = ggml_mul_mat(ctx, w_up,   in_gu);
    ggml_tensor * act  = ggml_swiglu_split(ctx, gate, up);
    ggml_tensor * in_d = folded ? build_hadamard(ctx, act, w_signs_17408_, false) : act;
    ggml_tensor * down = ggml_mul_mat(ctx, w_down, in_d);
    return ggml_add(ctx, down, x);
}

void BonsaiGpuBackend::upload_attn_meta(size_t pos0, size_t nt, bool upload_mask) const {
    const size_t nkv = pos0 + nt;
    std::vector<int32_t> pos_vec(nt * 4, 0);
    std::vector<int32_t> cells(nt, 0);
    for (size_t t = 0; t < nt; ++t) {
        const int32_t p = int32_t(pos0 + t);
        pos_vec[0 * nt + t] = p;
        pos_vec[1 * nt + t] = p;
        pos_vec[2 * nt + t] = p;
        pos_vec[3 * nt + t] = 0;
        cells[t] = p;
    }
    ggml_backend_tensor_set(io_pos_, pos_vec.data(), 0, pos_vec.size() * sizeof(int32_t));
    ggml_backend_tensor_set(io_cells_, cells.data(), 0, cells.size() * sizeof(int32_t));
    if (upload_mask) {
        std::vector<ggml_fp16_t> mask(nkv * nt);
        for (size_t t = 0; t < nt; ++t) {
            for (size_t j = 0; j < nkv; ++j) {
                mask[t * nkv + j] = f32_to_ggml_fp16(j <= pos0 + t ? 0.0f : -INFINITY);
            }
        }
        ggml_backend_tensor_set(io_mask_, mask.data(), 0, mask.size() * sizeof(ggml_fp16_t));
    }
}

// Shared gated full-attention block used by GPU trunk Text layers, MTP KV-catchup, and MTP drafting.
ggml_tensor * BonsaiGpuBackend::build_gated_attn(ggml_context * ctx, ggml_cgraph * gf,
                                                 ggml_tensor * x_in, const AttnWeights & aw,
                                                 GpuTextState & kv, size_t nkv, size_t nt,
                                                 bool folded, bool kv_only) const {
    ggml_tensor * normed = build_rms(ctx, x_in, aw.attn_norm);
    ggml_tensor * qkv_in = folded ? build_hadamard(ctx, normed, w_signs_5120_, false) : normed;

    ggml_tensor * k_cur = ggml_mul_mat(ctx, aw.attn_k, qkv_in);
    ggml_tensor * v_cur = ggml_mul_mat(ctx, aw.attn_v, qkv_in);
    ggml_tensor * k_norm = build_rms(ctx, ggml_reshape_3d(ctx, k_cur, kBonsaiTxtHd, kBonsaiTxtKv, nt), aw.attn_k_norm);

    int sections[4] = {11, 11, 10, 0};
    constexpr int kRopeTypeImrope = 40; // GGML_ROPE_TYPE_IMROPE = 40 (8 | 32, NEOX + IMROPE)
    ggml_tensor * pos_view = ggml_view_1d(ctx, io_pos_, nt * 4, 0);
    ggml_tensor * k_rope = ggml_rope_multi(ctx, k_norm, pos_view, nullptr, int(kBonsaiRotDim), sections,
                                           kRopeTypeImrope, 0, kBonsaiFreqBase, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);

    ggml_tensor * ix = ggml_view_1d(ctx, io_cells_, nt, 0);
    ggml_build_forward_expand(gf, ggml_set_rows(ctx, kv.k, ggml_reshape_2d(ctx, k_rope, kBonsaiTxtKvdim, nt), ix));
    ggml_build_forward_expand(gf, ggml_set_rows(ctx, kv.v, v_cur, ix));

    if (kv_only) return nullptr;

    ggml_tensor * qg_full = ggml_mul_mat(ctx, aw.attn_q, qkv_in);
    ggml_tensor * q_view = ggml_view_3d(ctx, qg_full, kBonsaiTxtHd, kBonsaiTxtHeads, nt,
                                        ggml_element_size(qg_full) * kBonsaiTxtHd * 2,
                                        ggml_element_size(qg_full) * kBonsaiTxtHd * 2 * kBonsaiTxtHeads, 0);
    ggml_tensor * gate_v = ggml_view_3d(ctx, qg_full, kBonsaiTxtHd, kBonsaiTxtHeads, nt,
                                        ggml_element_size(qg_full) * kBonsaiTxtHd * 2,
                                        ggml_element_size(qg_full) * kBonsaiTxtHd * 2 * kBonsaiTxtHeads,
                                        ggml_element_size(qg_full) * kBonsaiTxtHd);
    ggml_tensor * gate = ggml_cont_2d(ctx, gate_v, kBonsaiTxtQdim, nt);
    ggml_tensor * q_norm = build_rms(ctx, ggml_cont(ctx, q_view), aw.attn_q_norm);
    ggml_tensor * q_rope = ggml_rope_multi(ctx, q_norm, pos_view, nullptr, int(kBonsaiRotDim), sections,
                                           kRopeTypeImrope, 0, kBonsaiFreqBase, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);

    auto kv_view = [&](ggml_tensor * cache) {
        return ggml_permute(ctx, ggml_view_3d(ctx, cache, kBonsaiTxtHd, kBonsaiTxtKv, nkv,
                                              kBonsaiTxtHd * ggml_type_size(cache->type), cache->nb[1], 0),
                            0, 2, 1, 3);
    };
    ggml_tensor * m_view = ggml_view_2d(ctx, io_mask_, nkv, nt, nkv * sizeof(ggml_fp16_t), 0);
    const float kq_scale = 1.0f / std::sqrt(float(kBonsaiTxtHd));
    ggml_tensor * attn = ggml_flash_attn_ext(ctx, ggml_permute(ctx, q_rope, 0, 2, 1, 3),
                                             kv_view(kv.k), kv_view(kv.v), m_view, kq_scale, 0.0f, 0.0f);
    ggml_tensor * gated = ggml_mul(ctx, ggml_reshape_2d(ctx, attn, kBonsaiTxtQdim, nt), ggml_sigmoid(ctx, gate));
    ggml_tensor * out_in = folded ? build_hadamard(ctx, gated, w_signs_6144_, false) : gated;
    ggml_tensor * a_out = ggml_mul_mat(ctx, aw.attn_output, out_in);
    return ggml_add(ctx, a_out, x_in);
}

void BonsaiGpuBackend::upload_stream_layer(int il, bool sync_gpu) const {
    const auto & src = host_layers_[il];
    const auto & sw = stream_w_[double_buf_stream_ ? size_t(il & 1) : 0];
    auto t0 = std::chrono::steady_clock::now();
    if (sync_gpu && (profile_ || bounce_h2d_.ready)) {
        // Ensure previous layer's GPU compute has finished reading this slot before overwriting it.
        ggml_backend_synchronize(gpu_);
        if (profile_) t0 = std::chrono::steady_clock::now();
    }
    uint64_t bytes = src.ffn_gate_bytes + src.ffn_up_bytes + src.ffn_down_bytes;
    if (src.is_text) {
        bytes += src.attn_q_bytes + src.attn_k_bytes + src.attn_v_bytes + src.attn_output_bytes;
    } else {
        bytes += src.attn_qkv_bytes + src.attn_gate_bytes + src.ssm_out_bytes;
    }

    if (bounce_h2d_.ready) {
        auto * attn_base = static_cast<uint8_t *>(sw.attn_raw->data);
        BounceCopyDesc descs[7];
        size_t n_descs = 0;
        descs[n_descs++] = {sw.ffn_gate->data, src.ffn_gate, src.ffn_gate_bytes};
        descs[n_descs++] = {sw.ffn_up->data,   src.ffn_up,   src.ffn_up_bytes};
        descs[n_descs++] = {sw.ffn_down->data, src.ffn_down, src.ffn_down_bytes};
        if (src.is_text) {
            descs[n_descs++] = {attn_base + sw.off_q,        src.attn_q,      src.attn_q_bytes};
            descs[n_descs++] = {attn_base + sw.off_k,        src.attn_k,      src.attn_k_bytes};
            descs[n_descs++] = {attn_base + sw.off_v,        src.attn_v,      src.attn_v_bytes};
            descs[n_descs++] = {attn_base + sw.off_attn_out, src.attn_output, src.attn_output_bytes};
        } else {
            descs[n_descs++] = {attn_base + sw.off_qkv,     src.attn_qkv,  src.attn_qkv_bytes};
            descs[n_descs++] = {attn_base + sw.off_gate,    src.attn_gate, src.attn_gate_bytes};
            descs[n_descs++] = {attn_base + sw.off_ssm_out, src.ssm_out,   src.ssm_out_bytes};
        }
        if (!bounce_h2d_.upload_batch(descs, n_descs)) {
            gpu_fail("CUDA bounce-ring H2D upload failed on layer " + std::to_string(il));
        }
    } else {
        ggml_backend_tensor_set(sw.ffn_gate, src.ffn_gate, 0, src.ffn_gate_bytes);
        ggml_backend_tensor_set(sw.ffn_up,   src.ffn_up,   0, src.ffn_up_bytes);
        ggml_backend_tensor_set(sw.ffn_down, src.ffn_down, 0, src.ffn_down_bytes);
        if (src.is_text) {
            ggml_backend_tensor_set(sw.attn_raw, src.attn_q,      sw.off_q,        src.attn_q_bytes);
            ggml_backend_tensor_set(sw.attn_raw, src.attn_k,      sw.off_k,        src.attn_k_bytes);
            ggml_backend_tensor_set(sw.attn_raw, src.attn_v,      sw.off_v,        src.attn_v_bytes);
            ggml_backend_tensor_set(sw.attn_raw, src.attn_output, sw.off_attn_out, src.attn_output_bytes);
        } else {
            ggml_backend_tensor_set(sw.attn_raw, src.attn_qkv,  sw.off_qkv,     src.attn_qkv_bytes);
            ggml_backend_tensor_set(sw.attn_raw, src.attn_gate, sw.off_gate,    src.attn_gate_bytes);
            ggml_backend_tensor_set(sw.attn_raw, src.ssm_out,   sw.off_ssm_out, src.ssm_out_bytes);
        }
    }
    if (profile_) {
        if (!bounce_h2d_.ready) ggml_backend_synchronize(gpu_);
        prof_.h2d_stream_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        prof_.h2d_stream_bytes += bytes;
    }
}

ggml_tensor * BonsaiGpuBackend::build_gdn_layer(ggml_context * ctx, ggml_cgraph * gf, int il,
                                                ggml_tensor * h_in, size_t nt, bool record_rollback) {
    const auto & w = gpu_layers_[il];
    auto & gs = gpu_gdn_[il];
    const bool save_rb = (record_rollback && max_rollback_ > 0);

    ggml_tensor * normed = build_rms(ctx, h_in, w.attn_norm);
    ggml_tensor * rot = build_hadamard(ctx, normed, w_signs_5120_, false);

    ggml_tensor * qkv   = ggml_mul_mat(ctx, w.attn_qkv, rot);     // [10240, nt]
    ggml_tensor * z     = ggml_mul_mat(ctx, w.attn_gate, rot);    // [6144, nt]
    ggml_tensor * alpha = ggml_mul_mat(ctx, w.ssm_alpha, normed); // [48, nt]
    ggml_tensor * beta  = ggml_mul_mat(ctx, w.ssm_beta,  normed); // [48, nt]

    ggml_tensor * qkv_t = ggml_cont(ctx, ggml_transpose(ctx, qkv)); // [nt, 10240]
    // Hard SSA dependency: copy gs.conv -> gs.conv_prev BEFORE concatenating & updating gs.conv.
    ggml_tensor * prev_c = save_rb ? ggml_cpy(ctx, gs.conv, gs.conv_prev) : gs.conv;
    ggml_tensor * conv_win = ggml_concat(ctx, prev_c, qkv_t, 0);    // [3 + nt, 10240]
    ggml_tensor * new_conv = ggml_view_2d(ctx, conv_win, kBonsaiConvTaps - 1, kBonsaiGdnC,
                                          conv_win->nb[1], nt * sizeof(float));
    ggml_build_forward_expand(gf, ggml_cpy(ctx, new_conv, gs.conv));

    ggml_tensor * conv_out = ggml_silu(ctx, ggml_ssm_conv(ctx, conv_win, w.ssm_conv1d)); // [10240, nt]
    const size_t nb1 = ggml_row_size(GGML_TYPE_F32, kBonsaiGdnC);
    const size_t nb0_h = ggml_row_size(GGML_TYPE_F32, kBonsaiGdnD);

    ggml_tensor * qk_view = ggml_view_4d(ctx, conv_out, kBonsaiGdnD, 2 * kBonsaiGdnK, nt, 1,
                                         nb0_h, nb1, nb1 * nt, 0);
    ggml_tensor * qk_norm = ggml_l2_norm(ctx, qk_view, kBonsaiEps);
    ggml_tensor * q_gdn = ggml_view_4d(ctx, qk_norm, kBonsaiGdnD, kBonsaiGdnK, nt, 1,
                                       qk_norm->nb[1], qk_norm->nb[2], qk_norm->nb[3], 0);
    ggml_tensor * k_gdn = ggml_view_4d(ctx, qk_norm, kBonsaiGdnD, kBonsaiGdnK, nt, 1,
                                       qk_norm->nb[1], qk_norm->nb[2], qk_norm->nb[3],
                                       kBonsaiGdnK * qk_norm->nb[1]);
    ggml_tensor * v_gdn = ggml_view_4d(ctx, conv_out, kBonsaiGdnD, kBonsaiGdnH, nt, 1,
                                       nb0_h, nb1, nb1 * nt,
                                       ggml_row_size(GGML_TYPE_F32, 2 * kBonsaiGdnKdim));

    ggml_tensor * beta_sig = ggml_reshape_4d(ctx, ggml_sigmoid(ctx, beta), 1, kBonsaiGdnH, nt, 1);
    ggml_tensor * gate_raw = ggml_mul(ctx, ggml_softplus(ctx, ggml_add(ctx, alpha, w.ssm_dt_bias)), w.ssm_a);
    ggml_tensor * gate_4d  = ggml_reshape_4d(ctx, gate_raw, 1, kBonsaiGdnH, nt, 1);

    // Stash compact recurrence inputs (282 KiB/layer vs 15 MiB snapshots!) on GPU for bit-exact replay rollback.
    if (save_rb && nt > 1) {
        const size_t n_keep = nt - 1;
        ggml_build_forward_expand(gf, ggml_cpy(ctx,
            ggml_view_2d(ctx, qkv_t, n_keep, kBonsaiGdnC, qkv_t->nb[1], 0),
            ggml_view_2d(ctx, gs.rb_qkv, n_keep, kBonsaiGdnC, gs.rb_qkv->nb[1], 0)));
        ggml_build_forward_expand(gf, ggml_cpy(ctx,
            ggml_view_4d(ctx, q_gdn, kBonsaiGdnD, kBonsaiGdnK, n_keep, 1, q_gdn->nb[1], q_gdn->nb[2], q_gdn->nb[2] * n_keep, 0),
            ggml_view_4d(ctx, gs.rb_q, kBonsaiGdnD, kBonsaiGdnK, n_keep, 1, gs.rb_q->nb[1], gs.rb_q->nb[2], gs.rb_q->nb[2] * n_keep, 0)));
        ggml_build_forward_expand(gf, ggml_cpy(ctx,
            ggml_view_4d(ctx, k_gdn, kBonsaiGdnD, kBonsaiGdnK, n_keep, 1, k_gdn->nb[1], k_gdn->nb[2], k_gdn->nb[2] * n_keep, 0),
            ggml_view_4d(ctx, gs.rb_k, kBonsaiGdnD, kBonsaiGdnK, n_keep, 1, gs.rb_k->nb[1], gs.rb_k->nb[2], gs.rb_k->nb[2] * n_keep, 0)));
        ggml_build_forward_expand(gf, ggml_cpy(ctx,
            ggml_view_4d(ctx, v_gdn, kBonsaiGdnD, kBonsaiGdnH, n_keep, 1, v_gdn->nb[1], v_gdn->nb[2], v_gdn->nb[2] * n_keep, 0),
            ggml_view_4d(ctx, gs.rb_v, kBonsaiGdnD, kBonsaiGdnH, n_keep, 1, gs.rb_v->nb[1], gs.rb_v->nb[2], gs.rb_v->nb[2] * n_keep, 0)));
        ggml_build_forward_expand(gf, ggml_cpy(ctx,
            ggml_view_4d(ctx, gate_4d, 1, kBonsaiGdnH, n_keep, 1, gate_4d->nb[1], gate_4d->nb[2], gate_4d->nb[2] * n_keep, 0),
            ggml_view_4d(ctx, gs.rb_g, 1, kBonsaiGdnH, n_keep, 1, gs.rb_g->nb[1], gs.rb_g->nb[2], gs.rb_g->nb[2] * n_keep, 0)));
        ggml_build_forward_expand(gf, ggml_cpy(ctx,
            ggml_view_4d(ctx, beta_sig, 1, kBonsaiGdnH, n_keep, 1, beta_sig->nb[1], beta_sig->nb[2], beta_sig->nb[2] * n_keep, 0),
            ggml_view_4d(ctx, gs.rb_b, 1, kBonsaiGdnH, n_keep, 1, gs.rb_b->nb[1], gs.rb_b->nb[2], gs.rb_b->nb[2] * n_keep, 0)));
    }

    // Hard SSA dependency: copy gs.state -> gs.state_prev BEFORE ggml_gated_delta_net updates gs.state.
    ggml_tensor * prev_s = (save_rb && gpu_rb_state_) ? ggml_cpy(ctx, gs.state, gs.state_prev) : gs.state;
    ggml_tensor * gdn_res = ggml_gated_delta_net(ctx, q_gdn, k_gdn, v_gdn, gate_4d, beta_sig, prev_s, 1);
    const size_t y_bytes = ggml_row_size(GGML_TYPE_F32, kBonsaiGdnVdim * nt);
    ggml_tensor * gdn_y = ggml_view_4d(ctx, gdn_res, kBonsaiGdnD, kBonsaiGdnH, nt, 1,
                                       ggml_row_size(GGML_TYPE_F32, kBonsaiGdnD),
                                       ggml_row_size(GGML_TYPE_F32, kBonsaiGdnVdim),
                                       y_bytes, 0);
    ggml_tensor * gdn_final_s = ggml_view_4d(ctx, gdn_res, kBonsaiGdnD, kBonsaiGdnD, kBonsaiGdnH, 1,
                                             ggml_row_size(GGML_TYPE_F32, kBonsaiGdnD),
                                             ggml_row_size(GGML_TYPE_F32, kBonsaiGdnD * kBonsaiGdnD),
                                             ggml_row_size(GGML_TYPE_F32, GdnLayerState::kStateElems),
                                             y_bytes);
    ggml_build_forward_expand(gf, ggml_cpy(ctx, gdn_final_s, gs.state));

    ggml_tensor * z_4d = ggml_reshape_4d(ctx, z, kBonsaiGdnD, kBonsaiGdnH, nt, 1);
    ggml_tensor * y_norm = ggml_swiglu_split(ctx, z_4d, build_rms(ctx, gdn_y, w.ssm_norm));
    ggml_tensor * y_2d = ggml_reshape_2d(ctx, y_norm, kBonsaiGdnVdim, nt);

    ggml_tensor * rot_out = build_hadamard(ctx, y_2d, w_signs_6144_, /*gdn_grouped=*/true);
    ggml_tensor * attn_out = ggml_mul_mat(ctx, w.ssm_out, rot_out);
    ggml_tensor * post_attn = ggml_add(ctx, attn_out, h_in);
    return build_ffn(ctx, post_attn, w.post_attn_norm, w.ffn_gate, w.ffn_up, w.ffn_down, /*folded=*/true);
}

ggml_tensor * BonsaiGpuBackend::build_text_layer(ggml_context * ctx, ggml_cgraph * gf, int il,
                                                 ggml_tensor * h_in, size_t pos0, size_t nt) {
    const auto & w = gpu_layers_[il];
    auto & kv = gpu_text_[il];
    const size_t nkv = pos0 + nt;
    AttnWeights aw{w.attn_norm, w.attn_q, w.attn_k, w.attn_v, w.attn_output, w.attn_q_norm, w.attn_k_norm};
    ggml_tensor * post_attn = build_gated_attn(ctx, gf, h_in, aw, kv, nkv, nt, /*folded=*/true, /*kv_only=*/false);
    return build_ffn(ctx, post_attn, w.post_attn_norm, w.ffn_gate, w.ffn_up, w.ffn_down, /*folded=*/true);
}

void BonsaiGpuBackend::run_gpu_layer_chunk(int il_start, int il_end, size_t pos0, size_t nt, bool record_rollback) {
    // Host fallback for pos0 state only when max_vram_mib cannot fit 144 MiB state_prev on GPU.
    if (record_rollback && max_rollback_ > 0 && !gpu_rb_state_) {
        auto tp0 = std::chrono::steady_clock::now();
        if (profile_) { ggml_backend_synchronize(gpu_); tp0 = std::chrono::steady_clock::now(); }
        uint64_t bytes = 0;
        for (int il = il_start; il < il_end; ++il) {
            if (is_text_layer(il)) continue;
            auto & gs = gpu_gdn_[il];
            const size_t nb = GdnLayerState::kStateElems * sizeof(float);
            ggml_backend_tensor_get(gs.state, gs.host_state_prev.data(), 0, nb);
            bytes += nb;
        }
        if (profile_ && bytes > 0) {
            prof_.gdn_pos0_d2h_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
            prof_.gdn_pos0_d2h_bytes += bytes;
        }
    }

    const auto tb0 = std::chrono::steady_clock::now();
    const size_t n_layers = static_cast<size_t>(il_end - il_start);
    const size_t nodes = n_layers * 160 + 64;
    ggml_context * ctx = ggml_init({ggml_tensor_overhead() * nodes + ggml_graph_overhead_custom(nodes, false), nullptr, true});
    if (!ctx) gpu_fail("ggml_init failed on GPU layer chunk " + std::to_string(il_start));
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, nodes, false);

    ggml_tensor * h_in = ggml_view_2d(ctx, io_h_, kBonsaiD, nt, io_h_->nb[1], 0);
    ggml_tensor * h_cur = h_in;
    for (int il = il_start; il < il_end; ++il) {
        if (is_text_layer(il)) {
            h_cur = build_text_layer(ctx, gf, il, h_cur, pos0, nt);
        } else {
            h_cur = build_gdn_layer(ctx, gf, il, h_cur, nt, record_rollback);
        }
    }
    ggml_build_forward_expand(gf, ggml_cpy(ctx, h_cur, h_in));

    if (!ggml_gallocr_alloc_graph(galloc_, gf)) {
        ggml_free(ctx);
        gpu_fail("gallocr failed on GPU layer chunk " + std::to_string(il_start));
    }
    auto tc0 = std::chrono::steady_clock::now();
    const bool single_text = (n_layers == 1 && is_text_layer(il_start));
    if (profile_) {
        const double bdt = std::chrono::duration<double>(tc0 - tb0).count();
        if (single_text) prof_.text_build_s += bdt; else prof_.gdn_build_s += bdt;
        ggml_backend_synchronize(gpu_);
        tc0 = std::chrono::steady_clock::now();
    }
    const auto status = ggml_backend_graph_compute(gpu_, gf);
    ggml_free(ctx);
    if (status != GGML_STATUS_SUCCESS) {
        gpu_fail("graph compute failed on GPU layer chunk " + std::to_string(il_start));
    }
    if (profile_) {
        ggml_backend_synchronize(gpu_);
        const double cdt = std::chrono::duration<double>(std::chrono::steady_clock::now() - tc0).count();
        if (single_text) prof_.text_compute_s += cdt; else prof_.gdn_compute_s += cdt;
    }
}

void BonsaiGpuBackend::launch_gpu_layer_async(int il, size_t pos0, size_t nt, bool record_rollback,
                                              ggml_backend_event_t ev, ggml_context *& ctx_out) {
    // Host fallback for pos0 state when max_vram_mib cannot fit 144 MiB state_prev on GPU.
    if (record_rollback && max_rollback_ > 0 && !gpu_rb_state_ && !is_text_layer(il)) {
        auto tp0 = std::chrono::steady_clock::now();
        if (profile_) { ggml_backend_synchronize(gpu_); tp0 = std::chrono::steady_clock::now(); }
        auto & gs = gpu_gdn_[il];
        const size_t nb = GdnLayerState::kStateElems * sizeof(float);
        ggml_backend_tensor_get(gs.state, gs.host_state_prev.data(), 0, nb);
        if (profile_) {
            prof_.gdn_pos0_d2h_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
            prof_.gdn_pos0_d2h_bytes += nb;
        }
    }

    const auto tb0 = std::chrono::steady_clock::now();
    const size_t nodes = 224;
    ggml_context * ctx = ggml_init({ggml_tensor_overhead() * nodes + ggml_graph_overhead_custom(nodes, false), nullptr, true});
    if (!ctx) gpu_fail("ggml_init failed on async GPU layer " + std::to_string(il));
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, nodes, false);

    ggml_tensor * h_in = ggml_view_2d(ctx, io_h_, kBonsaiD, nt, io_h_->nb[1], 0);
    ggml_tensor * h_cur = is_text_layer(il)
        ? build_text_layer(ctx, gf, il, h_in, pos0, nt)
        : build_gdn_layer(ctx, gf, il, h_in, nt, record_rollback);
    ggml_build_forward_expand(gf, ggml_cpy(ctx, h_cur, h_in));

    if (!ggml_gallocr_alloc_graph(galloc_, gf)) {
        ggml_free(ctx);
        gpu_fail("gallocr failed on async GPU layer " + std::to_string(il));
    }
    if (profile_) {
        const double bdt = std::chrono::duration<double>(std::chrono::steady_clock::now() - tb0).count();
        if (is_text_layer(il)) prof_.text_build_s += bdt; else prof_.gdn_build_s += bdt;
    }
    const auto status = ggml_backend_graph_compute_async(gpu_, gf);
    if (status != GGML_STATUS_SUCCESS) {
        ggml_backend_synchronize(gpu_);
        ggml_free(ctx);
        gpu_fail("async graph compute failed on GPU layer " + std::to_string(il));
    }
    ggml_backend_event_record(ev, gpu_);
    ctx_out = ctx;
}

void BonsaiGpuBackend::run_gpu_head(size_t nt, size_t rows_out, int32_t * out_ids, float * out_logits) {
    const size_t nodes = 64;
    ggml_context * ctx = ggml_init({ggml_tensor_overhead() * nodes + ggml_graph_overhead_custom(nodes, false), nullptr, true});
    if (!ctx) gpu_fail("ggml_init failed on GPU output head");
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, nodes, false);

    // When MTP is enabled, compute output_norm for ALL `nt` rows so MTP KV-catchup has every h_nextn[pos0..pos0+nt-1].
    const size_t norm_rows = mtp_ready_ ? nt : rows_out;
    const size_t norm_start = nt - norm_rows;
    ggml_tensor * h_src = ggml_view_2d(ctx, io_h_, kBonsaiD, norm_rows, io_h_->nb[1], norm_start * io_h_->nb[1]);
    ggml_tensor * normed_all = build_rms(ctx, h_src, w_output_norm_);

    if (mtp_ready_) {
        ggml_tensor * h_nextn_dst = ggml_view_2d(ctx, io_h_nextn_, kBonsaiD, norm_rows, io_h_nextn_->nb[1], 0);
        ggml_build_forward_expand(gf, ggml_cpy(ctx, normed_all, h_nextn_dst));
    }

    ggml_tensor * logits_out = nullptr;
    if (rows_out > 0) {
        ggml_tensor * normed_tail = (rows_out == norm_rows)
            ? normed_all
            : ggml_view_2d(ctx, normed_all, kBonsaiD, rows_out, normed_all->nb[1], (norm_rows - rows_out) * normed_all->nb[1]);
        ggml_tensor * rot = build_hadamard(ctx, normed_tail, w_signs_5120_, false);
        ggml_tensor * logits = ggml_mul_mat(ctx, w_output_, rot); // [248320, rows_out]
        if (io_logits_) {
            ggml_tensor * dst = ggml_view_2d(ctx, io_logits_, kBonsaiVocab, rows_out, io_logits_->nb[1], 0);
            ggml_build_forward_expand(gf, ggml_cpy(ctx, logits, dst));
            logits_out = io_logits_;
        } else if (out_logits) {
            ggml_build_forward_expand(gf, logits);
            ggml_set_output(logits);
            logits_out = logits;
        }
        if (gpu_supports_argmax_) {
            // Compute greedy argmax on GPU (4..32 bytes PCIe copy instead of 8 MiB!)
            ggml_tensor * argmax = ggml_argmax(ctx, logits);
            ggml_tensor * arg_dst = ggml_view_1d(ctx, io_argmax_, rows_out, 0);
            ggml_build_forward_expand(gf, ggml_cpy(ctx, argmax, arg_dst));
        }
    }

    if (!ggml_gallocr_alloc_graph(galloc_, gf)) {
        ggml_free(ctx);
        gpu_fail("gallocr failed on GPU output head");
    }
    const auto status = ggml_backend_graph_compute(gpu_, gf);
    if (status != GGML_STATUS_SUCCESS) {
        ggml_free(ctx);
        gpu_fail("graph compute failed on GPU output head");
    }

    if (rows_out > 0 && out_logits) {
        ggml_backend_tensor_get(logits_out, out_logits, 0, rows_out * kBonsaiVocab * sizeof(float));
    }
    ggml_free(ctx);

    if (mtp_ready_) {
        ggml_backend_tensor_get(io_h_nextn_, batch_h_nextn_.data(), 0, nt * kBonsaiD * sizeof(float));
        last_h_count_ = nt;
    }

    if (rows_out > 0) {
        if (gpu_supports_argmax_) {
            ggml_backend_tensor_get(io_argmax_, out_ids, 0, rows_out * sizeof(int32_t));
        } else {
            float * lp = out_logits;
            if (!lp) {
                if (host_logits_tmp_.size() < rows_out * kBonsaiVocab) {
                    host_logits_tmp_.resize(std::max(max_rollback_, rows_out) * kBonsaiVocab);
                }
                lp = host_logits_tmp_.data();
                ggml_backend_tensor_get(io_logits_, lp, 0, rows_out * kBonsaiVocab * sizeof(float));
            }
            for (size_t r = 0; r < rows_out; ++r) {
                const float * row = lp + r * kBonsaiVocab;
                int32_t best = 0;
                float best_v = row[0];
                for (size_t v = 1; v < kBonsaiVocab; ++v) {
                    if (row[v] > best_v) {
                        best_v = row[v];
                        best = static_cast<int32_t>(v);
                    }
                }
                out_ids[r] = best;
            }
        }
    }
}

// Batched MTP KV-only catchup pass: populates mtp_kv_ cells [mtp_n_past_ .. pos0 + nt - 2]
// using (tok_embd[p+1], h_nextn[p]) so draft_mtp attends over genuine prompt/accepted KV history!
void BonsaiGpuBackend::sync_mtp_kv(size_t pos0, size_t nt, const float * tile_embds) {
    if (!mtp_ready_ || !tile_embds) return;
    const size_t new_n_past = pos0 + nt;
    if (new_n_past < 2) {
        // Only 1 token total so far: save h_nextn[0] as anchor, mtp_n_past_ stays 0.
        std::memcpy(last_h_nextn_.data(), batch_h_nextn_.data(), kBonsaiD * sizeof(float));
        has_prev_h_ = false;
        return;
    }

    // Target KV end is new_n_past - 1 (positions 0 .. new_n_past - 2).
    // For tile [pos0 .. pos0+nt-1]:
    //  - If pos0 > 0 and mtp_n_past_ == pos0 - 1, pair (tile_embds[0], prev_h_nextn_) at p = pos0 - 1
    //  - Plus pairs (tile_embds[t], batch_h_nextn_[t-1]) for t = 1 .. nt-1 at p = pos0 + t - 1
    const size_t start_p = (pos0 > 0 && has_prev_h_) ? (pos0 - 1) : pos0;
    const size_t end_p = new_n_past - 1; // exclusive
    const size_t count = (end_p > start_p) ? (end_p - start_p) : 0;

    if (count > 0 && start_p == mtp_n_past_) {
        float * e_batch = host_mtp_e_tmp_.data();
        float * h_batch = host_mtp_h_tmp_.data();
        for (size_t i = 0; i < count; ++i) {
            const size_t p = start_p + i; // KV cell position
            const size_t embd_idx = (p + 1) - pos0; // in 0 .. nt-1
            std::memcpy(e_batch + i * kBonsaiD, tile_embds + embd_idx * kBonsaiD, kBonsaiD * sizeof(float));
            if (p + 1 == pos0) {
                std::memcpy(h_batch + i * kBonsaiD, prev_h_nextn_.data(), kBonsaiD * sizeof(float));
            } else {
                const size_t h_idx = p - pos0;
                std::memcpy(h_batch + i * kBonsaiD, batch_h_nextn_.data() + h_idx * kBonsaiD, kBonsaiD * sizeof(float));
            }
        }

        ggml_backend_tensor_set(io_mtp_embd_, e_batch, 0, count * kBonsaiD * sizeof(float));
        ggml_backend_tensor_set(io_mtp_h_,    h_batch, 0, count * kBonsaiD * sizeof(float));
        upload_attn_meta(start_p, count, /*upload_mask=*/false);

        const size_t nodes = 128;
        ggml_context * ctx = ggml_init({ggml_tensor_overhead() * nodes + ggml_graph_overhead_custom(nodes, false), nullptr, true});
        if (!ctx) gpu_fail("ggml_init failed on MTP KV-catchup");
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, nodes, false);

        ggml_tensor * e_in = ggml_view_2d(ctx, io_mtp_embd_, kBonsaiD, count, io_mtp_embd_->nb[1], 0);
        ggml_tensor * h_in = ggml_view_2d(ctx, io_mtp_h_,    kBonsaiD, count, io_mtp_h_->nb[1], 0);
        ggml_tensor * e_norm = build_rms(ctx, e_in, mtp_w_.enorm);
        ggml_tensor * h_norm = build_rms(ctx, h_in, mtp_w_.hnorm);
        ggml_tensor * cat = ggml_concat(ctx, e_norm, h_norm, 0);
        ggml_tensor * cur = ggml_mul_mat(ctx, mtp_w_.eh_proj, cat);

        AttnWeights aw{mtp_w_.attn_norm, mtp_w_.attn_q, mtp_w_.attn_k, mtp_w_.attn_v,
                       mtp_w_.attn_output, mtp_w_.attn_q_norm, mtp_w_.attn_k_norm};
        build_gated_attn(ctx, gf, cur, aw, mtp_kv_, start_p + count, count, /*folded=*/false, /*kv_only=*/true);

        if (!ggml_gallocr_alloc_graph(galloc_, gf)) {
            ggml_free(ctx);
            gpu_fail("gallocr failed on MTP KV-catchup");
        }
        const auto status = ggml_backend_graph_compute(gpu_, gf);
        ggml_free(ctx);
        if (status != GGML_STATUS_SUCCESS) gpu_fail("graph compute failed on MTP KV-catchup");

        mtp_n_past_ = end_p;
    }

    std::memcpy(last_h_nextn_.data(), batch_h_nextn_.data() + (nt - 1) * kBonsaiD, kBonsaiD * sizeof(float));
}

void BonsaiGpuBackend::forward_and_project(size_t pos0, size_t nt, float * h_host,
                                           const float * tile_embds,
                                           size_t rows_out, int32_t * out_ids, float * out_logits,
                                           bool record_rollback,
                                           const std::function<void(int, const float *, size_t)> & on_layer) {
    if (!gpu_) gpu_fail("GPU backend is not initialized");
    if (pos0 != n_past_ || nt == 0 || nt > max_tile_ || rows_out > nt ||
        (rows_out > 0 && rows_out > std::max(max_rollback_, size_t(1))) ||
        (record_rollback && max_rollback_ > 0 && nt > max_rollback_) ||
        pos0 + nt > n_ctx_) {
        gpu_fail("invalid forward_and_project arguments");
    }

    // Preserve previous anchor h_nextn[pos0 - 1] before running this tile (for MTP KV-catchup & full-batch rollback).
    if (mtp_ready_ && pos0 > 0) {
        std::memcpy(prev_h_nextn_.data(), last_h_nextn_.data(), kBonsaiD * sizeof(float));
        has_prev_h_ = true;
    } else {
        has_prev_h_ = false;
    }

    ggml_backend_tensor_set(io_h_, h_host, 0, nt * kBonsaiD * sizeof(float));
    if (first_gpu_layer_ < int(kBonsaiTrunk)) {
        // Upload attention positions/cells/causal mask once per tile for all GPU Text layers.
        upload_attn_meta(pos0, nt);
    }
    std::vector<float> tap_row;
    if (on_layer) tap_row.resize(nt * kBonsaiD);

    // 1. Streamed host-resident layers [first_gpu_layer_ .. n_cpu_layers_ - 1].
    //    When double_buf_stream_ is enabled, overlap H2D of layer il+1 (into slot (il+1)&1) with
    //    asynchronous GPU compute of layer il (reading slot il&1), hiding streamed GPU compute!
    const int res_start = std::max(first_gpu_layer_, n_cpu_layers_);
    if (double_buf_stream_ && first_gpu_layer_ < res_start) {
        upload_stream_layer(first_gpu_layer_, /*sync_gpu=*/true);
        for (int il = first_gpu_layer_; il < res_start; ++il) {
            ggml_backend_event_t ev = stream_ev_[il & 1];
            ggml_context * ctx_cur = nullptr;
            launch_gpu_layer_async(il, pos0, nt, record_rollback, ev, ctx_cur);
            struct AsyncCtxGuard {
                ggml_context *& c;
                ggml_backend_event_t e;
                ~AsyncCtxGuard() {
                    if (c) {
                        if (e) ggml_backend_event_synchronize(e);
                        ggml_free(c);
                        c = nullptr;
                    }
                }
            } guard{ctx_cur, ev};

            if (il + 1 < res_start) {
                // Slot ((il+1)&1) is already idle (synchronized on the previous iteration).
                upload_stream_layer(il + 1, /*sync_gpu=*/false);
            }
            const auto tw0 = std::chrono::steady_clock::now();
            ggml_backend_event_synchronize(ev);
            if (profile_) {
                const double wdt = std::chrono::duration<double>(std::chrono::steady_clock::now() - tw0).count();
                if (is_text_layer(il)) prof_.text_compute_s += wdt; else prof_.gdn_compute_s += wdt;
            }
            ggml_free(ctx_cur);
            ctx_cur = nullptr;

            if (on_layer) {
                ggml_backend_tensor_get(io_h_, tap_row.data(), 0, nt * kBonsaiD * sizeof(float));
                on_layer(il, tap_row.data(), nt);
            }
        }
    } else {
        for (int il = first_gpu_layer_; il < res_start; ++il) {
            upload_stream_layer(il, /*sync_gpu=*/true);
            run_gpu_layer_chunk(il, il + 1, pos0, nt, record_rollback);
            if (on_layer) {
                ggml_backend_tensor_get(io_h_, tap_row.data(), 0, nt * kBonsaiD * sizeof(float));
                on_layer(il, tap_row.data(), nt);
            }
        }
    }

    // 2. Permanently resident GPU layers [res_start .. 63]: single-layer graphs guarantee 0.000e+00
    // bit-exact parity between production decode and residual-tapped rollback verification while
    // keeping peak ggml_gallocr scratch minimal (~0.5% graph build+alloc share).
    for (int il = res_start; il < int(kBonsaiTrunk); ++il) {
        run_gpu_layer_chunk(il, il + 1, pos0, nt, record_rollback);
        if (on_layer) {
            ggml_backend_tensor_get(io_h_, tap_row.data(), 0, nt * kBonsaiD * sizeof(float));
            on_layer(il, tap_row.data(), nt);
        }
    }

    if (rows_out > 0 || mtp_ready_) {
        const auto th0 = std::chrono::steady_clock::now();
        run_gpu_head(nt, rows_out, out_ids, out_logits);
        if (profile_) {
            ggml_backend_synchronize(gpu_);
            prof_.head_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - th0).count();
        }
    }
    if (mtp_ready_) {
        const auto tm0 = std::chrono::steady_clock::now();
        sync_mtp_kv(pos0, nt, tile_embds);
        if (profile_) {
            ggml_backend_synchronize(gpu_);
            prof_.mtp_sync_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - tm0).count();
        }
    }
    if (profile_) {
        prof_.forward_calls += 1;
        prof_.forward_tokens += nt;
    }
    n_past_ += nt;
    last_batch_ = nt;
    if (record_rollback && max_rollback_ > 0) {
        rb_pos0_ = int64_t(pos0);
        rb_nt_ = nt;
    } else {
        rb_pos0_ = -1;
        rb_nt_ = 0;
    }
}

bool BonsaiGpuBackend::can_rollback(size_t n_drop) const noexcept {
    if (!gpu_ || n_drop == 0) return true;
    if (max_rollback_ == 0 || rb_pos0_ < 0 || n_drop > last_batch_ || n_drop > n_past_) return false;
    const int64_t target_pos = int64_t(n_past_ - n_drop);
    return target_pos >= rb_pos0_ && target_pos < rb_pos0_ + int64_t(rb_nt_);
}

bool BonsaiGpuBackend::rollback(size_t n_drop) {
    if (!can_rollback(n_drop)) return false;
    if (!gpu_ || n_drop == 0) return true;
    const auto tr0 = std::chrono::steady_clock::now();
    const int64_t target_pos = int64_t(n_past_ - n_drop);
    const size_t k = static_cast<size_t>(target_pos - rb_pos0_); // 0 <= k < rb_nt_

    std::vector<int> gdn_ids;
    gdn_ids.reserve(48);
    for (int il = first_gpu_layer_; il < int(kBonsaiTrunk); ++il) {
        if (!is_text_layer(il)) gdn_ids.push_back(il);
    }

    if (!gpu_rb_state_) {
        for (int il : gdn_ids) {
            auto & gs = gpu_gdn_[il];
            ggml_backend_tensor_set(gs.state, gs.host_state_prev.data(), 0,
                                    GdnLayerState::kStateElems * sizeof(float));
        }
    }

    // Replay k accepted tokens (0..6) from state_prev/conv_prev on GPU in 8-layer chunks (~5 ms total!).
    constexpr size_t kChunk = 8;
    for (size_t idx = 0; idx < gdn_ids.size(); idx += kChunk) {
        const size_t end = std::min(idx + kChunk, gdn_ids.size());
        const size_t nodes = (end - idx) * 24 + 16;
        ggml_context * ctx = ggml_init({ggml_tensor_overhead() * nodes + ggml_graph_overhead_custom(nodes, false), nullptr, true});
        if (!ctx) gpu_fail("ggml_init failed during GPU GDN rollback replay");
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, nodes, false);

        for (size_t i = idx; i < end; ++i) {
            auto & gs = gpu_gdn_[gdn_ids[i]];
            if (k == 0) {
                ggml_build_forward_expand(gf, ggml_cpy(ctx, gs.conv_prev, gs.conv));
                if (gpu_rb_state_) {
                    ggml_build_forward_expand(gf, ggml_cpy(ctx, gs.state_prev, gs.state));
                }
            } else {
                ggml_tensor * qkv_k = ggml_view_2d(ctx, gs.rb_qkv, k, kBonsaiGdnC, gs.rb_qkv->nb[1], 0);
                ggml_tensor * cw_k  = ggml_concat(ctx, gs.conv_prev, qkv_k, 0);
                ggml_tensor * nc_k  = ggml_view_2d(ctx, cw_k, kBonsaiConvTaps - 1, kBonsaiGdnC,
                                                   cw_k->nb[1], k * sizeof(float));
                ggml_build_forward_expand(gf, ggml_cpy(ctx, nc_k, gs.conv));

                ggml_tensor * q_k = ggml_view_4d(ctx, gs.rb_q, kBonsaiGdnD, kBonsaiGdnK, k, 1,
                                                 gs.rb_q->nb[1], gs.rb_q->nb[2], gs.rb_q->nb[2] * k, 0);
                ggml_tensor * k_k = ggml_view_4d(ctx, gs.rb_k, kBonsaiGdnD, kBonsaiGdnK, k, 1,
                                                 gs.rb_k->nb[1], gs.rb_k->nb[2], gs.rb_k->nb[2] * k, 0);
                ggml_tensor * v_k = ggml_view_4d(ctx, gs.rb_v, kBonsaiGdnD, kBonsaiGdnH, k, 1,
                                                 gs.rb_v->nb[1], gs.rb_v->nb[2], gs.rb_v->nb[2] * k, 0);
                ggml_tensor * g_k = ggml_view_4d(ctx, gs.rb_g, 1, kBonsaiGdnH, k, 1,
                                                 gs.rb_g->nb[1], gs.rb_g->nb[2], gs.rb_g->nb[2] * k, 0);
                ggml_tensor * b_k = ggml_view_4d(ctx, gs.rb_b, 1, kBonsaiGdnH, k, 1,
                                                 gs.rb_b->nb[1], gs.rb_b->nb[2], gs.rb_b->nb[2] * k, 0);
                ggml_tensor * base_s = gpu_rb_state_ ? gs.state_prev : gs.state;
                ggml_tensor * gdn_k = ggml_gated_delta_net(ctx, q_k, k_k, v_k, g_k, b_k, base_s, 1);
                const size_t y_bytes = ggml_row_size(GGML_TYPE_F32, kBonsaiGdnVdim * k);
                ggml_tensor * final_s = ggml_view_4d(ctx, gdn_k, kBonsaiGdnD, kBonsaiGdnD, kBonsaiGdnH, 1,
                                                     ggml_row_size(GGML_TYPE_F32, kBonsaiGdnD),
                                                     ggml_row_size(GGML_TYPE_F32, kBonsaiGdnD * kBonsaiGdnD),
                                                     ggml_row_size(GGML_TYPE_F32, GdnLayerState::kStateElems),
                                                     y_bytes);
                ggml_build_forward_expand(gf, ggml_cpy(ctx, final_s, gs.state));
            }
        }

        if (!ggml_gallocr_alloc_graph(galloc_, gf)) {
            ggml_free(ctx);
            gpu_fail("gallocr failed during GPU GDN rollback replay");
        }
        const auto status = ggml_backend_graph_compute(gpu_, gf);
        ggml_free(ctx);
        if (status != GGML_STATUS_SUCCESS) {
            gpu_fail("graph compute failed during GPU GDN rollback replay");
        }
    }

    n_past_ = static_cast<size_t>(target_pos);
    last_batch_ -= n_drop;
    rb_nt_ = k;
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
    if (profile_) {
        ggml_backend_synchronize(gpu_);
        prof_.rollback_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - tr0).count();
        prof_.rollback_calls += 1;
    }
    return true;
}

int BonsaiGpuBackend::draft_mtp(size_t anchor_pos, const float * anchor_embd, int k,
                                int32_t * out_tokens,
                                const std::function<bool(int32_t, float *)> & embed_fn) {
    if (!gpu_ || !mtp_ready_ || k <= 0 || !anchor_embd || !out_tokens) return 0;
    // Refuse to draft if MTP KV cache is out of sync with anchor_pos!
    if (mtp_n_past_ != anchor_pos) return 0;
    const int max_steps = (max_rollback_ > 1) ? int(max_rollback_ - 1) : 0;
    const int steps = std::min(k, max_steps);
    if (steps <= 0 || anchor_pos + size_t(steps) >= n_ctx_) return 0;
    const auto td0 = std::chrono::steady_clock::now();

    std::vector<float> cur_embd(anchor_embd, anchor_embd + kBonsaiD);
    // Upload initial anchor hidden state once; each step updates io_mtp_h_ in-place on GPU.
    ggml_backend_tensor_set(io_mtp_h_, last_h_nextn_.data(), 0, kBonsaiD * sizeof(float));

    for (int s = 0; s < steps; ++s) {
        const size_t pos = anchor_pos + size_t(s);
        const size_t nkv = pos + 1;

        ggml_backend_tensor_set(io_mtp_embd_, cur_embd.data(), 0, kBonsaiD * sizeof(float));
        upload_attn_meta(pos, 1);

        const size_t nodes = 256;
        ggml_context * ctx = ggml_init({ggml_tensor_overhead() * nodes + ggml_graph_overhead_custom(nodes, false), nullptr, true});
        if (!ctx) gpu_fail("ggml_init failed on MTP block 64");
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, nodes, false);

        ggml_tensor * e_in = ggml_view_2d(ctx, io_mtp_embd_, kBonsaiD, 1, io_mtp_embd_->nb[1], 0);
        ggml_tensor * h_in = ggml_view_2d(ctx, io_mtp_h_,    kBonsaiD, 1, io_mtp_h_->nb[1], 0);
        ggml_tensor * e_norm = build_rms(ctx, e_in, mtp_w_.enorm);
        ggml_tensor * h_norm = build_rms(ctx, h_in, mtp_w_.hnorm);
        ggml_tensor * cat = ggml_concat(ctx, e_norm, h_norm, 0);
        ggml_tensor * cur = ggml_mul_mat(ctx, mtp_w_.eh_proj, cat);

        AttnWeights aw{mtp_w_.attn_norm, mtp_w_.attn_q, mtp_w_.attn_k, mtp_w_.attn_v,
                       mtp_w_.attn_output, mtp_w_.attn_q_norm, mtp_w_.attn_k_norm};
        ggml_tensor * post_attn = build_gated_attn(ctx, gf, cur, aw, mtp_kv_, nkv, 1, /*folded=*/false, /*kv_only=*/false);
        ggml_tensor * m_out = build_ffn(ctx, post_attn, mtp_w_.post_attn_norm,
                                        mtp_w_.ffn_gate, mtp_w_.ffn_up, mtp_w_.ffn_down, /*folded=*/false);
        ggml_tensor * h_head = build_rms(ctx, m_out, mtp_w_.shared_head_norm);
        if (s + 1 < steps) {
            ggml_build_forward_expand(gf, ggml_cpy(ctx, h_head, h_in));
        }

        ggml_tensor * rot_head = build_hadamard(ctx, h_head, w_signs_5120_, false);
        ggml_tensor * logits = ggml_mul_mat(ctx, w_output_, rot_head);
        if (gpu_supports_argmax_) {
            ggml_tensor * argmax = ggml_argmax(ctx, logits);
            ggml_tensor * arg_dst = ggml_view_1d(ctx, io_argmax_, 1, 0);
            ggml_build_forward_expand(gf, ggml_cpy(ctx, argmax, arg_dst));
        } else {
            ggml_tensor * dst_l = ggml_view_2d(ctx, io_logits_, kBonsaiVocab, 1, io_logits_->nb[1], 0);
            ggml_build_forward_expand(gf, ggml_cpy(ctx, logits, dst_l));
        }

        if (!ggml_gallocr_alloc_graph(galloc_, gf)) {
            ggml_free(ctx);
            gpu_fail("gallocr failed on MTP block 64");
        }
        const auto status = ggml_backend_graph_compute(gpu_, gf);
        ggml_free(ctx);
        if (status != GGML_STATUS_SUCCESS) gpu_fail("graph compute failed on MTP block 64");

        int32_t best_id = 0;
        if (gpu_supports_argmax_) {
            ggml_backend_tensor_get(io_argmax_, &best_id, 0, sizeof(best_id));
        } else {
            if (host_logits_tmp_.size() < kBonsaiVocab) host_logits_tmp_.resize(kBonsaiVocab);
            ggml_backend_tensor_get(io_logits_, host_logits_tmp_.data(), 0, kBonsaiVocab * sizeof(float));
            float best_v = host_logits_tmp_[0];
            for (size_t v = 1; v < kBonsaiVocab; ++v) {
                if (host_logits_tmp_[v] > best_v) {
                    best_v = host_logits_tmp_[v];
                    best_id = static_cast<int32_t>(v);
                }
            }
        }
        out_tokens[s] = best_id;

        if (s + 1 < steps) {
            if (!embed_fn(best_id, cur_embd.data())) return s + 1;
        }
    }
    // Note: draft tokens are speculative; mtp_n_past_ stays at anchor_pos so the upcoming
    // target verification batch overwrites cells anchor_pos.. with true trunk hidden states!
    if (profile_) {
        ggml_backend_synchronize(gpu_);
        prof_.mtp_draft_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
        prof_.draft_calls += 1;
    }
    return steps;
}

} // namespace wayra_bonsai
