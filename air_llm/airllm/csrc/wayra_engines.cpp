// Native consolidated C++ compute engines for WayraLLM (OLMoE & Muse Glimmer).
// Compiles directly against GGML for zero-Python-overhead layer evaluation.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

// ============================================================================
// OLMoE 1B-7B Fused Pipeline Engine
// ============================================================================

namespace olmoe {
constexpr int width = 2048, head = 128, nheads = 16, n_ff = 1024, n_expert = 64, n_expert_used = 8;
enum Weight {
    W_ATTN_NORM, W_Q, W_K, W_V, W_O, W_QN, W_KN,
    W_FFN_NORM, W_GATE_INP, W_UP_EXPS, W_GATE_EXPS, W_DOWN_EXPS,
    W_COUNT
};

struct PipelineLayer {
    ggml_context * weights = nullptr;
    ggml_backend_buffer_t weight_buf = nullptr;
    std::array<ggml_tensor *, W_COUNT> w{};
};

struct PipelineSession {
    ggml_backend_t backend = nullptr;
    std::vector<PipelineLayer> layers;

    ggml_context * ctx = nullptr;
    ggml_cgraph * graph = nullptr;
    ggml_backend_buffer_t scratch = nullptr;

    ggml_tensor * input = nullptr;
    ggml_tensor * output = nullptr;
    ggml_tensor * pos = nullptr;
    ggml_tensor * mask = nullptr;
    bool initialized = false;
};
}

extern "C" void * wayra_olmoe_pipeline_init(const char * plugins, bool use_gpu) {
    ggml_backend_load_all_from_path(plugins);
    auto dev_type = use_gpu ? GGML_BACKEND_DEVICE_TYPE_GPU : GGML_BACKEND_DEVICE_TYPE_CPU;
    auto backend = ggml_backend_init_by_type(dev_type, nullptr);
    if (!backend) return nullptr;

    auto p = new olmoe::PipelineSession();
    p->backend = backend;
    return p;
}

extern "C" int wayra_olmoe_pipeline_add_layer(void * pipe_handle, void * const * packed, const size_t * bytes, const int * types) {
    if (!pipe_handle) return 1;
    auto p = static_cast<olmoe::PipelineSession *>(pipe_handle);

    olmoe::PipelineLayer layer;
    layer.weights = ggml_init({ggml_tensor_overhead() * olmoe::W_COUNT + 1024, nullptr, true});

    for (int i = 0; i < olmoe::W_COUNT; ++i) {
        const auto type = static_cast<ggml_type>(types[i]);
        switch (i) {
            case olmoe::W_ATTN_NORM:
            case olmoe::W_FFN_NORM:
            case olmoe::W_QN:
            case olmoe::W_KN:
                layer.w[i] = ggml_new_tensor_1d(layer.weights, type, olmoe::width);
                break;
            case olmoe::W_GATE_INP:
                layer.w[i] = ggml_new_tensor_2d(layer.weights, type, olmoe::width, olmoe::n_expert);
                break;
            case olmoe::W_Q:
            case olmoe::W_K:
            case olmoe::W_V:
            case olmoe::W_O:
                layer.w[i] = ggml_new_tensor_2d(layer.weights, type, olmoe::width, olmoe::width);
                break;
            case olmoe::W_UP_EXPS:
            case olmoe::W_GATE_EXPS:
                layer.w[i] = ggml_new_tensor_3d(layer.weights, type, olmoe::width, olmoe::n_ff, olmoe::n_expert);
                break;
            case olmoe::W_DOWN_EXPS:
                layer.w[i] = ggml_new_tensor_3d(layer.weights, type, olmoe::n_ff, olmoe::width, olmoe::n_expert);
                break;
            default:
                ggml_free(layer.weights);
                return 2;
        }
    }

    layer.weight_buf = ggml_backend_alloc_ctx_tensors(layer.weights, p->backend);
    if (!layer.weight_buf) {
        ggml_free(layer.weights);
        return 3;
    }

    for (int i = 0; i < olmoe::W_COUNT; ++i) {
        ggml_backend_tensor_set(layer.w[i], packed[i], 0, bytes[i]);
    }

    p->layers.push_back(layer);
    return 0;
}

extern "C" int wayra_olmoe_pipeline_build(void * pipe_handle) {
    if (!pipe_handle) return 1;
    auto p = static_cast<olmoe::PipelineSession *>(pipe_handle);
    const int num_layers = p->layers.size();
    if (num_layers == 0) return 2;

    const size_t graph_cap = 512 * num_layers;
    p->ctx = ggml_init({ggml_tensor_overhead() * graph_cap + ggml_graph_overhead_custom(graph_cap, false), nullptr, true});
    auto ctx = p->ctx;

    p->input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, olmoe::width, 1);
    p->pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    p->mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, 1);

    auto cur = p->input;

    for (int l = 0; l < num_layers; ++l) {
        const auto & lay = p->layers[l];

        auto norm = [&](ggml_tensor * x, olmoe::Weight wt, float eps = 1e-5f) {
            return ggml_mul(ctx, ggml_rms_norm(ctx, x, eps), lay.w[wt]);
        };

        auto x = norm(cur, olmoe::W_ATTN_NORM);
        auto q = norm(ggml_mul_mat(ctx, lay.w[olmoe::W_Q], x), olmoe::W_QN);
        auto k = norm(ggml_mul_mat(ctx, lay.w[olmoe::W_K], x), olmoe::W_KN);
        auto v = ggml_mul_mat(ctx, lay.w[olmoe::W_V], x);

        q = ggml_reshape_3d(ctx, q, olmoe::head, olmoe::nheads, 1);
        k = ggml_reshape_3d(ctx, k, olmoe::head, olmoe::nheads, 1);
        v = ggml_reshape_3d(ctx, v, olmoe::head, olmoe::nheads, 1);

        auto rope = [&](ggml_tensor * a) {
            return ggml_rope_ext(ctx, a, p->pos, nullptr, olmoe::head, GGML_ROPE_TYPE_NORMAL, 0,
                                 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        };
        q = rope(q);
        k = rope(k);

        auto permute = [&](ggml_tensor * a) { return ggml_permute(ctx, a, 0, 2, 1, 3); };
        auto scores = ggml_mul_mat(ctx, permute(k), permute(q));
        auto prob = ggml_soft_max_ext(ctx, scores, p->mask, 1.0f/std::sqrt(float(olmoe::head)), 0.0f);
        auto trans_v = ggml_cont(ctx, ggml_transpose(ctx, permute(v)));
        auto attend = ggml_cont_2d(ctx, permute(ggml_mul_mat(ctx, trans_v, prob)), olmoe::width, 1);

        auto attn_out = ggml_mul_mat(ctx, lay.w[olmoe::W_O], attend);
        auto ffn_inp = ggml_add(ctx, cur, attn_out);

        auto moe_in = norm(ffn_inp, olmoe::W_FFN_NORM);

        auto logits = ggml_mul_mat(ctx, lay.w[olmoe::W_GATE_INP], moe_in);
        auto probs = ggml_soft_max(ctx, logits);
        auto selected_experts = ggml_argsort_top_k(ctx, probs, olmoe::n_expert_used);
        auto weights = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, olmoe::n_expert, 1), selected_experts);

        weights = ggml_reshape_2d(ctx, weights, olmoe::n_expert_used, 1);
        auto weights_sum = ggml_sum_rows(ctx, weights);
        weights_sum = ggml_clamp(ctx, weights_sum, 6.103515625e-5f, INFINITY);
        weights = ggml_div(ctx, weights, weights_sum);

        ggml_tensor * moe_out = nullptr;
        for (int idx = 0; idx < olmoe::n_expert_used; ++idx) {
            auto exp_idx = ggml_view_1d(ctx, selected_experts, 1, idx * sizeof(int32_t));
            auto exp_w = ggml_view_1d(ctx, weights, 1, idx * sizeof(float));

            auto gate = ggml_mul_mat_id(ctx, lay.w[olmoe::W_GATE_EXPS], moe_in, exp_idx);
            auto up   = ggml_mul_mat_id(ctx, lay.w[olmoe::W_UP_EXPS],   moe_in, exp_idx);
            auto act  = ggml_mul(ctx, ggml_silu(ctx, gate), up);
            auto down = ggml_mul_mat_id(ctx, lay.w[olmoe::W_DOWN_EXPS], act, exp_idx);

            auto weighted_down = ggml_mul(ctx, down, exp_w);
            moe_out = (moe_out == nullptr) ? weighted_down : ggml_add(ctx, moe_out, weighted_down);
        }

        // Direct in-VRAM connection
        cur = ggml_add(ctx, ffn_inp, moe_out);
    }

    p->output = cur;

    p->graph = ggml_new_graph_custom(ctx, graph_cap, false);
    ggml_build_forward_expand(p->graph, p->output);

    p->scratch = ggml_backend_alloc_ctx_tensors(ctx, p->backend);
    if (!p->scratch) {
        return 4;
    }

    float mask_zero = 0.0f;
    ggml_backend_tensor_set(p->mask, &mask_zero, 0, sizeof(float));
    p->initialized = true;
    return 0;
}

extern "C" int wayra_olmoe_pipeline_forward(void * pipe_handle, const float * input_data, int pos_val, float * output_data) {
    if (!pipe_handle) return 1;
    auto p = static_cast<olmoe::PipelineSession *>(pipe_handle);
    if (!p->initialized) return 1;

    ggml_backend_tensor_set(p->input, input_data, 0, olmoe::width * sizeof(float));
    int32_t pos = pos_val;
    ggml_backend_tensor_set(p->pos, &pos, 0, sizeof(int32_t));

    if (ggml_backend_graph_compute(p->backend, p->graph) != GGML_STATUS_SUCCESS) {
        return 2;
    }

    ggml_backend_tensor_get(p->output, output_data, 0, olmoe::width * sizeof(float));
    return 0;
}

extern "C" void wayra_olmoe_pipeline_free(void * pipe_handle) {
    if (!pipe_handle) return;
    auto p = static_cast<olmoe::PipelineSession *>(pipe_handle);
    if (p->scratch) ggml_backend_buffer_free(p->scratch);
    if (p->ctx) ggml_free(p->ctx);
    for (auto & lay : p->layers) {
        if (lay.weight_buf) ggml_backend_buffer_free(lay.weight_buf);
        if (lay.weights) ggml_free(lay.weights);
    }
    if (p->backend) ggml_backend_free(p->backend);
    delete p;
}

// ============================================================================
// Muse Glimmer 1.5 Consolidated Block Engine
// ============================================================================

namespace muse {
constexpr int width = 6656, head = 128, qheads = 32, kvheads = 2, intermediate = 19968;
constexpr int qwidth = head*qheads, kvwidth = head*kvheads;
enum Weight {Q,K,V,GATE,O,FG,FU,FD, AN,QN,KN,AP,FN,FP, COUNT};
constexpr int64_t shapes[COUNT][2] = {{width,qwidth},{width,kvwidth},{width,kvwidth},{width,qwidth},
    {qwidth,width},{width,intermediate},{width,intermediate},{intermediate,width},
    {width,1},{head,1},{head,1},{width,1},{width,1},{width,1}};
struct Resources {
    ggml_context * weights = nullptr, * ctx = nullptr;
    ggml_backend_buffer_t scratch = nullptr;
    std::array<ggml_backend_buffer_t, COUNT> mapped{};
    ~Resources() {
        if (scratch) ggml_backend_buffer_free(scratch);
        for (auto buf : mapped) if (buf) ggml_backend_buffer_free(buf);
        if (ctx) ggml_free(ctx);
        if (weights) ggml_free(weights);
    }
};
}

extern "C" int wayra_muse_cpu_block(void * handle, void * const * packed, const size_t * bytes,
                                    const float * hidden, int n, int start, bool sliding,
                                    const float * past_k, const float * past_v,
                                    float * output, float * cache_k, float * cache_v) {
    const int past_len = (sliding && start > 2048) ? 2048 : start;
    if (!handle || n < 1 || n > 32 || start < 0
        || (past_len > 0 && (!past_k || !past_v))) return 1;
    auto backend = static_cast<ggml_backend_t>(handle);
    muse::Resources r;
    constexpr size_t graph_cap = 128;
    r.weights = ggml_init({ggml_tensor_overhead()*muse::COUNT, nullptr, true});
    r.ctx = ggml_init({ggml_tensor_overhead()*graph_cap + ggml_graph_overhead_custom(graph_cap, false), nullptr, true});
    if (!r.ctx || !r.weights) return 2;
    auto ctx = r.ctx;
    std::array<ggml_tensor *, muse::COUNT> w{};
    for (int i = 0; i < muse::COUNT; ++i) {
        const auto type = i < muse::AN ? GGML_TYPE_Q4_K : GGML_TYPE_F32;
        if (!packed[i] || reinterpret_cast<uintptr_t>(packed[i]) % 32) return 3;
        w[i] = i < muse::AN ? ggml_new_tensor_2d(r.weights, type, muse::shapes[i][0], muse::shapes[i][1])
                            : ggml_new_tensor_1d(r.weights, type, muse::shapes[i][0]);
        if (bytes[i] != ggml_nbytes(w[i])) return 3;
        r.mapped[i] = ggml_backend_cpu_buffer_from_ptr(packed[i], bytes[i]);
        if (!r.mapped[i] || ggml_backend_tensor_alloc(r.mapped[i], w[i], packed[i]) != GGML_STATUS_SUCCESS) return 3;
    }

    auto h = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, muse::width, n);
    auto norm = [&](ggml_tensor * x, muse::Weight p, float eps = 1e-5f) {
        return ggml_mul(ctx, ggml_rms_norm(ctx, x, eps), w[p]);
    };
    auto linear = [&](ggml_tensor * x, muse::Weight p) { return ggml_mul_mat(ctx, w[p], x); };
    auto x = norm(h, muse::AN);
    auto q = norm(ggml_reshape_3d(ctx, linear(x,muse::Q), muse::head, muse::qheads, n), muse::QN);
    auto k = norm(ggml_reshape_3d(ctx, linear(x,muse::K), muse::head, muse::kvheads, n), muse::KN);
    auto v = ggml_reshape_3d(ctx, linear(x,muse::V), muse::head, muse::kvheads, n);
    ggml_tensor * pos = nullptr, * pk = nullptr, * pv = nullptr;
    if (sliding) {
        pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n);
        auto rope = [&](ggml_tensor * a) {
            return ggml_rope_ext(ctx, a, pos, nullptr, muse::head, GGML_ROPE_TYPE_NORMAL, 0,
                                 500000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        };
        q = rope(q);
        k = rope(k);
    }
    if (past_len > 0) {
        pk = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, muse::head, muse::kvheads, past_len);
        pv = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, muse::head, muse::kvheads, past_len);
        k = ggml_concat(ctx, pk, k, 2);
        v = ggml_concat(ctx, pv, v, 2);
    }
    const int total_seq = past_len + n;
    auto mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, total_seq, n);
    auto permute = [&](ggml_tensor * a) { return ggml_permute(ctx, a, 0, 2, 1, 3); };
    auto scores = ggml_mul_mat(ctx, permute(k), permute(q));
    auto prob = ggml_soft_max_ext(ctx, scores, mask, 1.0f/std::sqrt(float(muse::head)), 0.0f);
    auto trans_v = ggml_cont(ctx, ggml_transpose(ctx, permute(v)));
    auto attend = ggml_cont_2d(ctx, permute(ggml_mul_mat(ctx, trans_v, prob)), muse::qwidth, n);
    attend = ggml_mul(ctx, attend, ggml_sigmoid(ctx, linear(x,muse::GATE)));
    auto residual = ggml_add(ctx, h, norm(linear(attend,muse::O), muse::AP, 1e-8f));
    x = norm(residual, muse::FN);
    auto ffn = ggml_mul(ctx, ggml_silu(ctx, linear(x,muse::FG)), linear(x,muse::FU));
    auto y = ggml_add(ctx, residual, norm(linear(ffn,muse::FD), muse::FP, 1e-8f));
    auto graph = ggml_new_graph_custom(ctx, graph_cap, false);
    ggml_build_forward_expand(graph, y);
    auto buft = ggml_backend_get_default_buffer_type(backend);
    const size_t scratch = ggml_backend_alloc_ctx_tensors_from_buft_size(ctx, buft);
    if (!scratch || scratch > (256u << 20)) return 4;
    r.scratch = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!r.scratch) return 4;
    std::vector<int32_t> positions(n);
    std::vector<float> mask_value(n * total_seq);
    for (int row = 0; row < n; ++row) {
        positions[row] = start + row;
        int64_t q_pos = start + row;
        for (int col = 0; col < total_seq; ++col) {
            int64_t k_pos = (start + n - total_seq) + col;
            int64_t dist = q_pos - k_pos;
            bool allowed = (dist >= 0);
            if (sliding) {
                allowed = allowed && (dist < 2048);
            }
            mask_value[row * total_seq + col] = allowed ? 0.f : -std::numeric_limits<float>::infinity();
        }
    }
    ggml_backend_tensor_set(h, hidden, 0, ggml_nbytes(h));
    ggml_backend_tensor_set(mask, mask_value.data(), 0, ggml_nbytes(mask));
    if (pos) ggml_backend_tensor_set(pos, positions.data(), 0, ggml_nbytes(pos));
    if (past_len > 0) {
        ggml_backend_tensor_set(pk, past_k, 0, ggml_nbytes(pk));
        ggml_backend_tensor_set(pv, past_v, 0, ggml_nbytes(pv));
    }
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) return 5;
    ggml_backend_tensor_get(y, output, 0, ggml_nbytes(y));
    if (sliding && total_seq > 2048) {
        const size_t token_bytes = muse::head * muse::kvheads * sizeof(float);
        const size_t offset_bytes = (total_seq - 2048) * token_bytes;
        const size_t copy_bytes = 2048 * token_bytes;
        ggml_backend_tensor_get(k, cache_k, offset_bytes, copy_bytes);
        ggml_backend_tensor_get(v, cache_v, offset_bytes, copy_bytes);
    } else {
        ggml_backend_tensor_get(k, cache_k, 0, ggml_nbytes(k));
        ggml_backend_tensor_get(v, cache_v, 0, ggml_nbytes(v));
    }
    return 0;
}
// ============================================================================
// Qwen4-35B-A3B Active Expert Slot Dispatcher Engine
// ============================================================================

namespace qwen4 {
constexpr int hidden_dim = 2048;
constexpr int ffn_dim = 512;
constexpr int n_expert = 256;
constexpr int n_expert_used = 8;

struct SlotSession {
    ggml_backend_t backend = nullptr;
    ggml_context * weights = nullptr;
    ggml_backend_buffer_t weight_buf = nullptr;

    ggml_tensor * w_gate = nullptr;
    ggml_tensor * w_up = nullptr;
    ggml_tensor * w_down = nullptr;

    ggml_context * ctx = nullptr;
    ggml_cgraph * graph = nullptr;
    ggml_backend_buffer_t scratch = nullptr;

    ggml_tensor * input = nullptr;
    ggml_tensor * indices = nullptr;
    ggml_tensor * weights_tensor = nullptr;
    ggml_tensor * output = nullptr;
    bool initialized = false;
};
}

extern "C" void * wayra_qwen4_slot_init(const char * plugins, bool use_gpu,
                                        void * gate_data, size_t gate_bytes, int gate_type,
                                        void * up_data, size_t up_bytes, int up_type,
                                        void * down_data, size_t down_bytes, int down_type) {
    ggml_backend_load_all_from_path(plugins);
    auto dev_type = use_gpu ? GGML_BACKEND_DEVICE_TYPE_GPU : GGML_BACKEND_DEVICE_TYPE_CPU;
    auto backend = ggml_backend_init_by_type(dev_type, nullptr);
    if (!backend) return nullptr;

    auto s = new qwen4::SlotSession();
    s->backend = backend;
    s->weights = ggml_init({ggml_tensor_overhead() * 3 + 1024, nullptr, true});

    s->w_gate = ggml_new_tensor_3d(s->weights, static_cast<ggml_type>(gate_type), qwen4::hidden_dim, qwen4::ffn_dim, qwen4::n_expert);
    s->w_up   = ggml_new_tensor_3d(s->weights, static_cast<ggml_type>(up_type),   qwen4::hidden_dim, qwen4::ffn_dim, qwen4::n_expert);
    s->w_down = ggml_new_tensor_3d(s->weights, static_cast<ggml_type>(down_type), qwen4::ffn_dim, qwen4::hidden_dim, qwen4::n_expert);

    s->weight_buf = ggml_backend_alloc_ctx_tensors(s->weights, backend);
    if (!s->weight_buf) {
        delete s;
        return nullptr;
    }

    ggml_backend_tensor_set(s->w_gate, gate_data, 0, gate_bytes);
    ggml_backend_tensor_set(s->w_up, up_data, 0, up_bytes);
    ggml_backend_tensor_set(s->w_down, down_data, 0, down_bytes);

    // Build static decode MoE evaluation graph (n=1, top-8 experts)
    constexpr size_t graph_cap = 256;
    s->ctx = ggml_init({ggml_tensor_overhead() * graph_cap + ggml_graph_overhead_custom(graph_cap, false), nullptr, true});
    auto ctx = s->ctx;

    s->input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, qwen4::hidden_dim, 1);
    s->indices = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, qwen4::n_expert_used);
    s->weights_tensor = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, qwen4::n_expert_used);

    ggml_tensor * moe_out = nullptr;
    for (int idx = 0; idx < qwen4::n_expert_used; ++idx) {
        auto exp_idx = ggml_view_1d(ctx, s->indices, 1, idx * sizeof(int32_t));
        auto exp_w   = ggml_view_1d(ctx, s->weights_tensor, 1, idx * sizeof(float));

        auto gate = ggml_mul_mat_id(ctx, s->w_gate, s->input, exp_idx);
        auto up   = ggml_mul_mat_id(ctx, s->w_up,   s->input, exp_idx);
        auto act  = ggml_mul(ctx, ggml_silu(ctx, gate), up);
        auto down = ggml_mul_mat_id(ctx, s->w_down, act, exp_idx);

        auto weighted = ggml_mul(ctx, down, exp_w);
        moe_out = (moe_out == nullptr) ? weighted : ggml_add(ctx, moe_out, weighted);
    }

    s->output = moe_out;
    s->graph = ggml_new_graph_custom(ctx, graph_cap, false);
    ggml_build_forward_expand(s->graph, s->output);

    s->scratch = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!s->scratch) {
        delete s;
        return nullptr;
    }

    s->initialized = true;
    return s;
}

extern "C" int wayra_qwen4_slot_forward(void * session_handle,
                                       const float * input_data,
                                       const int32_t * expert_indices,
                                       const float * expert_weights,
                                       float * output_data) {
    if (!session_handle) return 1;
    auto s = static_cast<qwen4::SlotSession *>(session_handle);
    if (!s->initialized) return 1;

    ggml_backend_tensor_set(s->input, input_data, 0, qwen4::hidden_dim * sizeof(float));
    ggml_backend_tensor_set(s->indices, expert_indices, 0, qwen4::n_expert_used * sizeof(int32_t));
    ggml_backend_tensor_set(s->weights_tensor, expert_weights, 0, qwen4::n_expert_used * sizeof(float));

    if (ggml_backend_graph_compute(s->backend, s->graph) != GGML_STATUS_SUCCESS) {
        return 2;
    }

    ggml_backend_tensor_get(s->output, output_data, 0, qwen4::hidden_dim * sizeof(float));
    return 0;
}

extern "C" void wayra_qwen4_slot_free(void * session_handle) {
    if (!session_handle) return;
    auto s = static_cast<qwen4::SlotSession *>(session_handle);
    if (s->scratch) ggml_backend_buffer_free(s->scratch);
    if (s->ctx) ggml_free(s->ctx);
    if (s->weight_buf) ggml_backend_buffer_free(s->weight_buf);
    if (s->weights) ggml_free(s->weights);
    if (s->backend) ggml_backend_free(s->backend);
    delete s;
}
