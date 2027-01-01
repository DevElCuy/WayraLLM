// CPU-only regression of the production placement code. Run with
// bash air_llm/tests/native/run_muse_history_layout.sh from the checkout root.
#include "wayra_muse.cpp"
#include "ggml-backend-impl.h"

#include <cassert>

namespace {
constexpr size_t alignment = 128;  // CUDA/HIP default device buffer alignment
constexpr int64_t width = wmg::HEAD * wmg::NKV;
constexpr auto q8 = GGML_TYPE_Q8_0;
constexpr int64_t histories = wmg::Engine::NGLOBAL;

size_t logical_pair(int64_t cap) { return 2 * cap * ggml_row_size(q8, width); }
size_t padding(int64_t cap, bool varying) {
    // Normally the CUDA/HIP last-row padding. The second mock exercises a
    // backend with an additional shape-dependent physical allocation cost.
    return ggml_row_size(q8, 512 - width) + (varying && cap > 4096 ? 320 : 0);
}
size_t physical_pair(int64_t cap, bool varying = false) {
    return 2 * GGML_PAD(logical_pair(cap) / 2 + padding(cap, varying), alignment);
}
size_t allocation_size(ggml_backend_buffer_type_t type, const ggml_tensor * t) {
    assert(t->type == q8 && t->ne[0] == width);
    return ggml_nbytes(t) + padding(t->ne[1], type->context != nullptr);
}

ggml_backend_buffer_type_t buffer_type(bool varying) {
    static bool tag;
    static ggml_backend_buffer_type types[2]{};
    auto & type = types[varying];
    type.context = varying ? &tag : nullptr;
    type.iface.get_alignment = +[](ggml_backend_buffer_type_t) { return alignment; };
    type.iface.get_alloc_size = allocation_size;
    return &type;
}

void make_buffer(wmg::Engine & e, size_t size, bool varying = false) {
    assert(size && size % alignment == 0);
    ggml_backend_buffer_i ops{};
    ops.get_base = +[](ggml_backend_buffer_t b) { return b->context; };
    ops.free_buffer = +[](ggml_backend_buffer_t b) { std::free(b->context); };
    ops.init_tensor = +[](ggml_backend_buffer_t b, ggml_tensor * t) {
        assert(b->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        assert(reinterpret_cast<uintptr_t>(t->data) % alignment == 0);
        const size_t raw = ggml_nbytes(t);
        std::memset(static_cast<uint8_t *>(t->data) + raw, 0, allocation_size(b->buft, t) - raw);
        return GGML_STATUS_SUCCESS;
    };
    ops.memset_tensor = +[](ggml_backend_buffer_t, ggml_tensor * t, uint8_t value, size_t off, size_t len) {
        std::memset(static_cast<uint8_t *>(t->data) + off, value, len);
    };
    void * data = std::aligned_alloc(alignment, size);
    assert(data);
    e.flex_size = size;
    e.flex = ggml_backend_buffer_init(buffer_type(varying), ops, data, size);
    ggml_backend_buffer_set_usage(e.flex, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
}

void check_slots(const wmg::Engine & e) {
    const size_t limit = e.flex_size - (wmg::NLAYER - e.n_cpu) * e.unit;
    std::vector<std::pair<size_t, size_t>> spans;
    for (int l = 0; l < wmg::NLAYER; ++l) {
        assert((e.hk[l] == nullptr) == (e.hv[l] == nullptr));
        for (auto * t : {e.hk[l], e.hv[l]}) if (t) {
            const auto * base = static_cast<const uint8_t *>(ggml_backend_buffer_get_base(e.flex));
            const size_t off = static_cast<const uint8_t *>(t->data) - base;
            const size_t end = off + ggml_backend_buffer_get_alloc_size(e.flex, t);
            assert(t->ne[1] == e.held_cap && off % alignment == 0 && end <= limit);
            spans.emplace_back(off, end);
        }
    }
    assert(spans.size() == size_t(2 * e.held));
    std::sort(spans.begin(), spans.end());
    for (size_t i = 1; i < spans.size(); ++i) assert(spans[i - 1].second <= spans[i].first);
}

void capacity_boundary(size_t bytes, bool fits_full) {
    wmg::Engine e;
    e.n_ctx = 2048;
    e.n_cpu = wmg::NLAYER;
    make_buffer(e, bytes);
    e.place(1, false);
    assert(e.n_cpu == wmg::NLAYER && e.held == histories && e.held_cap == (fits_full ? 2048 : 1792));
    check_slots(e);
    e.place(2048, true);
    assert(e.n_cpu == wmg::NLAYER && e.held == histories - !fits_full && e.held_cap == 2048);
    check_slots(e);
}

void same_split_reentry(size_t history_bytes, int64_t expected_cap, bool varying = false) {
    wmg::Engine e;
    e.n_ctx = 65536;
    e.n_cpu = wmg::NLAYER;
    e.most = 1;
    e.unit = size_t(96) << 20;
    e.look_error = 0.021;
    make_buffer(e, e.unit + history_bytes, varying);
    e.place(40000, false);
    assert(e.n_cpu == 51 && e.held == 1 && e.held_cap == 65536);
    check_slots(e);
    auto * resident = static_cast<uint8_t *>(ggml_backend_buffer_get_base(e.flex)) + history_bytes;
    std::memset(resident, 0xa5, 512);
    e.place(7936, true);
    assert(e.n_cpu == 51 && e.held == histories && e.held_cap == expected_cap);
    assert(std::count(resident, resident + 512, uint8_t(0xa5)) == 512);
    check_slots(e);
    auto * first = e.hk[3];
    e.place(7936, true);
    assert(e.hk[3] == first);
}

void imprecise_and_empty() {
    for (bool allocate : {false, true}) {
        wmg::Engine e;
        e.n_ctx = 131072;
        e.n_cpu = wmg::NLAYER;
        e.look_error = 0.021;
        if (allocate) make_buffer(e, 2 * physical_pair(32768));
        e.place(30000, true);
        assert(e.n_cpu == wmg::NLAYER && e.held == (allocate ? 2 : 0) && e.held_cap == 32768);
        check_slots(e);
        e.place(40000, true);
        assert(e.n_cpu == wmg::NLAYER && e.held == 0 && e.held_cap == 131072);
        check_slots(e);
    }
}
}

int main() {
    capacity_boundary(histories * logical_pair(2048), false);            // old exact-fit abort
    capacity_boundary(histories * physical_pair(2048), true);
    capacity_boundary(histories * physical_pair(2048) - alignment, false);
    same_split_reentry(histories * logical_pair(8192), 7936);             // old resident overlap
    same_split_reentry(histories * physical_pair(8192), 8192);
    same_split_reentry(histories * physical_pair(8192, true), 8192, true);
    imprecise_and_empty();
    std::puts("Muse history layout: 8 CPU-only scenarios passed");
}
