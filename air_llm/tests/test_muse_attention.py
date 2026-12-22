"""The CPU attention kernel against a float64 reference. Needs the built library, not the model or a GPU."""
import ctypes as C

import numpy as np
import pytest

import airllm.muse_native as m

pytestmark = pytest.mark.skipif(not m._LIB.exists(), reason="native library not built")
HIDDEN = np.float16(-np.inf)


def attention(q, k, v, mask, cells=None, shares=6):
    fn = C.CDLL(str(m._LIB)).wmg_attention
    fn.restype, fn.argtypes = None, [C.c_void_p] * 5 + [C.c_int64, C.c_int, C.c_int, C.c_void_p]
    out = np.full(q.shape, np.nan, np.float32)
    fn(q.ctypes.data, k.ctypes.data, v.ctypes.data, mask.ctypes.data, None if cells is None else cells.ctypes.data,
       mask.shape[1], len(q), shares, out.ctypes.data)
    return out


def reference(q, k, v, mask):
    out = np.zeros(q.shape)
    for h in range(2):
        heads = slice(16 * h, 16 * h + 16)
        s = np.einsum("tgd,cd->tgc", q[:, heads].astype(np.float64), k[:, h].astype(np.float64)) / np.sqrt(128)
        s += mask.astype(np.float64)[:, None]
        p = np.exp(s - s.max(-1, keepdims=True))
        out[:, heads] = np.einsum("tgc,cd->tgd", p / p.sum(-1, keepdims=True), v[:, h].astype(np.float64))
    return out


def inputs(cells, rows, sharp=1.0, seed=0):
    rng = np.random.default_rng(seed)
    q = rng.standard_normal((rows, 32, 128)).astype(np.float32) * np.float32(sharp)
    k, v = (rng.standard_normal((cells, 2, 128)).astype(np.float16) for _ in range(2))
    v += np.float16(0.2)
    if sharp > 1:
        k[cells // 3] = q[0, [0, 16]] / sharp * 1.5  # one cell takes nearly all the weight
    mask = np.zeros((rows, cells), np.float16)
    for t in range(rows - 1):
        mask[t, cells - rows + t + 1:] = HIDDEN
    return q, k, v, mask


def assert_close(got, want):
    error = np.linalg.norm(got - want, axis=-1) / np.linalg.norm(want, axis=-1)
    assert error.max() <= 1e-5


@pytest.mark.parametrize("cells, rows, sharp, shares", [
    (16, 1, 1, 6), (64, 4, 1, 1), (208, 8, 1, 6), (1904, 1, 1, 6), (1904, 8, 6, 6), (2272, 23, 1, 5), (100, 3, 1, 64)])
def test_matches_reference(cells, rows, sharp, shares):
    q, k, v, mask = inputs(cells, rows, sharp)
    got = attention(q, k, v, mask, shares=shares)
    assert_close(got, reference(q, k, v, mask))
    assert np.array_equal(got, attention(q, k, v, mask, shares=shares))


def test_hidden_cells_have_no_effect():
    q, k, v, mask = inputs(700, 5)
    mask[:, 64:256] = HIDDEN                                              # whole tiles
    mask[np.random.default_rng(1).random(mask.shape) < 0.4] = HIDDEN      # scattered, different per row
    mask[:, 0] = 0
    want = attention(q, k, v, mask)
    assert_close(want, reference(q, k, v, mask))
    k[64:256], v[64:256] = 9, -9
    assert np.array_equal(attention(q, k, v, mask), want)


def test_selected_cells():
    q, k, v, mask = inputs(300, 4)
    pool = np.random.default_rng(2).permutation(1000)[:300].astype(np.int32)
    big_k, big_v = np.full((1000, 2, 128), 9, np.float16), np.full((1000, 2, 128), -9, np.float16)
    big_k[pool], big_v[pool] = k, v
    assert np.array_equal(attention(q, big_k, big_v, mask, pool), attention(q, k, v, mask))
