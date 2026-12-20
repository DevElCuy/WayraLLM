"""Python wrapper for the native Qwen4-35B-A3B decode engine with MTP speculative decoding (experimental).

One sequence, text tokens only, greedy decoding, at most 2048 positions. The trunk GGUF already contains the MTP block.
"""
import ctypes as C
from pathlib import Path

import numpy as np

_LIB = Path(__file__).resolve().parent / "csrc" / "libwayra_qwen4.so"
_PLUGINS = "/sandbox/llama.cpp/build-hip/bin"
N_VOCAB, N_BLOCKS, N_EXPERTS, MAX_BATCH, MAX_ROWS = 248320, 41, 256, 32, 4
_STATS = ("prefill_s", "decode_s", "steps", "drafted", "accepted", "trunk_s", "mtp_s", "cpu_moe_s", "gpu_wait_s",
          "expert_calls", "hot_calls", "hot_experts", "hot_bytes")


def _load():
    lib = C.CDLL(str(_LIB))
    i32, i64, f32, f64 = (C.POINTER(t) for t in (C.c_int32, C.c_int64, C.c_float, C.c_double))
    for name, res, args in (
        ("wq4_error", C.c_char_p, []),
        ("wq4_open", C.c_void_p, [C.c_char_p, C.c_char_p, C.c_char_p, C.c_int, C.c_int, C.c_int64, i64]),
        ("wq4_close", None, [C.c_void_p]),
        ("wq4_reset", C.c_int, [C.c_void_p]),
        ("wq4_decode", C.c_int, [C.c_void_p, i32, C.c_int, C.c_int, i32, f32]),
        ("wq4_rollback", C.c_int, [C.c_void_p, C.c_int]),
        ("wq4_generate", C.c_int, [C.c_void_p, i32, C.c_int, C.c_int, C.c_int, i32, C.c_int, i32, f64]),
        ("wq4_counts", None, [C.c_void_p, i64]),
    ):
        fn = getattr(lib, name)
        fn.restype, fn.argtypes = res, args
    return lib


def _ptr(a, t):
    return a.ctypes.data_as(C.POINTER(t))


class WayraQwen4:
    """Native Qwen4-35B-A3B session.

    `hot_counts` is a [41, 256] array of expert use counts; the most used experts that fit in `hot_mib` are kept in VRAM.
    """

    def __init__(self, trunk, ple=None, *, n_ctx=2048, threads=6, hot_mib=0, hot_counts=None, plugins=_PLUGINS):
        trunk = str(trunk)
        ple = str(ple or trunk.replace("-00001-of-", "-00002-of-"))
        self.lib, self.handle = _load(), None
        counts = None
        if hot_counts is not None:
            counts = np.ascontiguousarray(hot_counts, np.int64)
            if counts.shape != (N_BLOCKS, N_EXPERTS):
                raise ValueError("hot_counts must have shape (41, 256)")
        elif hot_mib:
            raise ValueError("hot_mib needs hot_counts")
        self.handle = self.lib.wq4_open(trunk.encode(), ple.encode(), plugins.encode(), n_ctx, threads,
                                        int(hot_mib) << 20, None if counts is None else _ptr(counts, C.c_int64))
        if not self.handle:
            raise RuntimeError(self._error())

    def _error(self):
        return self.lib.wq4_error().decode()

    def _check(self, rc):
        if rc:
            raise RuntimeError(self._error())

    def reset(self):
        self._check(self.lib.wq4_reset(self.handle))

    def decode(self, tokens, rows=1, logits=False):
        """Append tokens; return greedy ids (and logits) of the last `rows` positions."""
        t = np.asarray(tokens, np.int32)
        if t.ndim != 1 or not 1 <= len(t) <= MAX_BATCH or not 0 <= rows <= min(len(t), MAX_ROWS):
            raise ValueError("bad batch")
        ids = np.zeros(max(rows, 1), np.int32)
        lg = np.zeros((rows, N_VOCAB), np.float32) if logits else None
        self._check(self.lib.wq4_decode(self.handle, _ptr(t, C.c_int32), len(t), rows, _ptr(ids, C.c_int32),
                                        None if lg is None else _ptr(lg, C.c_float)))
        ids = ids[:rows].tolist()
        return (ids, lg) if logits else ids

    def rollback(self, n):
        """Drop the last n tokens of a short (<= 4 token) batch."""
        self._check(self.lib.wq4_rollback(self.handle, n))

    def generate(self, tokens, max_new_tokens, *, n_draft=1, eos_ids=()):
        """Greedy generation from an empty context; n_draft=0 disables MTP. Returns (token ids, stats)."""
        t, e = np.asarray(tokens, np.int32), np.asarray(list(eos_ids) or [-1], np.int32)
        if t.ndim != 1 or not len(t) or max_new_tokens < 1:
            raise ValueError("expected a non-empty prompt and a positive token count")
        out, st = np.zeros(max_new_tokens, np.int32), np.zeros(len(_STATS))
        n = self.lib.wq4_generate(self.handle, _ptr(t, C.c_int32), len(t), max_new_tokens, n_draft, _ptr(e, C.c_int32),
                                  len(eos_ids), _ptr(out, C.c_int32), _ptr(st, C.c_double))
        if n < 0:
            raise RuntimeError(self._error())
        s = dict(zip(_STATS, st.tolist()))
        s["decode_tok_s"] = (n - 1) / s["decode_s"] if n > 1 else 0.0
        s["acceptance"] = s["accepted"] / s["drafted"] if s["drafted"] else 0.0
        return out[:n].tolist(), s

    def counts(self):
        a = np.zeros((N_BLOCKS, N_EXPERTS), np.int64)
        self.lib.wq4_counts(self.handle, _ptr(a, C.c_int64))
        return a

    def close(self):
        if getattr(self, "handle", None):
            self.lib.wq4_close(self.handle)
            self.handle = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        self.close()
