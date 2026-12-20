"""Python wrapper for the native Muse Glimmer 1.5 30B engine with DFlash-2 speculative decoding (experimental).

One sequence, text token ids only, greedy decoding.
"""
import ctypes as C
import time
from pathlib import Path

import numpy as np

_LIB = Path(__file__).resolve().parent / "csrc" / "libwayra_muse.so"
_PLUGINS = "/sandbox/llama.cpp/build-hip/bin"
N_VOCAB, MAX_BATCH, MAX_ROWS = 202048, 128, 16
_STATS = ("cpu_s", "gpu_s", "draft_s", "passes", "tokens", "drafts", "stream_s")


def _load(path):
    lib = C.CDLL(str(path))
    i32, f32, f64 = (C.POINTER(t) for t in (C.c_int32, C.c_float, C.c_double))
    for name, res, args in (
        ("wmg_error", C.c_char_p, []),
        ("wmg_open", C.c_void_p, [C.c_char_p] * 3 + [C.c_int] * 4),
        ("wmg_close", None, [C.c_void_p]),
        ("wmg_reset", C.c_int, [C.c_void_p]),
        ("wmg_decode", C.c_int, [C.c_void_p, i32, C.c_int, C.c_int, i32, f32]),
        ("wmg_rollback", C.c_int, [C.c_void_p, C.c_int]),
        ("wmg_draft", C.c_int, [C.c_void_p, C.c_int32, C.c_int, C.c_float, i32]),
        ("wmg_stats", None, [C.c_void_p, f64]),
    ):
        fn = getattr(lib, name)
        fn.restype, fn.argtypes = res, args
    return lib


def _ptr(a, t):
    return a.ctypes.data_as(C.POINTER(t))


class WayraMuse:
    """Native Muse Glimmer session. The first `cpu_layers` of the 52 layers run on the CPU, the rest on the GPU.

    A session holds one sequence and is not thread-safe: use one session per thread, and only one per GPU,
    since a single session already fills a 4 GiB card.
    """

    def __init__(self, model, drafter=None, *, n_ctx=2048, threads=6, cpu_layers=47, fast_kernel=True,
                 plugins=_PLUGINS, lib=_LIB):
        self.handle = None
        self.lib = _load(lib)
        self.has_drafter = drafter is not None
        self.n_ctx = n_ctx
        self.handle = self.lib.wmg_open(str(model).encode(), str(drafter or "").encode(), plugins.encode(),
                                        n_ctx, threads, cpu_layers, int(fast_kernel))
        if not self.handle:
            raise RuntimeError(self._error())

    def _error(self):
        return self.lib.wmg_error().decode()

    def _check(self, rc):
        if rc:
            raise RuntimeError(self._error())

    def reset(self):
        self._check(self.lib.wmg_reset(self.handle))

    def decode(self, tokens, rows=1, logits=False):
        """Append up to 128 tokens; return the greedy ids (and logits) of the last `rows` positions."""
        t = np.asarray(tokens, np.int32)
        if t.ndim != 1 or not 1 <= len(t) <= MAX_BATCH or not 0 <= rows <= min(len(t), MAX_ROWS):
            raise ValueError("bad batch")
        ids = np.zeros(max(rows, 1), np.int32)
        lg = np.zeros((rows, N_VOCAB), np.float32) if logits else None
        self._check(self.lib.wmg_decode(self.handle, _ptr(t, C.c_int32), len(t), rows, _ptr(ids, C.c_int32),
                                        None if lg is None else _ptr(lg, C.c_float)))
        ids = ids[:rows].tolist()
        return (ids, lg) if logits else ids

    def rollback(self, n):
        """Drop the last n tokens of the most recent batch."""
        self._check(self.lib.wmg_rollback(self.handle, n))

    def draft(self, anchor, k, p_min=0.0):
        """Propose up to k tokens after `anchor`, the next token to be decoded."""
        out = np.zeros(max(k, 1), np.int32)
        n = self.lib.wmg_draft(self.handle, anchor, k, p_min, _ptr(out, C.c_int32))
        if n < 0:
            raise RuntimeError(self._error())
        return out[:n].tolist()

    def stats(self):
        v = np.zeros(len(_STATS))
        self.lib.wmg_stats(self.handle, _ptr(v, C.c_double))
        return dict(zip(_STATS, v.tolist()))

    def generate(self, tokens, max_new_tokens, *, n_draft=3, p_min=0.0, proposer=None, eos_ids=()):
        """Greedy generation from an empty context. Returns (token ids, stats).

        `proposer(history, k)` may return up to k guesses; the DFlash-2 drafter is used when it returns none.
        """
        tokens = [int(t) for t in tokens]
        if not tokens or max_new_tokens < 1 or not 0 <= n_draft < MAX_ROWS:
            raise ValueError("expected a prompt, a positive token count and a draft length of 0..15")
        if len(tokens) + max_new_tokens > self.n_ctx:
            raise ValueError("generation would exceed the context")
        eos = frozenset(eos_ids)
        self.reset()
        t0 = time.perf_counter()
        for i in range(0, len(tokens), MAX_BATCH):
            chunk = tokens[i:i + MAX_BATCH]
            ids = self.decode(chunk, int(i + len(chunk) == len(tokens)))
        out = [ids[-1]]
        t1 = time.perf_counter()
        before = self.stats()
        steps = drafted = accepted = 0
        while len(out) < max_new_tokens and out[-1] not in eos:
            k = min(n_draft, max_new_tokens - len(out) - 1)
            guess = []
            if k > 0:
                if proposer is not None:
                    guess = [int(t) for t in proposer(tokens + out, k)][:k]
                if not guess and self.has_drafter:
                    guess = self.draft(out[-1], k, p_min)
            ids = self.decode([out[-1]] + guess, len(guess) + 1)
            m = 0
            while m < len(guess) and guess[m] == ids[m]:
                m += 1
            self.rollback(len(guess) - m)
            steps += 1
            drafted += len(guess)
            accepted += m
            for t in ids[:m + 1]:
                out.append(t)
                if t in eos or len(out) == max_new_tokens:
                    break
        t2 = time.perf_counter()
        s = {k: v - before[k] for k, v in self.stats().items()}
        s.update(prefill_s=t1 - t0, decode_s=t2 - t1, steps=steps, drafted=drafted, accepted=accepted,
                 decode_tok_s=(len(out) - 1) / (t2 - t1) if len(out) > 1 else 0.0,
                 acceptance=accepted / drafted if drafted else 0.0)
        return out, s

    def close(self):
        if getattr(self, "handle", None):
            self.lib.wmg_close(self.handle)
            self.handle = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        self.close()
