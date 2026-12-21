"""Python wrapper for the native Muse Glimmer 1.5 30B engine with DFlash-2 speculative decoding (experimental).

One sequence, text token ids only, greedy decoding.
"""
import ctypes as C
import operator
import os
import threading
import time
from itertools import islice
from pathlib import Path

import numpy as np

_LIB = Path(__file__).resolve().parent / "csrc" / "libwayra_muse.so"
_PLUGINS = str(Path(os.environ.get("LLAMA_CPP", "/sandbox/llama.cpp")) / "build-hip/bin")
N_VOCAB, MAX_BATCH, MAX_ROWS = 202048, 128, 16
# MAX_BATCH remains safe for callers using the original fixed-size API.
DEFAULT_BATCH, MAX_PREFILL_BATCH = MAX_BATCH, 224
_STATS = ("cpu_s", "gpu_s", "draft_s", "passes", "tokens", "drafts", "stream_s")


def _load(path):
    lib = C.CDLL(str(path))
    i32, f32, f64 = (C.POINTER(t) for t in (C.c_int32, C.c_float, C.c_double))
    for name, res, args in (
        ("wmg_error", C.c_char_p, []),
        ("wmg_open", C.c_void_p, [C.c_char_p] * 3 + [C.c_int] * 4),
        ("wmg_close", None, [C.c_void_p]),
        ("wmg_needs_reopen", C.c_int, [C.c_void_p]),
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


def _integer(value, label, least, greatest):
    # operator.index does not truncate floats. Reject booleans explicitly
    # and check before passing any potentially wide integer to ctypes.
    if not isinstance(value, (bool, np.bool_)):
        try:
            number = operator.index(value)
        except TypeError:
            pass
        else:
            if least <= number <= greatest:
                return number
    raise ValueError(f"{label} must be an integer in {least}..{greatest}")


def _token_id(value):
    return _integer(value, "token ID", 0, N_VOCAB - 1)


def _token_ids(values):
    if isinstance(values, np.ndarray) and values.ndim != 1:
        raise ValueError("expected one-dimensional token IDs")
    try:
        return [_token_id(t) for t in values]
    except TypeError as exc:
        raise ValueError("expected a sequence of token IDs") from exc


class WayraMuse:
    """Native Muse Glimmer session. The first `cpu_layers` of the 52 layers run on the CPU, the rest on the GPU.

    A session owns one sequence. Exhaust or close the current stream before
    starting another. Low-level calls (including close) are not thread-safe;
    do not mix them with active generation. Use only one session per 4 GiB GPU.
    """

    def __init__(self, model, drafter=None, *, n_ctx=2048, threads=6, cpu_layers=47, fast_kernel=True,
                 plugins=_PLUGINS, lib=_LIB, prefill_batch=DEFAULT_BATCH):
        self.handle = None
        self.needs_reopen = False
        self.n_ctx = _integer(n_ctx, "context size", 1, 131072)
        threads = _integer(threads, "threads", 1, 64)
        cpu_layers = _integer(cpu_layers, "CPU layers", 1, 52)
        prefill_batch = _integer(prefill_batch, "prefill_batch", DEFAULT_BATCH, MAX_PREFILL_BATCH)
        draft_path = os.fsencode(drafter) if drafter is not None else b""
        if drafter is not None and (not draft_path or b"\0" in draft_path):
            raise ValueError("expected a non-empty drafter path or None")
        self.prefill_batch = prefill_batch
        self.lib = _load(lib)
        self.has_drafter = bool(draft_path)
        args = (os.fsencode(model), draft_path, os.fsencode(plugins),
                self.n_ctx, threads, cpu_layers, int(fast_kernel))
        if prefill_batch == DEFAULT_BATCH:
            self.handle = self.lib.wmg_open(*args)
        else:
            fn = self.lib.wmg_open_batch
            fn.restype = C.c_void_p
            fn.argtypes = self.lib.wmg_open.argtypes + [C.c_int]
            self.handle = fn(*args, prefill_batch)
        if not self.handle:
            raise RuntimeError(self._error())

    def _error(self):
        return self.lib.wmg_error().decode()

    def _check(self, rc):
        if rc:
            self.needs_reopen = bool(self.lib.wmg_needs_reopen(self.handle))
            raise RuntimeError(self._error())

    def _session(self):
        if not self.handle:
            raise RuntimeError("Muse session is closed")
        return self.handle

    def reset(self):
        handle = self._session()
        self._check(self.lib.wmg_reset(handle))

    def decode(self, tokens, rows=1, logits=False):
        """Append up to prefill_batch tokens; return the greedy ids (and logits) of the last `rows` positions."""
        handle = self._session()
        # Validate before narrowing; the ABI needs a contiguous int32 array.
        t = np.array(_token_ids(tokens), dtype=np.int32)
        if not 1 <= len(t) <= self.prefill_batch:
            raise ValueError("bad batch")
        rows = _integer(rows, "rows", 0, min(len(t), MAX_ROWS))
        ids = np.zeros(max(rows, 1), np.int32)
        lg = np.zeros((rows, N_VOCAB), np.float32) if logits else None
        self._check(self.lib.wmg_decode(handle, _ptr(t, C.c_int32), len(t), rows, _ptr(ids, C.c_int32),
                                        None if lg is None else _ptr(lg, C.c_float)))
        ids = ids[:rows].tolist()
        return (ids, lg) if logits else ids

    def rollback(self, n):
        """Drop the last n tokens of the most recent batch."""
        handle = self._session()
        n = _integer(n, "rollback count", 0, self.prefill_batch)
        self._check(self.lib.wmg_rollback(handle, n))

    def draft(self, anchor, k, p_min=0.0):
        """Propose up to k tokens after `anchor`, the next token to be decoded."""
        handle = self._session()
        k = _integer(k, "draft length", 1, MAX_ROWS - 1)
        anchor = _token_id(anchor)
        out = np.zeros(k, np.int32)
        n = self.lib.wmg_draft(handle, anchor, k, p_min, _ptr(out, C.c_int32))
        if n < 0:
            self._check(n)
        return out[:n].tolist()

    def stats(self):
        handle = self._session()
        v = np.zeros(len(_STATS))
        self.lib.wmg_stats(handle, _ptr(v, C.c_double))
        return dict(zip(_STATS, v.tolist()))

    def generate(self, tokens, max_new_tokens, *, n_draft=3, p_min=0.0, proposer=None, eos_ids=()):
        """Greedy generation from an empty context. Returns (token ids, stats).

        `proposer(history, k)` may return up to k guesses; the DFlash-2 drafter is used when it returns none.
        """
        stats = {}
        stream = self.generate_stream(tokens, max_new_tokens, n_draft=n_draft, p_min=p_min,
                                      proposer=proposer, eos_ids=eos_ids, stats=stats)
        return list(stream), stats

    def generate_stream(self, tokens, max_new_tokens, *, n_draft=3, p_min=0.0, proposer=None,
                        eos_ids=(), stats=None):
        """Yield only verified IDs, including EOG. Closing stops further work.

        The next request resets state even after cancellation. Optional timings
        include consumer delays; use generate() for engine measurements.
        Stats are published on exhaustion or close after the first ID. Native
        counters include all work of the last verification batch.
        """
        # Ownership spans yields, not just a single decode call. Acquire on
        # first advance so an unused generator never reserves the engine.
        lock = self.__dict__.setdefault("_generation_lock", threading.Lock())
        if not lock.acquire(blocking=False):
            raise RuntimeError("Muse generation already active; close or exhaust the stream first")
        try:
            yield from self._generate(tokens, max_new_tokens, n_draft, p_min, proposer, eos_ids, stats)
        finally:
            lock.release()

    def _generate(self, tokens, max_new_tokens, n_draft, p_min, proposer, eos_ids, stats):
        tokens = _token_ids(tokens)
        if not tokens:
            raise ValueError("expected a non-empty prompt")
        max_new_tokens = _integer(max_new_tokens, "max_new_tokens", 1, self.n_ctx)
        n_draft = _integer(n_draft, "draft length", 0, MAX_ROWS - 1)
        if len(tokens) + max_new_tokens > self.n_ctx:
            raise ValueError("generation would exceed the context")
        eos = frozenset(_token_ids(eos_ids))
        self.reset()
        t0 = time.perf_counter()
        for i in range(0, len(tokens), self.prefill_batch):
            chunk = tokens[i:i + self.prefill_batch]
            ids = self.decode(chunk, int(i + len(chunk) == len(tokens)))
        out = [ids[-1]]
        t1 = time.perf_counter()
        before = self.stats() if stats is not None else None
        steps = drafted = accepted = 0
        try:
            yield out[0]
            while len(out) < max_new_tokens and out[-1] not in eos:
                k = min(n_draft, max_new_tokens - len(out) - 1)
                guess = []
                if k > 0:
                    if proposer is not None:
                        guess = _token_ids(islice(proposer(tokens + out, k), k))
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
                    yield t
                    if t in eos or len(out) == max_new_tokens:
                        break
        finally:
            if stats is not None and getattr(self, 'handle', True) is not None:
                t2 = time.perf_counter()
                stats.update({key: value - before[key] for key, value in self.stats().items()})
                stats.update(prefill_s=t1 - t0, decode_s=t2 - t1, steps=steps,
                             drafted=drafted, accepted=accepted,
                             decode_tok_s=(len(out) - 1) / (t2 - t1) if len(out) > 1 else 0.0,
                             acceptance=accepted / drafted if drafted else 0.0)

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
