"""Python wrapper for the native Muse Glimmer 1.5 30B engine with DFlash-2 speculative decoding (experimental).

One sequence, text token ids only, greedy decoding.
"""
import ctypes as C
import logging
import operator
import os
import threading
import time
from itertools import islice
from pathlib import Path

import numpy as np

from . import muse_saved

_LOG = logging.getLogger(__name__)
_LIB = Path(__file__).resolve().parent / "csrc" / "libwayra_muse.so"
_PLUGINS = str(Path(os.environ.get("LLAMA_CPP", "/sandbox/llama.cpp")) / "build-hip/bin")
N_VOCAB, MAX_BATCH, MAX_ROWS = 202048, 128, 16
INTERFACE = 1      # version of the wmg_ functions this file is written for; wmg_interface() in wayra_muse.cpp
# MAX_BATCH remains safe for callers using the original fixed-size API.
DEFAULT_BATCH, MAX_PREFILL_BATCH = MAX_BATCH, 224
# Batches of at least STREAM_MIN tokens take the engine's streamed path, which
# can return the greedy id of every position (see verify_ids).
STREAM_MIN = 24
_STATS = ("cpu_s", "gpu_s", "draft_s", "passes", "tokens", "drafts", "stream_s")

# Adaptive draft length: verify 4, 8 or 16 rows (whole 8-row CPU tiles) and pick
# the length with the most expected tokens per millisecond. Costs measured on a
# Ryzen 5 3600 + RX 6400 with 6 threads; only their ratios matter.
_ADAPTIVE_LENGTHS = (3, 7, 15)
_VERIFY_MS = {4: 534, 8: 686, 16: 1266}
_DRAFT_MS = 64
# Copy spans: when the last 3 tokens repeat earlier context and the agreement
# reaches 16 tokens, propose up to 64 tokens that followed, in one streamed pass.
_SPAN_KEY, _SPAN_AGREE, _SPAN_MAX = 3, 16, 64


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
        ("wmg_draft_p", C.c_int, [C.c_void_p, C.c_int32, C.c_int, i32, f32]),
        ("wmg_truncate", C.c_int, [C.c_void_p, C.c_int64, C.c_int64]),
        ("wmg_layout", C.c_int, [C.c_void_p, C.POINTER(C.c_int64)]),
        ("wmg_get_rows", C.c_int, [C.c_void_p, C.c_int64, C.c_int64, C.c_int, C.POINTER(C.c_uint8), C.c_int64]),
        ("wmg_put_rows", C.c_int, [C.c_void_p, C.c_int64, C.c_int64, C.c_int, C.POINTER(C.c_uint8), C.c_int64]),
        ("wmg_pack", C.c_int64, [C.POINTER(C.c_uint8), C.c_int64, C.c_int, C.c_int, C.POINTER(C.c_uint8), C.c_int64]),
        ("wmg_unpack", C.c_int, [C.POINTER(C.c_uint8), C.c_int64, C.c_int64, C.c_int, C.c_int, C.POINTER(C.c_uint8)]),
        ("wmg_rebuild", C.c_int, [C.c_void_p, C.c_int64]),
        ("wmg_stats", None, [C.c_void_p, f64]),
        ("wmg_real_cores", C.c_int, [C.c_char_p, i32, C.c_int, i32]),
        ("wmg_cpu_quota", C.c_int, [C.c_char_p]),
        ("wmg_interface", C.c_int, []),
    ):
        try:
            fn = getattr(lib, name)
        except AttributeError:
            raise RuntimeError(f"{path} is older than this code (it has no {name}); "
                               "rebuild it with airllm/csrc/build_muse.sh") from None
        fn.restype, fn.argtypes = res, args
    if lib.wmg_interface() != INTERFACE:
        raise RuntimeError(f"{path} has interface version {lib.wmg_interface()}, this code needs {INTERFACE}; "
                           "rebuild it with airllm/csrc/build_muse.sh from the same commit")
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


class _CopySpans:
    """Prompt-lookup copy spans over a growing token history (the caller appends to `history`)."""

    def __init__(self, history):
        self.history = history
        self.latest = {}   # 3-gram -> latest start p with a token after it (p + 3 < len)
        self.indexed = 0

    def propose(self, limit):
        h, n = self.history, len(self.history)
        for p in range(self.indexed, n - _SPAN_KEY):
            self.latest[tuple(h[p:p + _SPAN_KEY])] = p
        self.indexed = max(self.indexed, n - _SPAN_KEY)
        p = self.latest.get(tuple(h[-_SPAN_KEY:]))
        if p is None:
            return []
        agree = _SPAN_KEY  # extend the match backwards, up to the threshold
        while agree < _SPAN_AGREE and p + _SPAN_KEY - agree - 1 >= 0 \
                and h[p + _SPAN_KEY - agree - 1] == h[n - agree - 1]:
            agree += 1
        span = h[p + _SPAN_KEY:p + _SPAN_KEY + limit]
        return span if agree >= _SPAN_AGREE and len(span) + 1 >= STREAM_MIN else []


class RowCodec:
    """Lossless compression of saved rows by the engine library."""
    def __init__(self, lib, draft):
        self.lib, self.tensors = lib, ((26, 0), (78, 10 * bool(draft)))     # with 512 and 2,048 bytes per position

    def pack(self, kind, n, rows):
        out = np.empty(rows.nbytes + sum(self.tensors[kind]), np.uint8)
        size = self.lib.wmg_pack(_ptr(rows, C.c_uint8), n, *self.tensors[kind], _ptr(out, C.c_uint8), out.nbytes)
        if size < 0:
            raise ValueError("rows cannot be packed")
        packed = muse_saved.buffer(size)
        packed[:] = out[:size]
        return packed

    def unpack(self, kind, n, packed):
        small, big = self.tensors[kind]
        rows = muse_saved.buffer(n * (512 * small + 2048 * big))
        bad = self.lib.wmg_unpack(_ptr(packed, C.c_uint8), packed.nbytes, n, small, big, _ptr(rows, C.c_uint8))
        return None if bad else rows


class WayraMuse:
    """Native Muse Glimmer session. The first `cpu_layers` of the 52 layers run on the CPU, the rest on the GPU.

    cpu_layers=0 shares out the free GPU memory automatically: the chat's history first, then as many
    layers as fit. Layers move to the CPU as the chat grows. It tries to leave WAYRA_SPARE_VRAM_MIB
    (default 256) free for other programs.

    A session owns one sequence. Exhaust or close the current stream before
    starting another. Low-level calls (including close) are not thread-safe;
    do not mix them with active generation. Use only one session per 4 GiB GPU.
    """

    # Token ids whose KV the session holds, or None if unknown (see _forget and _resume).
    _cached = None
    _suspended = _touched = False
    # Optional muse_saved.SavedChats. `chat_note` is stored with the chat that the next request starts or continues.
    saved_chats = None
    chat_note = _note = ""

    def __init__(self, model, drafter=None, *, n_ctx=2048, threads=0, cpu_layers=47, fast_kernel=True,
                 plugins=_PLUGINS, lib=_LIB, prefill_batch=DEFAULT_BATCH):
        self.handle = None
        self.needs_reopen = False
        self.n_ctx = _integer(n_ctx, "context size", 1, 131072)
        threads = _integer(threads, "threads", 0, 64)  # 0: one per real core
        cpu_layers = _integer(cpu_layers, "CPU layers", 0, 52)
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
        if not cpu_layers and self.layout()["gpu_error_ppm"] > 20000:
            _LOG.warning("this llama.cpp adds up attention imprecisely on the GPU: beyond 32,000 tokens more of the work "
                         "stays on the CPU. For more speed there, apply airllm/csrc/ggml_attention_fp32_sums.patch and rebuild it")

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

    def _forget(self):
        # The session no longer matches a known token list. A stream suspended
        # at a yield (someone else is calling in) must not record one either.
        self._cached = None
        self._touched = self._touched or self._suspended

    def reset(self):
        handle = self._session()
        self._forget()
        self._check(self.lib.wmg_reset(handle))
        self._cached = []

    def decode(self, tokens, rows=1, logits=False):
        """Append up to prefill_batch tokens; return the greedy ids (and logits) of the last `rows` positions."""
        handle = self._session()
        self._forget()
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

    def layout(self):
        """Where the work happens now: layers on the CPU, histories copied to the GPU, positions that fit there."""
        out = np.zeros(4, np.int64)
        self._check(self.lib.wmg_layout(self._session(), _ptr(out, C.c_int64)))
        return dict(zip(("cpu_layers", "gpu_histories", "gpu_positions", "gpu_error_ppm"), out.tolist()))

    def rollback(self, n):
        """Drop the last n tokens of the most recent batch."""
        handle = self._session()
        self._forget()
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

    def draft_p(self, anchor, k):
        """Draft exactly k tokens after `anchor`; also return the drafter's top probability at each step."""
        handle = self._session()
        k = _integer(k, "draft length", 1, MAX_ROWS - 1)
        anchor = _token_id(anchor)
        out = np.zeros(k, np.int32)
        probs = np.zeros(k, np.float32)
        n = self.lib.wmg_draft_p(handle, anchor, k, _ptr(out, C.c_int32), _ptr(probs, C.c_float))
        if n < 0:
            self._check(n)
        return out[:n].tolist(), probs[:n].tolist()

    def verify_ids(self, tokens):
        """Append STREAM_MIN..prefill_batch tokens in one streamed pass; return the greedy id after each position."""
        handle = self._session()
        self._forget()
        t = np.array(_token_ids(tokens), dtype=np.int32)
        if not STREAM_MIN <= len(t) <= self.prefill_batch:
            raise ValueError(f"verify_ids needs {STREAM_MIN}..{self.prefill_batch} tokens")
        ids = np.zeros(len(t), np.int32)
        self._check(self.lib.wmg_decode(handle, _ptr(t, C.c_int32), len(t), len(t), _ptr(ids, C.c_int32), None))
        return ids.tolist()

    def _adaptive_draft(self, anchor, cap, left):
        """Draft at the deepest allowed length, then keep the prefix with the most expected tokens per ms."""
        lengths = [n for n in _ADAPTIVE_LENGTHS if n <= cap]
        if not lengths:
            return self.draft(anchor, min(cap, left), 0.0)
        guess, probs = self.draft_p(anchor, lengths[-1])
        reach = np.cumprod(probs)  # probability that the first i+1 guesses all hold
        best = max(lengths, key=lambda n: (1 + reach[:n].sum()) / (_VERIFY_MS[n + 1] + _DRAFT_MS))
        return guess[:min(best, left)]

    def _resume(self, tokens):
        """Keep the session's longest prefix of `tokens`, or reset; return the number of tokens kept.

        The last prompt token is always decoded again, to predict the first output.
        """
        cached, self._cached = self._cached, None
        keep, limit = 0, min(len(cached or ()), len(tokens) - 1)
        while keep < limit and cached[keep] == tokens[keep]:
            keep += 1
        if self.saved_chats is not None:
            tried = None
            for _ in range(8):                      # an unusable piece is removed; then try what is left
                blocks, there = self.saved_chats.find(tokens, self.n_ctx)
                if there - keep < muse_saved.MIN_GAIN or blocks == tried:
                    break
                tried = blocks
                if self._load(blocks, there):
                    self.saved_chats.touch(blocks, there)
                    cached, keep = range(blocks[-1].end), there
                    break
                cached, keep = None, 0              # the session's own conversation is gone
        if keep:
            rc = self.lib.wmg_truncate(self._session(), len(cached), keep)
            if rc < 0:
                self._check(rc)
            if rc == 1:
                return keep
        self.reset()
        return 0

    def _save(self, tokens, final=True):
        """Save the session's rows; `tokens` is all that it holds."""
        def get(a, b, kind):
            rows = muse_saved.buffer(self.saved_chats.row_bytes[kind] * (b - a))
            if self.lib.wmg_get_rows(self._session(), a, b, kind, _ptr(rows, C.c_uint8), rows.nbytes):
                return None
            return rows
        try:
            return self.saved_chats.save(tokens, self.chat_note, get, final)
        except (OSError, MemoryError) as exc:       # saving must never cost the answer
            _LOG.warning("chat not saved: %s", exc)
            return False

    def _load(self, blocks, n):
        """Replace the session's conversation with saved blocks, enough to resume at `n`; False if that is not possible."""
        h = self._session()
        ok = self.lib.wmg_rebuild(h, blocks[-1].end) == 0
        try:
            for block, kind, rows in self.saved_chats.rows(blocks, n) if ok else ():
                if self.lib.wmg_put_rows(h, block.start, block.end, kind, _ptr(rows, C.c_uint8), rows.nbytes):
                    ok = False
                    break
        except (LookupError, OSError, MemoryError) as exc:
            _LOG.warning("saved chat not used: %s", exc)
            return False
        if not ok or self.lib.wmg_rebuild(h, 0):
            _LOG.warning("saved chat not used: %s", self._error())
            return False
        return True

    def _emit(self, token):
        # Calls made while the consumer holds the stream mark it as touched.
        self._suspended = True
        try:
            yield token
        finally:
            self._suspended = False

    def stats(self):
        handle = self._session()
        v = np.zeros(len(_STATS))
        self.lib.wmg_stats(handle, _ptr(v, C.c_double))
        return dict(zip(_STATS, v.tolist()))

    def generate(self, tokens, max_new_tokens, *, n_draft=3, p_min=0.0, proposer=None, eos_ids=(),
                 draft_policy="fixed", copy_spans=False, reuse_cache=False):
        """Greedy generation. Returns (token ids, stats).

        `proposer(history, k)` may return up to k guesses; the DFlash-2 drafter is used when it returns none.
        draft_policy="adaptive" treats n_draft as the maximum and picks 3, 7 or 15 drafter tokens per step
        (p_min is then unused). copy_spans=True verifies long repeats of earlier context in one streamed pass.
        reuse_cache=True keeps the KV of the longest prefix the prompt shares with what the session holds
        (the previous prompt and output, unless low-level calls intervened) and prefills only the rest.
        Prefill batches then differ from a fresh request, so near-tie tokens can differ.
        """
        stats = {}
        stream = self.generate_stream(tokens, max_new_tokens, n_draft=n_draft, p_min=p_min,
                                      proposer=proposer, eos_ids=eos_ids, stats=stats,
                                      draft_policy=draft_policy, copy_spans=copy_spans,
                                      reuse_cache=reuse_cache)
        return list(stream), stats

    def generate_stream(self, tokens, max_new_tokens, *, n_draft=3, p_min=0.0, proposer=None,
                        eos_ids=(), stats=None, draft_policy="fixed", copy_spans=False, reuse_cache=False):
        """Yield only verified IDs, including EOG. Closing stops further work.

        A closed stream keeps what it committed, for reuse_cache. Optional timings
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
            yield from self._generate(tokens, max_new_tokens, n_draft, p_min, proposer, eos_ids, stats,
                                      draft_policy, copy_spans, reuse_cache)
        finally:
            lock.release()

    def _generate(self, tokens, max_new_tokens, n_draft, p_min, proposer, eos_ids, stats,
                  draft_policy="fixed", copy_spans=False, reuse_cache=False):
        tokens = _token_ids(tokens)
        if not tokens:
            raise ValueError("expected a non-empty prompt")
        max_new_tokens = _integer(max_new_tokens, "max_new_tokens", 1, self.n_ctx)
        n_draft = _integer(n_draft, "draft length", 0, MAX_ROWS - 1)
        if draft_policy not in ("fixed", "adaptive"):
            raise ValueError("draft_policy must be 'fixed' or 'adaptive'")
        if not isinstance(copy_spans, bool) or not isinstance(reuse_cache, bool):
            raise ValueError("copy_spans and reuse_cache must be bools")
        if len(tokens) + max_new_tokens > self.n_ctx:
            raise ValueError("generation would exceed the context")
        eos = frozenset(_token_ids(eos_ids))
        self._touched = False
        if reuse_cache:
            start = self._resume(tokens)
            self._note = self.chat_note
        else:
            self.reset()
            start = 0
        saving, saved = reuse_cache and self.saved_chats is not None, start
        t0 = time.perf_counter()
        for i in range(start, len(tokens), self.prefill_batch):
            chunk = tokens[i:i + self.prefill_batch]
            ids = self.decode(chunk, int(i + len(chunk) == len(tokens)))
            if saving and i + len(chunk) - saved >= muse_saved.CHECKPOINT and i + len(chunk) < len(tokens):
                saved = i + len(chunk)
                self._save(tokens[:saved], final=False)
        if saving:
            self._save(tokens)
        kv = list(tokens)  # what the session holds: the prompt, then each step's anchor and accepted guesses
        out = [ids[-1]]
        t1 = time.perf_counter()
        before = self.stats() if stats is not None else None
        steps = drafted = accepted = spans = span_accepted = 0
        history = tokens + out
        lookup = _CopySpans(history) if copy_spans else None
        try:
            yield from self._emit(out[0])
            while len(out) < max_new_tokens and out[-1] not in eos:
                left = max_new_tokens - len(out) - 1
                guess, span = [], False
                if lookup is not None and left >= STREAM_MIN - 1:
                    guess = lookup.propose(min(_SPAN_MAX, left, self.prefill_batch - 1))
                    span = bool(guess)
                k = min(n_draft, left)
                if not span and k > 0:
                    if proposer is not None:
                        guess = _token_ids(islice(proposer(tokens + out, k), k))
                    if not guess and self.has_drafter:
                        guess = (self._adaptive_draft(out[-1], n_draft, left) if draft_policy == "adaptive"
                                 else self.draft(out[-1], k, p_min))
                ids = (self.verify_ids([out[-1]] + guess) if span
                       else self.decode([out[-1]] + guess, len(guess) + 1))
                m = 0
                while m < len(guess) and guess[m] == ids[m]:
                    m += 1
                self.rollback(len(guess) - m)
                kv.append(out[-1])
                kv.extend(guess[:m])
                steps += 1
                drafted += len(guess)
                accepted += m
                if span:
                    spans += 1
                    span_accepted += m
                for t in ids[:m + 1]:
                    out.append(t)
                    history.append(t)
                    yield from self._emit(t)
                    if t in eos or len(out) == max_new_tokens:
                        break
        except GeneratorExit:
            self._cached = None if self._touched else kv
            raise
        else:
            self._cached = None if self._touched else kv
        finally:
            if stats is not None and getattr(self, 'handle', True) is not None:
                t2 = time.perf_counter()
                stats.update({key: value - before[key] for key, value in self.stats().items()})
                stats.update(prefill_s=t1 - t0, decode_s=t2 - t1, steps=steps, reused=start,
                             drafted=drafted, accepted=accepted, spans=spans, span_accepted=span_accepted,
                             decode_tok_s=(len(out) - 1) / (t2 - t1) if len(out) > 1 else 0.0,
                             acceptance=accepted / drafted if drafted else 0.0)

    def close(self):
        self._cached = None
        if getattr(self, "handle", None):
            self.lib.wmg_close(self.handle)
            self.handle = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        self.close()
