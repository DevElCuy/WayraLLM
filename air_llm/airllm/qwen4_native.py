"""Python wrapper for the native Qwen4-35B-A3B decode engine with MTP speculative decoding (experimental).

One sequence, text tokens only, greedy decoding, at most 2048 positions. The trunk GGUF already contains the MTP block.
"""
import codecs
import ctypes as C
import os
from pathlib import Path
import queue
import threading

import numpy as np

_LIB = Path(__file__).resolve().parent / "csrc" / "libwayra_qwen4.so"


def _default_plugins() -> str:
    if explicit := os.environ.get("WAYRA_GGML_PLUGINS"):
        return explicit
    return str(Path(os.environ.get("LLAMA_CPP", "/sandbox/llama.cpp")) / "build-hip/bin")


N_VOCAB, N_BLOCKS, N_EXPERTS, MAX_BATCH, MAX_ROWS = 248320, 41, 256, 32, 4
_STATS = ("prefill_s", "decode_s", "steps", "drafted", "accepted", "trunk_s", "mtp_s", "cpu_moe_s", "gpu_wait_s",
          "expert_calls", "hot_calls", "hot_experts", "hot_bytes", "hot_swaps", "hot_upload_s")
_TOKEN_CB = C.CFUNCTYPE(C.c_int, C.c_int32, C.c_void_p)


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
        ("wq4_generate_cb", C.c_int, [C.c_void_p, i32, C.c_int, C.c_int, C.c_int, i32, C.c_int, i32, f64, _TOKEN_CB, C.c_void_p]),
        ("wq4_set_hot_adapt", C.c_int, [C.c_void_p, C.c_int, C.c_int, C.c_float, C.c_float]),
        ("wq4_refresh_hot", C.c_int, [C.c_void_p, C.c_int, C.c_float, C.c_float]),
        ("wq4_counts", None, [C.c_void_p, i64]),
        ("wq4_vocab_open", C.c_void_p, [C.c_char_p]),
        ("wq4_vocab_close", None, [C.c_void_p]),
        ("wq4_vocab_tokenize", C.c_int, [C.c_void_p, C.c_char_p, C.c_int, C.c_int, C.c_int, i32, C.c_int]),
        ("wq4_vocab_token_to_piece", C.c_int, [C.c_void_p, C.c_int32, C.c_int, C.c_char_p, C.c_int]),
        ("wq4_vocab_eog_ids", C.c_int, [C.c_void_p, i32, C.c_int]),
    ):
        fn = getattr(lib, name)
        fn.restype, fn.argtypes = res, args
    return lib


def _ptr(a, t):
    return a.ctypes.data_as(C.POINTER(t))


class Qwen4Tokenizer:
    """CPU-only GGUF vocabulary wrapper backed by libllama (zero weight loading, zero VRAM)."""

    def __init__(self, trunk):
        self.trunk = str(trunk)
        self.lib, self.handle = _load(), None
        self.handle = self.lib.wq4_vocab_open(self.trunk.encode("utf-8"))
        if not self.handle:
            raise RuntimeError(self.lib.wq4_error().decode("utf-8", errors="replace"))
        self.eog_ids = self._load_eog_ids()

    def _load_eog_ids(self):
        n = self.lib.wq4_vocab_eog_ids(self.handle, None, 0)
        if n <= 0:
            return ()
        buf = np.zeros(n, np.int32)
        self.lib.wq4_vocab_eog_ids(self.handle, _ptr(buf, C.c_int32), n)
        return tuple(int(x) for x in buf.tolist())

    def encode(self, text: str, *, add_special: bool = False, parse_special: bool = True):
        if not text:
            return []
        raw = text.encode("utf-8")
        cap = max(16, len(raw) + 8)
        buf = np.zeros(cap, np.int32)
        n = self.lib.wq4_vocab_tokenize(
            self.handle, raw, len(raw), int(add_special), int(parse_special), _ptr(buf, C.c_int32), cap
        )
        if n == -(1 << 31):
            raise OverflowError("tokenization overflow")
        if n < 0:
            cap = -n
            buf = np.zeros(cap, np.int32)
            n = self.lib.wq4_vocab_tokenize(
                self.handle, raw, len(raw), int(add_special), int(parse_special), _ptr(buf, C.c_int32), cap
            )
            if n < 0:
                raise RuntimeError("wq4_vocab_tokenize failed")
        return buf[:n].tolist()

    def token_bytes(self, token_id: int, *, special: bool = False) -> bytes:
        cap = 64
        buf = C.create_string_buffer(cap)
        n = self.lib.wq4_vocab_token_to_piece(self.handle, int(token_id), int(special), buf, cap)
        if n == -(1 << 31):
            raise OverflowError("token_to_piece overflow")
        if n < 0:
            cap = -n
            buf = C.create_string_buffer(cap)
            n = self.lib.wq4_vocab_token_to_piece(self.handle, int(token_id), int(special), buf, cap)
            if n < 0:
                raise RuntimeError(f"wq4_vocab_token_to_piece failed for token {token_id}")
        return buf.raw[:n]

    def iter_decode_pieces(self, token_ids, *, special: bool = False):
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        for tid in token_ids:
            piece = decoder.decode(self.token_bytes(tid, special=special), final=False)
            if piece:
                yield piece
        tail = decoder.decode(b"", final=True)
        if tail:
            yield tail

    def decode(self, token_ids, *, special: bool = False) -> str:
        return "".join(self.iter_decode_pieces(token_ids, special=special))

    def close(self):
        if getattr(self, "handle", None):
            self.lib.wq4_vocab_close(self.handle)
            self.handle = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        self.close()


class WayraQwen4:
    """Native Qwen4-35B-A3B session.

    `hot_counts` is a [41, 256] array of expert use counts; the most used experts that fit in `hot_mib` are kept in VRAM.
    """

    def __init__(self, trunk, ple=None, *, n_ctx=2048, threads=6, hot_mib=0, hot_counts=None,
                 hot_adapt_interval=0, hot_adapt_max_swaps=24, hot_adapt_decay=0.82, hot_adapt_min_gain=1.5,
                 plugins=None):
        trunk = str(trunk)
        ple = str(ple or trunk.replace("-00001-of-", "-00002-of-"))
        plugins = _default_plugins() if plugins is None else str(plugins)
        self.trunk = trunk
        self.n_ctx = int(n_ctx)
        self.lib, self.handle = _load(), None
        if hot_adapt_interval < 0 or hot_adapt_max_swaps < 0 or not (0.0 <= hot_adapt_decay <= 1.0) or hot_adapt_min_gain < 0.0:
            raise ValueError("invalid hot adaptation parameters")
        counts = None
        if hot_counts is not None:
            counts = np.ascontiguousarray(hot_counts, np.int64)
            if counts.shape != (N_BLOCKS, N_EXPERTS):
                raise ValueError("hot_counts must have shape (41, 256)")
        elif hot_mib and hot_adapt_interval <= 0:
            raise ValueError("hot_mib needs hot_counts (or hot_adapt_interval > 0 for online adaptation)")
        self.handle = self.lib.wq4_open(trunk.encode(), ple.encode(), plugins.encode(), n_ctx, threads,
                                        int(hot_mib) << 20, None if counts is None else _ptr(counts, C.c_int64))
        if not self.handle:
            raise RuntimeError(self._error())
        if hot_adapt_interval > 0:
            self.set_hot_adapt(
                interval=hot_adapt_interval,
                max_swaps=hot_adapt_max_swaps,
                decay=hot_adapt_decay,
                min_gain=hot_adapt_min_gain,
            )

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

    def generate_stream(self, tokens, max_new_tokens, *, n_draft=1, eos_ids=(), stats=None):
        """Yield generated token IDs live as they are produced by the native C++ decode loop."""
        t = np.ascontiguousarray(tokens, np.int32)
        eos_list = list(eos_ids)
        e = np.ascontiguousarray(eos_list or [-1], np.int32)
        if t.ndim != 1 or not len(t) or max_new_tokens < 1:
            raise ValueError("expected a non-empty prompt and a positive token count")

        out = np.zeros(max_new_tokens, np.int32)
        st = np.zeros(len(_STATS), np.float64)
        q_items = queue.SimpleQueue()
        abort = threading.Event()
        err_holder = []

        @_TOKEN_CB
        def _on_tok(tok_id, _arg):
            if abort.is_set():
                return 1
            q_items.put(int(tok_id))
            return 1 if abort.is_set() else 0

        def _worker():
            try:
                n = self.lib.wq4_generate_cb(
                    self.handle, _ptr(t, C.c_int32), len(t), int(max_new_tokens), int(n_draft),
                    _ptr(e, C.c_int32), len(eos_list), _ptr(out, C.c_int32), _ptr(st, C.c_double),
                    _on_tok, None,
                )
                if n < 0:
                    err_holder.append(RuntimeError(self._error()))
                elif stats is not None:
                    s = dict(zip(_STATS, st.tolist()))
                    s["decode_tok_s"] = (n - 1) / s["decode_s"] if n > 1 and s["decode_s"] > 0 else 0.0
                    s["acceptance"] = s["accepted"] / s["drafted"] if s["drafted"] else 0.0
                    stats.update(s)
            except BaseException as exc:  # pragma: no cover
                err_holder.append(exc)
            finally:
                q_items.put(None)

        worker = threading.Thread(target=_worker, daemon=True)
        worker.start()
        try:
            while True:
                item = q_items.get()
                if item is None:
                    break
                yield item
            if err_holder:
                raise err_holder[0]
        finally:
            abort.set()
            worker.join()

    def set_hot_adapt(self, *, interval: int = 32, max_swaps: int = 24, decay: float = 0.82, min_gain: float = 1.5):
        """Configure online GPU hot-expert bank adaptation during generation (`interval=0` disables)."""
        self._check(self.lib.wq4_set_hot_adapt(
            self.handle, int(interval), int(max_swaps), float(decay), float(min_gain)
        ))

    def refresh_hot(self, *, max_swaps: int = 24, decay: float = 0.82, min_gain: float = 1.5) -> int:
        """Swap up to `max_swaps` hotter non-resident experts into the GPU hot bank; returns swaps performed."""
        n = self.lib.wq4_refresh_hot(self.handle, int(max_swaps), float(decay), float(min_gain))
        if n < 0:
            raise RuntimeError(self._error())
        return int(n)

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
