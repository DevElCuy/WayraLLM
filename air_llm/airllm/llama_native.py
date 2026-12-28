"""Reusable Python wrapper for WayraLLM's libllama 4 GB-class inference shim (`libwayra_llama.so`).

Supports single-sequence greedy text generation with partial GPU layer offload (`n_gpu_layers`),
host-side MoE offloading (`cpu_moe`), GPU MoE expert caching (`moe_cache_mib`, `moe_cache_cpu_share`),
compact ubatch + Q8_0 KV cache (`n_ubatch`, `kv_q8`), cross-request KV prefix reuse when MTP is inactive, and
two-tier lossless speculative decoding (zero-VRAM copy-span + built-in on-GPU MTP draft head).
"""
import codecs
import ctypes as C
import math
from pathlib import Path
import queue
import threading

import numpy as np

from ._native_runtime import default_plugins as _default_plugins, shim_path

_LIB = Path(__file__).resolve().parent / "csrc" / "libwayra_llama.so"
_STATS = ("prefill_s", "decode_s", "reused_tokens", "prefilled_tokens", "generated_tokens", "mean_accepted")
_TOKEN_CB = C.CFUNCTYPE(C.c_int, C.c_int32, C.c_void_p)


def _load():
    lib = C.CDLL(str(shim_path(_LIB)))
    i32, f32, f64 = (C.POINTER(t) for t in (C.c_int32, C.c_float, C.c_double))
    for name, res, args in (
        ("wll_error", C.c_char_p, []),
        ("wll_cancel_create", C.c_void_p, []),
        ("wll_cancel_set", None, [C.c_void_p]),
        ("wll_cancel_destroy", None, [C.c_void_p]),
        ("wll_open_ex", C.c_void_p, [
            C.c_char_p, C.c_char_p, C.c_int32, C.c_int32, C.c_int32, C.c_int32,
            C.c_int32, C.c_int32, C.c_int64, C.c_float, C.c_int32, C.c_int32, C.c_int32,
        ]),
        ("wll_close", None, [C.c_void_p]),
        ("wll_n_vocab", C.c_int32, [C.c_void_p]),
        ("wll_n_ctx", C.c_int32, [C.c_void_p]),
        ("wll_has_mtp", C.c_int32, [C.c_void_p]),
        ("wll_n_rs_seq", C.c_int32, [C.c_void_p]),
        ("wll_last_verify_steps", C.c_int32, [C.c_void_p]),
        ("wll_add_bos", C.c_int32, [C.c_void_p]),
        ("wll_bos_id", C.c_int32, [C.c_void_p]),
        ("wll_is_eog", C.c_int32, [C.c_void_p, C.c_int32]),
        ("wll_chat_template", C.c_char_p, [C.c_void_p]),
        ("wll_tokenize", C.c_int32, [C.c_void_p, C.c_char_p, C.c_int32, C.c_int32, C.c_int32, i32, C.c_int32]),
        ("wll_token_to_piece", C.c_int32, [C.c_void_p, C.c_int32, C.c_int32, C.c_char_p, C.c_int32]),
        ("wll_reset", C.c_int32, [C.c_void_p]),
        ("wll_eval_logits", C.c_int32, [C.c_void_p, i32, C.c_int32, C.c_int32, f32]),
        ("wll_generate_cb", C.c_int32, [
            C.c_void_p, i32, C.c_int32, C.c_int32, C.c_int32, C.c_void_p, f64, _TOKEN_CB, C.c_void_p,
        ]),
    ):
        fn = getattr(lib, name)
        fn.restype, fn.argtypes = res, args
    return lib


def _ptr(a, t):
    return a.ctypes.data_as(C.POINTER(t))


class WayraLlama:
    """Reusable native libllama session for 4 GB-class ternary/dense and MoE GGUF models."""

    def __init__(
        self,
        model_path,
        *,
        n_ctx: int = 4096,
        n_batch: int = 512,
        n_ubatch: int = 128,
        threads: int = 2,
        n_gpu_layers: int = -1,
        cpu_moe: bool = True,
        moe_cache_mib: int = 0,
        moe_cache_cpu_share: float = 0.0,
        kv_q8: bool = True,
        n_draft: int = 0,
        copy_spans: bool = True,
        reuse_cache: bool = True,
        plugins=None,
    ):
        if int(n_ctx) < 1 or int(n_batch) < 1 or int(n_ubatch) < 1 or int(threads) < 1:
            raise ValueError("n_ctx, n_batch, n_ubatch, and threads must be >= 1")
        if int(moe_cache_mib) < 0:
            raise ValueError("moe_cache_mib must be >= 0")
        if not (0 <= int(n_draft) <= 16):
            raise ValueError("n_draft must be in 0..16")
        share = float(moe_cache_cpu_share)
        if not math.isfinite(share) or not (0.0 <= share <= 1.0):
            raise ValueError("moe_cache_cpu_share must be in [0.0, 1.0]")

        self.model_path = str(model_path)
        self.reuse_cache = bool(reuse_cache)
        plugins_str = _default_plugins() if plugins is None else str(plugins)
        self.lib, self.handle = _load(), None
        self.handle = self.lib.wll_open_ex(
            self.model_path.encode("utf-8"),
            plugins_str.encode("utf-8"),
            int(n_ctx),
            int(n_batch),
            int(n_ubatch),
            int(threads),
            int(n_gpu_layers),
            1 if cpu_moe else 0,
            int(moe_cache_mib) << 20,
            share,
            int(kv_q8),
            int(n_draft),
            1 if copy_spans else 0,
        )
        if not self.handle:
            raise RuntimeError(self._error())
        self.n_vocab = int(self.lib.wll_n_vocab(self.handle))
        self.n_ctx = int(self.lib.wll_n_ctx(self.handle))
        self.has_mtp = bool(self.lib.wll_has_mtp(self.handle))
        self.n_rs_seq = int(self.lib.wll_n_rs_seq(self.handle))
        self.add_bos = bool(self.lib.wll_add_bos(self.handle))
        self.bos_id = int(self.lib.wll_bos_id(self.handle))
        raw_tmpl = self.lib.wll_chat_template(self.handle)
        self.chat_template = raw_tmpl.decode("utf-8", errors="replace") if raw_tmpl else ""

    def _error(self) -> str:
        raw = self.lib.wll_error()
        return raw.decode("utf-8", errors="replace") if raw else "wayra_llama error"

    def _require_open(self):
        if not self.handle:
            raise RuntimeError("WayraLlama session is closed")

    def is_eog(self, token_id: int) -> bool:
        self._require_open()
        return bool(self.lib.wll_is_eog(self.handle, int(token_id)))

    def encode(self, text: str, *, add_special: bool = False, parse_special: bool = True):
        self._require_open()
        if not text:
            return []
        raw = text.encode("utf-8")
        cap = max(16, len(raw) + 8)
        buf = np.zeros(cap, np.int32)
        n = self.lib.wll_tokenize(
            self.handle, raw, len(raw), int(add_special), int(parse_special), _ptr(buf, C.c_int32), cap
        )
        if n == -(1 << 31):
            raise OverflowError("tokenization overflow")
        if n < 0:
            cap = -n
            buf = np.zeros(cap, np.int32)
            n = self.lib.wll_tokenize(
                self.handle, raw, len(raw), int(add_special), int(parse_special), _ptr(buf, C.c_int32), cap
            )
            if n < 0:
                raise RuntimeError(self._error())
        return buf[:n].tolist()

    def token_bytes(self, token_id: int, *, special: bool = False) -> bytes:
        self._require_open()
        cap = 64
        buf = C.create_string_buffer(cap)
        n = self.lib.wll_token_to_piece(self.handle, int(token_id), int(special), buf, cap)
        if n == -(1 << 31):
            raise OverflowError("token_to_piece overflow")
        if n < 0:
            cap = -n
            buf = C.create_string_buffer(cap)
            n = self.lib.wll_token_to_piece(self.handle, int(token_id), int(special), buf, cap)
            if n < 0:
                raise RuntimeError(self._error())
        return buf.raw[:n]

    def decode(self, token_ids, *, special: bool = False) -> str:
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        parts = []
        for tid in token_ids:
            piece = decoder.decode(self.token_bytes(tid, special=special), final=False)
            if piece:
                parts.append(piece)
        tail = decoder.decode(b"", final=True)
        if tail:
            parts.append(tail)
        return "".join(parts)

    def reset(self):
        self._require_open()
        if self.lib.wll_reset(self.handle) != 0:
            raise RuntimeError(self._error())

    def eval_logits(self, token_ids, *, pos0: int = 0) -> np.ndarray:
        self._require_open()
        toks = np.ascontiguousarray(token_ids, np.int32)
        if toks.ndim != 1 or len(toks) < 1:
            raise ValueError("token_ids must be a non-empty 1-D sequence")
        out = np.empty(self.n_vocab, np.float32)
        rc = self.lib.wll_eval_logits(
            self.handle, _ptr(toks, C.c_int32), len(toks), int(pos0), _ptr(out, C.c_float)
        )
        if rc != 0:
            raise RuntimeError(self._error())
        return out

    def prefix_reuse_enabled(self, reuse_cache=None) -> bool:
        """Effective policy; MTP always starts from a freshly prefetched prefix."""
        requested = self.reuse_cache if reuse_cache is None else bool(reuse_cache)
        return requested and not self.has_mtp

    def generate(self, prompt_ids, max_new: int, *, reuse_cache=None):
        self._require_open()
        prompt = np.ascontiguousarray(prompt_ids, np.int32)
        if prompt.ndim != 1 or len(prompt) < 1:
            raise ValueError("prompt_ids must be non-empty")
        use_cache = self.prefix_reuse_enabled(reuse_cache)
        out_ids = []
        stats = np.zeros(6, np.float64)

        @_TOKEN_CB
        def _cb(tid, _user):
            out_ids.append(int(tid))
            return 0

        rc = self.lib.wll_generate_cb(
            self.handle,
            _ptr(prompt, C.c_int32),
            len(prompt),
            int(max_new),
            1 if use_cache else 0,
            None,
            _ptr(stats, C.c_double),
            _cb,
            None,
        )
        if rc < 0:
            raise RuntimeError(self._error())
        d = dict(zip(_STATS, stats[: len(_STATS)].tolist()))
        d["prefix_reuse_enabled"] = use_cache
        d["verify_steps"] = int(self.lib.wll_last_verify_steps(self.handle))
        d["decode_tok_s"] = (len(out_ids) - 1) / d["decode_s"] if len(out_ids) > 1 and d["decode_s"] > 0 else 0.0
        return out_ids, d

    def generate_stream(self, prompt_ids, max_new: int, *, reuse_cache=None, stats_out=None):
        self._require_open()
        prompt = np.ascontiguousarray(prompt_ids, np.int32)
        if prompt.ndim != 1 or len(prompt) < 1:
            raise ValueError("prompt_ids must be non-empty")
        use_cache = self.prefix_reuse_enabled(reuse_cache)
        q: queue.Queue = queue.Queue()
        cancel = threading.Event()
        cancel_tok = self.lib.wll_cancel_create()
        if not cancel_tok:
            raise MemoryError("wll_cancel_create failed")
        sentinel = object()

        def _worker():
            stats = np.zeros(6, np.float64)

            @_TOKEN_CB
            def _cb(tid, _user):
                if cancel.is_set():
                    return 1
                q.put(int(tid))
                return 0

            try:
                rc = self.lib.wll_generate_cb(
                    self.handle,
                    _ptr(prompt, C.c_int32),
                    len(prompt),
                    int(max_new),
                    1 if use_cache else 0,
                    cancel_tok,
                    _ptr(stats, C.c_double),
                    _cb,
                    None,
                )
                if rc < 0:
                    q.put(RuntimeError(self._error()))
                elif stats_out is not None:
                    stats_out.update(zip(_STATS, stats[: len(_STATS)].tolist()))
                    stats_out["prefix_reuse_enabled"] = use_cache
                    stats_out["verify_steps"] = int(self.lib.wll_last_verify_steps(self.handle))
            except BaseException as exc:
                q.put(exc)
            finally:
                q.put(sentinel)

        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()
        try:
            while True:
                item = q.get()
                if item is sentinel:
                    break
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            self.lib.wll_cancel_set(cancel_tok)
            cancel.set()
            thread.join()
            self.lib.wll_cancel_destroy(cancel_tok)

    def close(self):
        if getattr(self, "handle", None):
            self.lib.wll_close(self.handle)
            self.handle = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        self.close()
