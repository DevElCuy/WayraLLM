"""Python wrapper for WayraLLM's Level 3 native Ternary Bonsai 2.5 27B engine (`libwayra_bonsai.so`).

Conforms to WAYRALLM_MODEL_PROTOCOL.md §1 Level 3 ("Own engine on GGML"):
  - Trunk layers [0 .. cpu_layers-1] stay in read-only pageable mmap and stream through one
    shared ~107 MiB GPU staging slot when GPU is active (or run on CpuTrunk AVX2/AVX-512 when
    CPU-only or `WAYRA_BONSAI_STREAM_GPU=0`).
  - Trunk layers [cpu_layers .. 63], output head, and optional MTP block 64 stay resident on
    WayraLLM-owned GGML GPU graphs within a strict VRAM budget.
  - Tokenization uses a vocab-only GGUF loader (zero weights, zero VRAM); never executes chat templates.
  - Lossless two-tier greedy speculative decoding (zero-VRAM n-gram copy spans -> GPU MTP block 64)
    verified in multi-token PTQ1_0 tiles with bit-identical GDN + attention rollback.
"""

import codecs
import ctypes as C
import operator
import os
import time
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np

from ._native_runtime import default_plugins, shim_path

_LIB = Path(__file__).resolve().parent / "csrc" / "libwayra_bonsai.so"

INTERFACE = 1
N_VOCAB = 248320
N_LAYERS = 64
D_MODEL = 5120
MAX_TILE = 10
MAX_DRAFT = MAX_TILE - 1  # up to 9 draft tokens + 1 anchor on GPU (kMaxGpuRollback=10; capped to 7 on CPU ptq_tile=8)
DEFAULT_CPU_LAYERS = 33   # 33 double-buffered mmap + 31 resident GPU layers + GPU state_prev + head + MTP (~3831 MiB peak on T4, < 3900 MiB)
DEFAULT_N_DRAFT = 5
DEFAULT_CPU_N_DRAFT = 2   # Pure-CPU (cpu_layers=64) MTP sweet spot (~5.8 tok/s across code & prose)
DEFAULT_MAX_VRAM_MIB = 3900

_STATS = ("cpu_s", "gpu_s", "mtp_s", "passes", "tokens", "drafted", "accepted", "rollbacks")

# Zero-VRAM n-gram copy-span proposer tuning.
_SPAN_KEY = 3
_SPAN_AGREE = 4


def _bind_lib(lib):
    """Bind ctypes signatures on a loaded CDLL (or mock library in unit tests) and verify INTERFACE."""
    i32 = C.POINTER(C.c_int32)
    f32 = C.POINTER(C.c_float)
    f64 = C.POINTER(C.c_double)
    for name, res, args in (
        ("wbn_interface", C.c_int32, []),
        ("wbn_error", C.c_char_p, []),
        ("wbn_open", C.c_void_p, [C.c_char_p, C.c_char_p, C.c_int32, C.c_int32, C.c_int32, C.c_int32, C.c_int32, C.c_int32]),
        ("wbn_close", None, [C.c_void_p]),
        ("wbn_reset", C.c_int32, [C.c_void_p]),
        ("wbn_needs_reopen", C.c_int32, [C.c_void_p]),
        ("wbn_n_vocab", C.c_int32, [C.c_void_p]),
        ("wbn_n_ctx", C.c_int32, [C.c_void_p]),
        ("wbn_n_past", C.c_int32, [C.c_void_p]),
        ("wbn_cpu_layers", C.c_int32, [C.c_void_p]),
        ("wbn_has_mtp", C.c_int32, [C.c_void_p]),
        ("wbn_max_rollback", C.c_int32, [C.c_void_p]),
        ("wbn_vram_bytes", C.c_int64, [C.c_void_p]),
        ("wbn_device_name", C.c_char_p, [C.c_void_p]),
        ("wbn_decode", C.c_int32, [C.c_void_p, i32, C.c_int32, C.c_int32, i32, f32]),
        ("wbn_decode_with_residuals", C.c_int32, [C.c_void_p, i32, C.c_int32, i32, f32, f32]),
        ("wbn_rollback", C.c_int32, [C.c_void_p, C.c_int32]),
        ("wbn_draft_mtp", C.c_int32, [C.c_void_p, C.c_int32, C.c_int32, i32]),
        ("wbn_stats", None, [C.c_void_p, f64]),
        ("wbn_note_speculative", None, [C.c_void_p, C.c_int32, C.c_int32]),
        ("wbn_vocab_open", C.c_void_p, [C.c_char_p]),
        ("wbn_vocab_close", None, [C.c_void_p]),
        ("wbn_vocab_tokenize", C.c_int32, [C.c_void_p, C.c_char_p, C.c_int32, C.c_int32, C.c_int32, i32, C.c_int32]),
        ("wbn_vocab_token_to_piece", C.c_int32, [C.c_void_p, C.c_int32, C.c_int32, C.c_char_p, C.c_int32]),
        ("wbn_vocab_eog_ids", C.c_int32, [C.c_void_p, i32, C.c_int32]),
        ("wbn_vocab_chat_template", C.c_char_p, [C.c_void_p]),
        ("wbn_vocab_bos_id", C.c_int32, [C.c_void_p]),
        ("wbn_vocab_add_bos", C.c_int32, [C.c_void_p]),
    ):
        try:
            fn = getattr(lib, name)
        except AttributeError:
            raise RuntimeError(
                f"libwayra_bonsai.so is missing symbol {name!r}; rebuild with airllm/csrc/build_bonsai.sh"
            ) from None
        fn.restype = res
        fn.argtypes = args

    abi = int(lib.wbn_interface())
    if abi != INTERFACE:
        raise RuntimeError(
            f"libwayra_bonsai.so ABI version {abi} does not match expected {INTERFACE}; "
            "rebuild with airllm/csrc/build_bonsai.sh"
        )
    return lib


def _load(path: Optional[Union[str, Path]] = None):
    if path is not None and not isinstance(path, (str, Path, os.PathLike)):
        # Allow injecting a mock library object directly in unit tests.
        return _bind_lib(path)
    resolved = shim_path(_LIB) if path is None else Path(path)
    return _bind_lib(C.CDLL(str(resolved)))


def _ptr(arr: np.ndarray, ctype):
    return arr.ctypes.data_as(C.POINTER(ctype))


def _integer(value, label: str, least: int, greatest: int) -> int:
    if not isinstance(value, (bool, np.bool_)):
        try:
            number = operator.index(value)
        except TypeError:
            pass
        else:
            if least <= number <= greatest:
                return number
    raise ValueError(f"{label} must be an integer in {least}..{greatest}")


def _token_id(value) -> int:
    return _integer(value, "token ID", 0, N_VOCAB - 1)


def _token_ids(values) -> List[int]:
    if isinstance(values, np.ndarray) and values.ndim != 1:
        raise ValueError("expected one-dimensional token IDs")
    try:
        return [_token_id(t) for t in values]
    except TypeError as exc:
        raise ValueError("expected a sequence of token IDs") from exc


class _CopySpans:
    """Zero-VRAM prompt/history n-gram copy-span proposer over a growing token list."""

    def __init__(self, history: List[int]):
        self.history = history
        self.latest: Dict[Tuple[int, ...], int] = {}
        self.indexed = 0

    def propose(self, limit: int) -> List[int]:
        if limit <= 0:
            return []
        h = self.history
        n = len(h)
        if n <= _SPAN_KEY:
            return []
        # Index all complete 3-grams strictly before the trailing 3-gram.
        for p in range(self.indexed, n - _SPAN_KEY):
            self.latest[tuple(h[p:p + _SPAN_KEY])] = p
        self.indexed = max(self.indexed, n - _SPAN_KEY)

        key = tuple(h[-_SPAN_KEY:])
        p = self.latest.get(key)
        if p is None or p + _SPAN_KEY >= n:
            return []

        agree = _SPAN_KEY
        while (
            agree < _SPAN_AGREE
            and p + _SPAN_KEY - agree - 1 >= 0
            and n - agree - 1 >= 0
            and h[p + _SPAN_KEY - agree - 1] == h[n - agree - 1]
        ):
            agree += 1
        if agree < _SPAN_AGREE:
            return []
        # Never read past the current suffix start to avoid trivial overlap loops.
        avail = min(limit, n - _SPAN_KEY - (p + _SPAN_KEY))
        if avail <= 0:
            return []
        return list(h[p + _SPAN_KEY:p + _SPAN_KEY + avail])


class BonsaiTokenizer:
    """Vocab-only GGUF tokenizer backed by libwayra_bonsai.so (zero weights, zero VRAM)."""

    def __init__(self, model_path: Union[str, Path], *, lib=None):
        self.model_path = str(model_path)
        self.lib = _load(lib)
        self.handle = self.lib.wbn_vocab_open(os.fsencode(self.model_path))
        if not self.handle:
            err = self.lib.wbn_error()
            raise RuntimeError(err.decode("utf-8", errors="replace") if err else "wbn_vocab_open failed")
        self.eog_ids: Tuple[int, ...] = self._load_eog_ids()
        self._eog_set = frozenset(self.eog_ids)
        raw_tmpl = self.lib.wbn_vocab_chat_template(self.handle)
        self.chat_template: str = raw_tmpl.decode("utf-8", errors="replace") if raw_tmpl else ""
        self.bos_id: int = int(self.lib.wbn_vocab_bos_id(self.handle))
        self.add_bos: bool = bool(self.lib.wbn_vocab_add_bos(self.handle))

    def _load_eog_ids(self) -> Tuple[int, ...]:
        n = int(self.lib.wbn_vocab_eog_ids(self.handle, None, 0))
        if n <= 0:
            return ()
        buf = np.zeros(n, dtype=np.int32)
        self.lib.wbn_vocab_eog_ids(self.handle, _ptr(buf, C.c_int32), n)
        return tuple(int(x) for x in buf.tolist())

    def is_eog(self, token_id: int) -> bool:
        return int(token_id) in self._eog_set

    def encode(self, text: str, *, add_special: bool = False, parse_special: bool = True) -> List[int]:
        if not self.handle:
            raise RuntimeError("BonsaiTokenizer is closed")
        if not text:
            return []
        raw = text.encode("utf-8")
        cap = max(16, len(raw) + 8)
        buf = np.zeros(cap, dtype=np.int32)
        n = int(self.lib.wbn_vocab_tokenize(
            self.handle, raw, len(raw), int(add_special), int(parse_special), _ptr(buf, C.c_int32), cap
        ))
        if n == -(1 << 31):
            raise OverflowError("tokenization overflow")
        if n < 0:
            cap = -n
            buf = np.zeros(cap, dtype=np.int32)
            n = int(self.lib.wbn_vocab_tokenize(
                self.handle, raw, len(raw), int(add_special), int(parse_special), _ptr(buf, C.c_int32), cap
            ))
            if n < 0:
                raise RuntimeError("wbn_vocab_tokenize failed")
        return [int(x) for x in buf[:n].tolist()]

    def token_bytes(self, token_id: int, *, special: bool = False) -> bytes:
        if not self.handle:
            raise RuntimeError("BonsaiTokenizer is closed")
        cap = 64
        buf = C.create_string_buffer(cap)
        n = int(self.lib.wbn_vocab_token_to_piece(self.handle, int(token_id), int(special), buf, cap))
        if n == -(1 << 31):
            raise OverflowError("token_to_piece overflow")
        if n < 0:
            cap = -n
            buf = C.create_string_buffer(cap)
            n = int(self.lib.wbn_vocab_token_to_piece(self.handle, int(token_id), int(special), buf, cap))
            if n < 0:
                raise RuntimeError(f"wbn_vocab_token_to_piece failed for token {token_id}")
        return buf.raw[:n]

    def iter_decode_pieces(self, token_ids: Iterable[int], *, special: bool = False) -> Iterator[str]:
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        for tid in token_ids:
            piece = decoder.decode(self.token_bytes(tid, special=special), final=False)
            if piece:
                yield piece
        tail = decoder.decode(b"", final=True)
        if tail:
            yield tail

    def decode(self, token_ids: Iterable[int], *, special: bool = False) -> str:
        return "".join(self.iter_decode_pieces(token_ids, special=special))

    def close(self):
        if getattr(self, "handle", None):
            self.lib.wbn_vocab_close(self.handle)
            self.handle = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        self.close()


class WayraBonsai:
    """Level 3 native Ternary Bonsai 2.5 27B session.

    Single active sequence, greedy decoding with exact two-tier speculative verification
    (zero-VRAM copy spans -> GPU MTP block 64) and bit-identical GDN + attention rollback.
    """

    def __init__(
        self,
        model: Union[str, Path],
        *,
        n_ctx: int = 2048,
        threads: int = 0,
        cpu_layers: int = DEFAULT_CPU_LAYERS,
        kv_f32: bool = False,
        use_mtp: Optional[bool] = None,
        max_vram_mib: int = DEFAULT_MAX_VRAM_MIB,
        plugins: Optional[Union[str, Path]] = None,
        lib=None,
    ):
        self.handle = None
        self.needs_reopen = False
        self._cached: Optional[List[int]] = None
        self._suspended = False
        self._touched = False

        self.model_path = str(model)
        self.n_ctx = _integer(n_ctx, "n_ctx", 1, 131072)
        threads = _integer(threads, "threads", 0, 128)
        cpu_layers = _integer(cpu_layers, "cpu_layers", 0, N_LAYERS)
        max_vram_mib = _integer(max_vram_mib, "max_vram_mib", 0, 1024 * 1024)
        eff_mtp = True if use_mtp is None else use_mtp
        if not isinstance(kv_f32, bool) or not isinstance(eff_mtp, bool):
            raise ValueError("kv_f32 and use_mtp must be booleans")

        self.lib = _load(lib)
        plugins_str = default_plugins() if plugins is None else str(plugins)
        self.handle = self.lib.wbn_open(
            os.fsencode(self.model_path),
            os.fsencode(plugins_str),
            self.n_ctx,
            threads,
            cpu_layers,
            int(kv_f32),
            int(eff_mtp),
            max_vram_mib,
        )
        if not self.handle:
            raise RuntimeError(self._error())

        self.cpu_layers = int(self.lib.wbn_cpu_layers(self.handle))
        self.has_mtp = bool(self.lib.wbn_has_mtp(self.handle))
        self.max_rollback = int(self.lib.wbn_max_rollback(self.handle))
        self.vram_bytes = int(self.lib.wbn_vram_bytes(self.handle))
        raw_dev = self.lib.wbn_device_name(self.handle)
        self.device_name = raw_dev.decode("utf-8", errors="replace") if raw_dev else "cpu"
        self._cached = []

    def _error(self) -> str:
        raw = self.lib.wbn_error()
        return raw.decode("utf-8", errors="replace") if raw else "unknown wayra_bonsai error"

    def _check(self, rc: int):
        if rc:
            self.needs_reopen = bool(self.lib.wbn_needs_reopen(self.handle))
            raise RuntimeError(self._error())

    def _session(self):
        if not self.handle:
            raise RuntimeError("Bonsai session is closed")
        if self.needs_reopen:
            raise RuntimeError("Bonsai session poisoned after fatal error; close and reopen")
        return self.handle

    def _forget(self):
        self._cached = None
        self._touched = self._touched or self._suspended

    @property
    def n_past(self) -> int:
        return int(self.lib.wbn_n_past(self._session()))

    def reset(self):
        handle = self._session()
        self._forget()
        self._check(int(self.lib.wbn_reset(handle)))
        self._cached = []

    def decode(
        self,
        tokens: Sequence[int],
        rows: int = 1,
        *,
        return_logits: bool = False,
    ) -> Union[List[int], Tuple[List[int], np.ndarray]]:
        """Append tokens; return greedy argmax IDs (and optional FP32 logits) for the trailing `rows` tokens."""
        handle = self._session()
        self._forget()
        ids_in = np.array(_token_ids(tokens), dtype=np.int32)
        if len(ids_in) < 1:
            raise ValueError("tokens must be non-empty")
        rows = _integer(rows, "rows", 0, min(len(ids_in), MAX_TILE))
        out_ids = np.zeros(max(rows, 1), dtype=np.int32)
        out_logits = np.zeros((rows, N_VOCAB), dtype=np.float32) if (return_logits and rows > 0) else None
        self._check(int(self.lib.wbn_decode(
            handle,
            _ptr(ids_in, C.c_int32),
            len(ids_in),
            rows,
            _ptr(out_ids, C.c_int32) if rows > 0 else None,
            _ptr(out_logits, C.c_float) if out_logits is not None else None,
        )))
        result_ids = [int(x) for x in out_ids[:rows].tolist()]
        return (result_ids, out_logits) if return_logits else result_ids

    def eval_residuals(self, tokens: Sequence[int]) -> Tuple[int, np.ndarray, np.ndarray]:
        """Decode tokens and return (greedy_id, logits[248320], residuals[64, 5120]) for the final token."""
        handle = self._session()
        self._forget()
        ids_in = np.array(_token_ids(tokens), dtype=np.int32)
        if len(ids_in) < 1:
            raise ValueError("tokens must be non-empty")
        out_id = np.zeros(1, dtype=np.int32)
        out_logits = np.zeros(N_VOCAB, dtype=np.float32)
        out_res = np.zeros((N_LAYERS, D_MODEL), dtype=np.float32)
        self._check(int(self.lib.wbn_decode_with_residuals(
            handle,
            _ptr(ids_in, C.c_int32),
            len(ids_in),
            _ptr(out_id, C.c_int32),
            _ptr(out_logits, C.c_float),
            _ptr(out_res, C.c_float),
        )))
        return int(out_id[0]), out_logits, out_res

    def rollback(self, n_drop: int):
        """Exact bit-identical rollback of `n_drop` tokens from the latest batch."""
        handle = self._session()
        self._forget()
        n_drop = _integer(n_drop, "n_drop", 0, self.max_rollback)
        self._check(int(self.lib.wbn_rollback(handle, n_drop)))

    def draft_mtp(self, anchor_token: int, k: int) -> List[int]:
        """Propose up to `k` chained greedy draft tokens using GPU MTP block 64."""
        handle = self._session()
        if not self.has_mtp:
            return []
        anchor_token = _token_id(anchor_token)
        max_k = min(MAX_DRAFT, max(0, self.max_rollback - 1))
        if max_k < 1:
            raise ValueError("MTP drafting requires max_rollback >= 2")
        k = _integer(k, "k", 1, max_k)
        out = np.zeros(k, dtype=np.int32)
        made = int(self.lib.wbn_draft_mtp(handle, anchor_token, k, _ptr(out, C.c_int32)))
        if made < 0:
            self._check(made)
        return [int(x) for x in out[:made].tolist()]

    def stats(self) -> Dict[str, float]:
        buf = np.zeros(len(_STATS), dtype=np.float64)
        if self.handle:
            self.lib.wbn_stats(self.handle, _ptr(buf, C.c_double))
        return dict(zip(_STATS, buf.tolist()))

    def _raw_decode(self, tokens: List[int], rows: int) -> List[int]:
        handle = self._session()
        arr = np.array(tokens, dtype=np.int32)
        out = np.zeros(max(rows, 1), dtype=np.int32)
        self._check(int(self.lib.wbn_decode(
            handle, _ptr(arr, C.c_int32), len(arr), rows,
            _ptr(out, C.c_int32) if rows > 0 else None, None,
        )))
        return [int(x) for x in out[:rows].tolist()]

    def _raw_rollback(self, n_drop: int):
        if n_drop > 0:
            self._check(int(self.lib.wbn_rollback(self._session(), n_drop)))

    def _prepare_prompt(self, prompt: List[int], reuse_cache: bool) -> Tuple[int, List[int]]:
        """Return (reused_count, suffix_to_decode) using safe exact-prefix reuse for hybrid GDN state."""
        if (
            reuse_cache
            and self._cached is not None
            and 0 < len(self._cached) < len(prompt)
            and prompt[:len(self._cached)] == self._cached
            and self.n_past == len(self._cached)
        ):
            reused = len(self._cached)
            return reused, prompt[reused:]
        self._check(int(self.lib.wbn_reset(self._session())))
        self._cached = []
        return 0, prompt

    def generate_stream(
        self,
        tokens: Sequence[int],
        max_new_tokens: int,
        *,
        n_draft: Optional[int] = None,
        eos_ids: Iterable[int] = (),
        copy_spans: bool = True,
        reuse_cache: bool = True,
        cancel=None,
        stats: Optional[Dict[str, float]] = None,
    ) -> Iterator[int]:
        """Yield greedy generated token IDs with exact speculative verification & rollback."""
        prompt = _token_ids(tokens)
        if not prompt:
            raise ValueError("prompt tokens must be non-empty")
        budget = _integer(max_new_tokens, "max_new_tokens", 1, self.n_ctx)
        if n_draft is None:
            n_draft = DEFAULT_CPU_N_DRAFT if (self.cpu_layers == N_LAYERS and self.device_name == "cpu") else DEFAULT_N_DRAFT
        n_draft = _integer(n_draft, "n_draft", 0, MAX_DRAFT)
        if len(prompt) >= self.n_ctx:
            raise ValueError(f"prompt length {len(prompt)} leaves no room in context window {self.n_ctx}")
        budget = min(budget, self.n_ctx - len(prompt))
        eos_set = frozenset(_token_id(e) for e in eos_ids)

        if self._suspended:
            raise RuntimeError("another generate_stream is already active on this session")

        t_start = time.monotonic()
        reused, suffix = self._prepare_prompt(prompt, reuse_cache)
        self._cached = None
        self._touched = False
        self._suspended = True

        committed: List[int] = list(prompt)
        drafted_total = 0
        accepted_total = 0
        steps = 0
        emitted = 0
        t_prefill_done = t_start

        try:
            pred = self._raw_decode(suffix, rows=1)
            t_prefill_done = time.monotonic()
            next_tok = pred[0]
            history: List[int] = list(prompt)
            spans = _CopySpans(history) if copy_spans else None

            while emitted < budget:
                if cancel is not None and cancel.is_set():
                    break
                emitted += 1
                history.append(next_tok)
                yield next_tok
                if next_tok in eos_set or emitted >= budget:
                    break
                if cancel is not None and cancel.is_set():
                    break

                # Determine how many draft tokens we can safely verify in one PTQ1_0 tile.
                rem_budget = budget - emitted
                rem_ctx = self.n_ctx - len(committed) - 1
                k_cap = min(n_draft, max(0, rem_budget - 1), rem_ctx, max(0, self.max_rollback - 1))

                drafts: List[int] = []
                if k_cap > 0:
                    if spans is not None:
                        drafts = spans.propose(k_cap)
                    if not drafts and self.has_mtp:
                        drafts = self.draft_mtp(next_tok, k_cap)

                verify_batch = [next_tok] + drafts
                preds = self._raw_decode(verify_batch, rows=len(verify_batch))
                steps += 1

                # Lossless greedy verification against target predictions.
                accepted = 0
                while accepted < len(drafts) and preds[accepted] == drafts[accepted]:
                    accepted += 1

                n_reject = len(drafts) - accepted
                if n_reject > 0:
                    self._raw_rollback(n_reject)

                if drafts:
                    drafted_total += len(drafts)
                    accepted_total += accepted
                    self.lib.wbn_note_speculative(self.handle, len(drafts), accepted)

                # Committed positions now include `next_tok` + `drafts[:accepted]`.
                committed.append(next_tok)
                committed.extend(drafts[:accepted])

                # Emit all accepted draft tokens (respecting EOG and cancel).
                stopped_early = False
                for i in range(accepted):
                    if cancel is not None and cancel.is_set():
                        stopped_early = True
                        break
                    tok_i = drafts[i]
                    emitted += 1
                    history.append(tok_i)
                    yield tok_i
                    if tok_i in eos_set or emitted >= budget:
                        stopped_early = True
                        break
                if stopped_early:
                    break

                next_tok = preds[accepted]
        finally:
            self._suspended = False
            if not self._touched and not self.needs_reopen and self.handle:
                if int(self.lib.wbn_n_past(self.handle)) == len(committed):
                    self._cached = committed
            if stats is not None:
                t_end = time.monotonic()
                prefill_s = max(0.0, t_prefill_done - t_start)
                decode_s = max(0.0, t_end - t_prefill_done)
                stats.update({
                    "reused": reused,
                    "prefill_s": prefill_s,
                    "decode_s": decode_s,
                    "steps": steps,
                    "emitted": emitted,
                    "drafted": drafted_total,
                    "accepted": accepted_total,
                    "acceptance": (accepted_total / drafted_total) if drafted_total else 0.0,
                    "decode_tok_s": ((emitted - 1) / decode_s) if (emitted > 1 and decode_s > 0) else 0.0,
                })

    def generate(
        self,
        tokens: Sequence[int],
        max_new_tokens: int,
        *,
        n_draft: Optional[int] = None,
        eos_ids: Iterable[int] = (),
        copy_spans: bool = True,
        reuse_cache: bool = True,
        cancel=None,
    ) -> Tuple[List[int], Dict[str, float]]:
        """Greedy generation returning `(token_ids, stats_dict)`."""
        st: Dict[str, float] = {}
        out = list(self.generate_stream(
            tokens,
            max_new_tokens,
            n_draft=n_draft,
            eos_ids=eos_ids,
            copy_spans=copy_spans,
            reuse_cache=reuse_cache,
            cancel=cancel,
            stats=st,
        ))
        return out, st

    def close(self):
        if getattr(self, "handle", None):
            self.lib.wbn_close(self.handle)
            self.handle = None
            self._cached = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        self.close()
