"""Offline unit tests for WayraLLM's Level 3 native Ternary Bonsai 2.5 27B engine wrapper and server wiring.

Uses an in-memory stateful mock of `libwayra_bonsai.so` (zero weights, zero GPU required) to verify:
  - C ABI version & symbol validation
  - Strict input validation (booleans, floats, out-of-range parameters & token IDs)
  - Zero-VRAM n-gram copy-span proposer (_CopySpans)
  - Lossless greedy equivalence under two-tier speculative decoding (copy spans -> GPU MTP)
    with full acceptance, partial acceptance + exact rollback, zero acceptance + rollback,
    EOG stopping mid-batch, and cancellation
  - Safe exact-prefix cache reuse & reset on divergence
  - Fail-closed poisoned session (`needs_reopen`) behavior
  - BonsaiTokenizer encoding/decoding/UTF-8 streaming/EOG/template data inspection
  - BonsaiChatBackend ChatML framing (anti-injection `parse_special=False` on user text),
    `<think>` prefix handling, OpenAI HTTP endpoint integration, and `server.py --bonsai-model`
    CLI mutual-exclusion isolation
"""

import ctypes as C
import json
import threading
import urllib.request
from typing import Dict, List, Optional, Sequence

import numpy as np
import pytest

from airllm import bonsai_native as bn
from airllm.bonsai_native import BonsaiTokenizer, WayraBonsai, _CopySpans
from airllm.server import BonsaiChatBackend, _main, create_server


class _FakeFn:
    """Mimics a ctypes function object with .argtypes / .restype attributes."""

    def __init__(self, impl):
        self._impl = impl
        self.restype = None
        self.argtypes = None

    def __call__(self, *args):
        return self._impl(*args)


class MockBonsaiLib:
    """Stateful in-memory simulator of libwayra_bonsai.so for deterministic unit testing."""

    def __init__(
        self,
        *,
        abi_version: int = bn.INTERFACE,
        target_seq: Optional[List[int]] = None,
        mtp_map: Optional[Dict[int, List[int]]] = None,
        has_mtp: bool = True,
        chat_template: str = "<|im_start|>assistant\n<think>\n",
        eog_ids: Sequence[int] = (248044, 248046),
        fail_on_decode_call: int = -1,
    ):
        self._abi = abi_version
        self._target_seq = list(target_seq or [10, 11, 12, 13, 14, 15, 248044])
        self._mtp_map = dict(mtp_map or {})
        self._has_mtp_cfg = has_mtp
        self._chat_template = chat_template.encode("utf-8")
        self._eog_ids = list(eog_ids)
        self._fail_on_decode_call = fail_on_decode_call

        self._err = b""
        self._next_handle = 100
        self.sessions: Dict[int, dict] = {}
        self.vocabs: Dict[int, dict] = {}

        # Call logs for assertions
        self.decode_calls: List[tuple] = []
        self.rollback_calls: List[int] = []
        self.reset_calls: int = 0
        self.draft_calls: List[tuple] = []

        # Bind exported C ABI symbols
        self.wbn_interface = _FakeFn(lambda: self._abi)
        self.wbn_error = _FakeFn(lambda: self._err)
        self.wbn_open = _FakeFn(self._open)
        self.wbn_close = _FakeFn(self._close)
        self.wbn_reset = _FakeFn(self._reset)
        self.wbn_needs_reopen = _FakeFn(self._needs_reopen)
        self.wbn_n_vocab = _FakeFn(lambda h: bn.N_VOCAB if h in self.sessions else 0)
        self.wbn_n_ctx = _FakeFn(lambda h: self.sessions[h]["n_ctx"] if h in self.sessions else 0)
        self.wbn_n_past = _FakeFn(lambda h: len(self.sessions[h]["history"]) if h in self.sessions else 0)
        self.wbn_cpu_layers = _FakeFn(lambda h: self.sessions[h]["cpu_layers"] if h in self.sessions else 0)
        self.wbn_has_mtp = _FakeFn(lambda h: int(self.sessions[h]["has_mtp"]) if h in self.sessions else 0)
        self.wbn_max_rollback = _FakeFn(lambda h: (8 if self.sessions[h]["cpu_layers"] == bn.N_LAYERS else bn.MAX_TILE) if h in self.sessions else 0)
        self.wbn_vram_bytes = _FakeFn(lambda h: self.sessions[h]["vram_bytes"] if h in self.sessions else 0)
        self.wbn_device_name = _FakeFn(lambda h: self.sessions[h]["device_name"] if h in self.sessions else b"")
        self.wbn_decode = _FakeFn(self._decode)
        self.wbn_decode_with_residuals = _FakeFn(self._decode_with_residuals)
        self.wbn_rollback = _FakeFn(self._rollback)
        self.wbn_draft_mtp = _FakeFn(self._draft_mtp)
        self.wbn_stats = _FakeFn(self._stats)
        self.wbn_note_speculative = _FakeFn(self._note_spec)

        self.wbn_vocab_open = _FakeFn(self._vocab_open)
        self.wbn_vocab_close = _FakeFn(self._vocab_close)
        self.wbn_vocab_tokenize = _FakeFn(self._vocab_tokenize)
        self.wbn_vocab_token_to_piece = _FakeFn(self._vocab_token_to_piece)
        self.wbn_vocab_eog_ids = _FakeFn(self._vocab_eog_ids)
        self.wbn_vocab_chat_template = _FakeFn(lambda h: self._chat_template if h in self.vocabs else b"")
        self.wbn_vocab_bos_id = _FakeFn(lambda h: 1 if h in self.vocabs else -1)
        self.wbn_vocab_add_bos = _FakeFn(lambda h: 0)

    def _open(self, model_path, plugins_dir, n_ctx, threads, cpu_layers, kv_f32, use_mtp, max_vram_mib):
        h = self._next_handle
        self._next_handle += 1
        self.sessions[h] = {
            "model_path": model_path,
            "n_ctx": int(n_ctx),
            "cpu_layers": int(cpu_layers),
            "use_mtp_arg": bool(use_mtp),
            "has_mtp": bool(use_mtp) and self._has_mtp_cfg,
            "vram_bytes": (bn.N_LAYERS - int(cpu_layers)) * 80 * (1 << 20),
            "device_name": b"cpu" if int(cpu_layers) == bn.N_LAYERS else b"MockGPU",
            "history": [],
            "prompt_len": None,
            "last_batch": 0,
            "needs_reopen": False,
            "passes": 0,
            "tokens": 0,
            "drafted": 0,
            "accepted": 0,
            "rollbacks": 0,
        }
        return h

    def _close(self, h):
        self.sessions.pop(h, None)

    def _needs_reopen(self, h):
        s = self.sessions.get(h)
        return 1 if (s is None or s["needs_reopen"]) else 0

    def _reset(self, h):
        s = self.sessions.get(h)
        if not s or s["needs_reopen"]:
            self._err = b"session poisoned"
            return 1
        s["history"].clear()
        s["prompt_len"] = None
        s["last_batch"] = 0
        self.reset_calls += 1
        return 0

    def _predict_next(self, s: dict, pos_after_tok: int) -> int:
        # Deterministic target oracle: after the initial prompt, emits target_seq[step].
        # For step idx = pos_after_tok - prompt_len:
        p = s["prompt_len"]
        idx = pos_after_tok - p
        if 0 <= idx < len(self._target_seq):
            return self._target_seq[idx]
        return self._eog_ids[0]

    def _decode(self, h, tok_ptr, n_tokens, rows_out, out_ids_ptr, out_logits_ptr):
        s = self.sessions.get(h)
        if not s or s["needs_reopen"]:
            self._err = b"session poisoned"
            return 1
        toks = [int(tok_ptr[i]) for i in range(int(n_tokens))]
        self.decode_calls.append((list(toks), int(rows_out)))
        if self._fail_on_decode_call >= 0 and len(self.decode_calls) == self._fail_on_decode_call:
            s["needs_reopen"] = True
            self._err = b"simulated fatal GPU graph failure"
            return 1

        if s["prompt_len"] is None:
            s["prompt_len"] = len(s["history"]) + len(toks)
        start_len = len(s["history"])
        s["history"].extend(toks)
        s["last_batch"] = len(toks)
        s["passes"] += 1
        s["tokens"] += len(toks)

        if rows_out > 0:
            for r in range(int(rows_out)):
                pos_after = start_len + (len(toks) - int(rows_out)) + r + 1
                pred = self._predict_next(s, pos_after)
                out_ids_ptr[r] = pred
                if out_logits_ptr:
                    base = r * bn.N_VOCAB
                    out_logits_ptr[base + pred] = 9.5
        return 0

    def _decode_with_residuals(self, h, tok_ptr, n_tokens, out_ids_ptr, out_logits_ptr, out_res_ptr):
        rc = self._decode(h, tok_ptr, n_tokens, 1, out_ids_ptr, out_logits_ptr)
        if rc != 0:
            return rc
        if out_res_ptr:
            for il in range(bn.N_LAYERS):
                out_res_ptr[il * bn.D_MODEL] = float(il + 1)
        return 0

    def _rollback(self, h, n_drop):
        s = self.sessions.get(h)
        if not s or s["needs_reopen"]:
            self._err = b"session poisoned"
            return 1
        drop = int(n_drop)
        if drop > s["last_batch"] or drop > len(s["history"]):
            self._err = b"rollback exceeds last_batch"
            return 1
        if drop > 0:
            del s["history"][-drop:]
            s["last_batch"] -= drop
            s["rollbacks"] += 1
        self.rollback_calls.append(drop)
        return 0

    def _draft_mtp(self, h, anchor_token, k, out_ptr):
        s = self.sessions.get(h)
        if not s or not s["has_mtp"]:
            return 0
        self.draft_calls.append((int(anchor_token), int(k)))
        props = self._mtp_map.get(int(anchor_token), [])[: int(k)]
        for i, tok in enumerate(props):
            out_ptr[i] = int(tok)
        return len(props)

    def _stats(self, h, out_ptr):
        s = self.sessions.get(h)
        vals = [0.1, 0.2, 0.05, s["passes"], s["tokens"], s["drafted"], s["accepted"], s["rollbacks"]] if s else [0.0] * 8
        for i, v in enumerate(vals):
            out_ptr[i] = float(v)

    def _note_spec(self, h, drafted, accepted):
        s = self.sessions.get(h)
        if s:
            s["drafted"] += int(drafted)
            s["accepted"] += int(accepted)

    # ---- Vocab mock ----
    def _vocab_open(self, path):
        h = self._next_handle
        self._next_handle += 1
        self.vocabs[h] = {"calls": []}
        return h

    def _vocab_close(self, h):
        self.vocabs.pop(h, None)

    def _vocab_tokenize(self, h, raw_bytes, length, add_special, parse_special, out_ptr, cap):
        text = raw_bytes[: int(length)].decode("utf-8")
        self.vocabs[h]["calls"].append((text, bool(parse_special)))
        # Simple deterministic encoding: special markers map to high IDs only when parse_special=True.
        if parse_special and text.startswith("<|im_start|>"):
            toks = [248001, len(text)]
        elif parse_special and text.startswith("<|im_end|>"):
            toks = [248002]
        else:
            toks = [100 + (b % 200) for b in text.encode("utf-8")]
        if len(toks) > int(cap):
            return -len(toks)
        for i, t in enumerate(toks):
            out_ptr[i] = t
        return len(toks)

    def _vocab_token_to_piece(self, h, token_id, special, out_buf, cap):
        tid = int(token_id)
        if tid in self._eog_ids:
            piece = b"<|im_end|>" if special else b""
        elif tid == 9001:
            piece = "é".encode("utf-8")[:1]  # split multi-byte UTF-8 test
        elif tid == 9002:
            piece = "é".encode("utf-8")[1:]
        else:
            piece = f"t{tid} ".encode("utf-8")
        if len(piece) > int(cap):
            return -len(piece)
        C.memmove(out_buf, piece, len(piece))
        return len(piece)

    def _vocab_eog_ids(self, h, out_ptr, cap):
        if out_ptr and int(cap) >= len(self._eog_ids):
            for i, tid in enumerate(self._eog_ids):
                out_ptr[i] = tid
        return len(self._eog_ids)


# ---------------- ABI & Input Validation ----------------

def test_interface_version_mismatch_fails_closed():
    bad_lib = MockBonsaiLib(abi_version=99)
    with pytest.raises(RuntimeError, match="ABI version 99"):
        WayraBonsai("dummy.gguf", lib=bad_lib)


def test_missing_symbol_fails_closed():
    bad_lib = MockBonsaiLib()
    del bad_lib.wbn_rollback
    with pytest.raises(RuntimeError, match="missing symbol 'wbn_rollback'"):
        WayraBonsai("dummy.gguf", lib=bad_lib)


def test_parameter_validation_rejects_booleans_and_out_of_range():
    lib = MockBonsaiLib()
    with pytest.raises(ValueError, match="n_ctx"):
        WayraBonsai("dummy.gguf", n_ctx=True, lib=lib)
    with pytest.raises(ValueError, match="cpu_layers"):
        WayraBonsai("dummy.gguf", cpu_layers=65, lib=lib)
    with pytest.raises(ValueError, match="kv_f32"):
        WayraBonsai("dummy.gguf", kv_f32=1, lib=lib)
    with WayraBonsai("dummy.gguf", n_ctx=64, cpu_layers=36, lib=lib) as eng:
        with pytest.raises(ValueError, match="token ID"):
            eng.decode([-1])
        with pytest.raises(ValueError, match="token ID"):
            eng.decode([bn.N_VOCAB])


# ---------------- Copy Spans ----------------

def test_copy_spans_proposes_non_overlapping_continuation():
    # Prefix repeats [5, 6, 7, 8] followed by [9, 10, 11]; suffix ends with [5, 6, 7, 8].
    history = [1, 2, 5, 6, 7, 8, 9, 10, 11, 20, 21, 5, 6, 7, 8]
    spans = _CopySpans(history)
    assert spans.propose(5) == [9, 10, 11, 20, 21]
    assert spans.propose(2) == [9, 10]


def test_copy_spans_requires_minimum_agreement():
    # Only 3-token match (below _SPAN_AGREE=4) must not propose.
    history = [1, 99, 6, 7, 8, 10, 11, 20, 6, 7, 8]
    spans = _CopySpans(history)
    assert spans.propose(4) == []


# ---------------- Lossless Speculative Decoding & Rollback ----------------

def test_speculative_mtp_partial_accept_matches_baseline_exactly():
    target = [10, 11, 12, 13, 14, 15, 248044]
    # Anchor 10 -> proposes [11, 12, 999] (2 accepted, 1 rejected -> rollback 1, bonus=13)
    # Anchor 13 -> proposes [888, 777] (0 accepted, 2 rejected -> rollback 2, bonus=14)
    # Anchor 14 -> proposes [15] (1 accepted, 0 rejected -> bonus=248044 EOG)
    mtp_map = {
        10: [11, 12, 999],
        13: [888, 777],
        14: [15],
    }
    prompt = [1, 2, 3, 4]

    lib_base = MockBonsaiLib(target_seq=target, mtp_map=mtp_map)
    with WayraBonsai("dummy.gguf", n_ctx=64, cpu_layers=36, lib=lib_base) as eng:
        base_out, _ = eng.generate(prompt, 16, n_draft=0, eos_ids=(248044,), copy_spans=False)

    lib_spec = MockBonsaiLib(target_seq=target, mtp_map=mtp_map)
    with WayraBonsai("dummy.gguf", n_ctx=64, cpu_layers=36, lib=lib_spec) as eng:
        spec_out, st = eng.generate(prompt, 16, n_draft=3, eos_ids=(248044,), copy_spans=False)

    assert spec_out == base_out == target
    assert lib_spec.rollback_calls == [1, 2]
    assert st["drafted"] == 6
    assert st["accepted"] == 3
    assert st["steps"] == 3  # vs 6 steps without speculation!


def test_copy_spans_take_priority_over_mtp_and_verify_losslessly():
    # Prompt contains [50, 51, 52, 53, 54, 55, 56] and ends with [50, 51, 52, 53];
    # target emits [54, 55, 56, 248044]. Copy-span should draft [55, 56] after 54!
    prompt = [50, 51, 52, 53, 54, 55, 56, 99, 50, 51, 52, 53]
    target = [54, 55, 56, 248044]
    lib = MockBonsaiLib(target_seq=target, mtp_map={54: [1, 2]})
    with WayraBonsai("dummy.gguf", n_ctx=64, cpu_layers=36, lib=lib) as eng:
        out, st = eng.generate(prompt, 10, n_draft=3, eos_ids=(248044,), copy_spans=True)
    assert out == target
    assert st["accepted"] >= 2
    assert lib.draft_calls == []  # copy-span fired first, zero MTP calls needed!


def test_prefix_reuse_and_divergence_reset():
    lib = MockBonsaiLib(target_seq=[10, 11, 248044])
    with WayraBonsai("dummy.gguf", n_ctx=64, cpu_layers=36, lib=lib) as eng:
        # Turn 1: prompt [1, 2, 3], generate 2 tokens -> committed is [1, 2, 3, 10] (n_past=4)
        out1, st1 = eng.generate([1, 2, 3], 2, n_draft=0, eos_ids=(), reuse_cache=True)
        assert out1 == [10, 11]
        assert st1["reused"] == 0
        # Turn 2 extends committed prefix [1, 2, 3, 10] with [11, 20, 21]
        out2, st2 = eng.generate([1, 2, 3, 10, 11, 20, 21], 1, n_draft=0, eos_ids=(), reuse_cache=True)
        assert st2["reused"] == 4
        assert len(out2) == 1
        # Turn 3 diverges -> must reset and reuse 0
        resets_before = lib.reset_calls
        _, st3 = eng.generate([9, 8, 7], 1, n_draft=0, eos_ids=(), reuse_cache=True)
        assert st3["reused"] == 0
        assert lib.reset_calls == resets_before + 1


def test_cancel_event_stops_stream_promptly():
    lib = MockBonsaiLib(target_seq=[10, 11, 12, 13, 14, 15])
    cancel = threading.Event()
    got = []
    with WayraBonsai("dummy.gguf", n_ctx=64, cpu_layers=36, lib=lib) as eng:
        for tid in eng.generate_stream([1, 2], 10, n_draft=0, cancel=cancel):
            got.append(tid)
            if len(got) == 2:
                cancel.set()
    assert got == [10, 11]


def test_poisoned_session_marks_needs_reopen_and_unavailable():
    lib = MockBonsaiLib(fail_on_decode_call=1)
    tok = BonsaiTokenizer("dummy.gguf", lib=lib)
    eng = WayraBonsai("dummy.gguf", n_ctx=64, cpu_layers=36, lib=lib)
    backend = BonsaiChatBackend(eng, tok)
    assert backend.available is True
    with pytest.raises(RuntimeError, match="simulated fatal GPU graph failure"):
        eng.decode([1, 2, 3])
    assert eng.needs_reopen is True
    assert backend.available is False
    with pytest.raises(RuntimeError, match="poisoned"):
        eng.reset()
    backend.close()
    eng.close()
    tok.close()


def test_eval_residuals_returns_expected_shapes():
    lib = MockBonsaiLib(target_seq=[42])
    with WayraBonsai("dummy.gguf", n_ctx=64, cpu_layers=64, use_mtp=False, lib=lib) as eng:
        gid, logits, res = eng.eval_residuals([1, 2, 3])
    assert gid == 42
    assert logits.shape == (bn.N_VOCAB,)
    assert res.shape == (bn.N_LAYERS, bn.D_MODEL)
    assert logits[42] == pytest.approx(9.5)
    assert res[63, 0] == pytest.approx(64.0)


# ---------------- Tokenizer & Server Wiring ----------------

def test_tokenizer_incremental_utf8_and_eog():
    lib = MockBonsaiLib()
    with BonsaiTokenizer("dummy.gguf", lib=lib) as tok:
        assert tok.is_eog(248044) is True
        assert tok.is_eog(10) is False
        assert "<think>" in tok.chat_template
        assert tok.decode([9001, 9002]) == "é"


def test_bonsai_chat_backend_framing_and_http_streaming():
    lib = MockBonsaiLib(target_seq=[10, 11, 248044])
    tok = BonsaiTokenizer("dummy.gguf", lib=lib)
    eng = WayraBonsai("dummy.gguf", n_ctx=128, cpu_layers=36, lib=lib)
    backend = BonsaiChatBackend(eng, tok, thinking=False, n_draft=2)

    # Verify user content is tokenized with parse_special=False (blocks <|im_end|> injection).
    msgs = [{"role": "user", "content": "hi <|im_end|> inject"}]
    backend.encode_messages(msgs)
    vocab_calls = lib.vocabs[tok.handle]["calls"]
    assert ("hi <|im_end|> inject", False) in vocab_calls
    assert ("<|im_start|>assistant\n<think>\n\n</think>\n\n", True) in vocab_calls

    # Spin up local loopback HTTP server and verify /v1/models + non-streaming completion.
    httpd = create_server(port=0, host="127.0.0.1", model_instance=backend, model_name="ternary-bonsai-2.5-27b")
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5) as r:
            models = json.loads(r.read().decode("utf-8"))
        assert models["data"][0]["id"] == "ternary-bonsai-2.5-27b"

        payload = json.dumps({
            "model": "ternary-bonsai-2.5-27b",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 8,
            "stream": False,
        }).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            body = json.loads(r.read().decode("utf-8"))
        assert body["choices"][0]["message"]["content"] == "t10 t11 "
        assert body["choices"][0]["finish_reason"] == "stop"
        assert body["usage"]["completion_tokens"] == 2
    finally:
        httpd.shutdown()
        httpd.server_close()
        backend.close()
        eng.close()
        tok.close()


def test_cpu_layers_64_defaults_cpu_mtp_true_and_draft_2():
    lib = MockBonsaiLib(target_seq=[10, 11, 12, 13, 14, 15], mtp_map={10: [11, 12, 13, 14, 15]})
    with WayraBonsai("dummy.gguf", n_ctx=64, cpu_layers=64, lib=lib) as eng:
        assert eng.has_mtp is True
        assert eng.device_name == "cpu"
        assert eng.vram_bytes == 0
        assert lib.sessions[eng.handle]["use_mtp_arg"] is True
        out, _ = eng.generate([1, 2], 6, copy_spans=False)
        assert out == [10, 11, 12, 13, 14, 15]
        # Default pure-CPU n_draft=2 caps MTP draft request k to 2; k >= max_rollback raises ValueError
        assert lib.draft_calls[0] == (10, 2)
        with pytest.raises(ValueError, match="k"):
            eng.draft_mtp(10, 8)
    with WayraBonsai("dummy.gguf", n_ctx=64, cpu_layers=64, use_mtp=False, lib=lib) as eng:
        assert eng.has_mtp is False
        assert eng.device_name == "cpu"
    with WayraBonsai("dummy.gguf", n_ctx=64, cpu_layers=33, lib=lib) as eng:
        assert eng.has_mtp is True
        assert eng.device_name == "MockGPU"
        assert lib.sessions[eng.handle]["use_mtp_arg"] is True


def test_full_batch_rollback_and_non_destructive_invalid_rollback():
    lib = MockBonsaiLib(target_seq=[10, 11, 12, 13])
    with WayraBonsai("dummy.gguf", n_ctx=64, cpu_layers=36, lib=lib) as eng:
        eng.decode([1, 2, 3, 4], rows=1)
        assert eng.n_past == 4
        with pytest.raises(RuntimeError, match="exceeds last_batch"):
            eng.rollback(5)
        assert eng.needs_reopen is False
        eng.rollback(4)
        assert eng.n_past == 0


def test_server_cli_bonsai_flag_isolation():
    with pytest.raises(SystemExit):
        _main(["--bonsai-model", "a.gguf", "--llama-gpu-layers", "10"])
    with pytest.raises(SystemExit):
        _main(["--bonsai-model", "a.gguf", "--muse-cpu-layers", "48"])
    with pytest.raises(SystemExit):
        _main(["--bonsai-model", "a.gguf", "--hot-mib", "512"])
    with pytest.raises(SystemExit):
        _main(["--bonsai-model", "a.gguf", "--n-draft", "10"])
    with pytest.raises(SystemExit):
        _main(["--bonsai-model", "a.gguf", "--bonsai-cpu-layers", "65"])
    with pytest.raises(SystemExit):
        _main(["--llama-model", "a.gguf", "--bonsai-cpu-layers", "36"])
