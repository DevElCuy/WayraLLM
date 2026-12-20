"""Native Qwen4 engine. The GPU tests need the real checkpoint and are opt-in: WAYRA_QWEN4_GPU=1."""
import json
import os
from pathlib import Path
import threading
import urllib.request

import numpy as np
import pytest

from airllm import qwen4_native as q
from airllm.server import Qwen4ChatBackend, create_server

TRUNK = Path("/sandbox/models/qwen4/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf")
PROMPT = [248045, 846, 198, 7734, 264, 12654, 709, 421, 78161, 1330, 10300, 11140, 13, 248046, 198, 248045, 74455, 198]

needs_lib = pytest.mark.skipif(not q._LIB.exists(), reason="native library not built")
needs_vocab = pytest.mark.skipif(not q._LIB.exists() or not TRUNK.exists(), reason="GGUF checkpoint not present")
needs_gpu = pytest.mark.skipif(os.environ.get("WAYRA_QWEN4_GPU") != "1" or not TRUNK.exists(), reason="opt-in GPU test")


@needs_lib
def test_missing_model_is_reported():
    with pytest.raises(RuntimeError, match="cannot read"):
        q.WayraQwen4("/nonexistent/x.gguf", "/nonexistent/y.gguf")


@needs_lib
def test_context_limit_is_enforced():
    with pytest.raises(RuntimeError, match="2048"):
        q.WayraQwen4("/nonexistent/x.gguf", "/nonexistent/y.gguf", n_ctx=4096)


@needs_lib
def test_hot_bank_arguments():
    with pytest.raises(ValueError, match="needs hot_counts"):
        q.WayraQwen4("x", "y", hot_mib=100)
    with pytest.raises(ValueError, match="shape"):
        q.WayraQwen4("x", "y", hot_mib=100, hot_counts=np.zeros((3, 3)))
    with pytest.raises(ValueError, match="hot adaptation"):
        q.WayraQwen4("x", "y", hot_mib=100, hot_adapt_interval=-1)
    # Cold-start hot_mib without hot_counts is accepted when hot_adapt_interval > 0 (fails at missing file, not ValueError)
    with pytest.raises(RuntimeError, match="cannot read"):
        q.WayraQwen4("/nonexistent/x.gguf", "/nonexistent/y.gguf", hot_mib=100, hot_adapt_interval=32)


@needs_vocab
def test_qwen4_tokenizer_matches_prompt_and_eog():
    with q.Qwen4Tokenizer(TRUNK) as tok:
        assert 248046 in tok.eog_ids  # <|im_end|>
        assert 248044 in tok.eog_ids  # <|endoftext|>
        chatml = "<|im_start|>user\nWrite a Python function that merges two sorted lists.<|im_end|>\n<|im_start|>assistant\n"
        assert tok.encode(chatml) == PROMPT
        # Multi-byte UTF-8 roundtrip through incremental piece decoder
        sample = "Hello 🚀 café — Qwen4!"
        s_ids = tok.encode(sample, parse_special=False)
        assert tok.decode(s_ids) == sample


@pytest.fixture(scope="module")
def model():
    with q.WayraQwen4(TRUNK, n_ctx=256) as m:
        yield m


@needs_lib
@needs_gpu
def test_generation_is_repeatable_and_counts_are_consistent(model):
    a, s = model.generate(PROMPT, 24, n_draft=1)
    b, _ = model.generate(PROMPT, 24, n_draft=1)
    assert a == b and len(a) == 24
    assert 0 <= s["accepted"] <= s["drafted"] == s["steps"]


@needs_lib
@needs_gpu
def test_generate_stream_matches_generate_and_supports_early_stop(model):
    expected, _ = model.generate(PROMPT, 16, n_draft=1)
    st = {}
    streamed = list(model.generate_stream(PROMPT, 16, n_draft=1, stats=st))
    assert streamed == expected
    assert st["steps"] >= 1

    # Early consumer break cleanly aborts the C++ generation loop
    partial = []
    for tok_id in model.generate_stream(PROMPT, 32, n_draft=1):
        partial.append(tok_id)
        if len(partial) == 5:
            break
    assert partial == expected[:5]


@needs_lib
@needs_gpu
def test_qwen4_openai_server_live_gpu(model):
    with q.Qwen4Tokenizer(TRUNK) as tok:
        backend = Qwen4ChatBackend(model, tok, n_draft=1)
        httpd = create_server(host="127.0.0.1", port=0, model_instance=backend, model_name="qwen4-35b-a3b")
        port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        try:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps({
                    "model": "qwen4-35b-a3b",
                    "messages": [{"role": "user", "content": "Write a Python function that merges two sorted lists."}],
                    "max_tokens": 16,
                    "stream": True,
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                assert resp.status == 200
                raw = resp.read().decode("utf-8")
            lines = [ln[6:] for ln in raw.splitlines() if ln.startswith("data: ")]
            assert lines[-1] == "[DONE]"
            chunks = [json.loads(x) for x in lines[:-1]]
            text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
            expected_ids, _ = model.generate(PROMPT, 16, n_draft=1, eos_ids=tok.eog_ids)
            eog_set = set(tok.eog_ids)
            trimmed = []
            for tid in expected_ids:
                if tid in eog_set:
                    break
                trimmed.append(tid)
            assert text == tok.decode(trimmed, special=True)
        finally:
            httpd.shutdown()
            httpd.server_close()


@needs_lib
@needs_gpu
def test_eos_stops_generation(model):
    a, _ = model.generate(PROMPT, 16, n_draft=0)
    out, _ = model.generate(PROMPT, 16, n_draft=0, eos_ids=[a[5]])
    assert out == a[:a.index(a[5]) + 1]


@needs_lib
@needs_gpu
def test_rollback_restores_state(model):
    model.reset(); model.decode(PROMPT)
    _, clean = model.decode([760, 1156, 6587], 3, logits=True)
    model.reset(); model.decode(PROMPT)
    model.decode([760, 5, 9]); model.rollback(2)
    _, again = model.decode([1156, 6587], 2, logits=True)
    err = np.linalg.norm(again - clean[1:], axis=1) / np.linalg.norm(clean[1:], axis=1)
    assert err.max() < 0.3        # batch-size numerics only; a wrong snapshot gives unrelated logits
    with pytest.raises(RuntimeError, match="rollback"):
        model.rollback(3)


@needs_lib
@needs_gpu
def test_dynamic_hot_bank_adapts_without_offline_counts():
    with q.WayraQwen4(TRUNK, n_ctx=256, hot_mib=400, hot_adapt_interval=4, hot_adapt_max_swaps=16) as m:
        out, st = m.generate(PROMPT, 24, n_draft=1)
        assert len(out) == 24
        assert st["hot_experts"] > 0
        assert st["hot_swaps"] >= 1
        assert st["hot_calls"] > 0


@needs_lib
@needs_gpu
def test_context_overflow_is_rejected(model):
    with pytest.raises(RuntimeError, match="context"):
        model.generate(PROMPT, 250)
