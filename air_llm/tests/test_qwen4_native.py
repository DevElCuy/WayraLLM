"""Native Qwen4 engine. The GPU tests need the real checkpoint and are opt-in: WAYRA_QWEN4_GPU=1."""
import os
from pathlib import Path

import numpy as np
import pytest

from airllm import qwen4_native as q

TRUNK = Path("/sandbox/models/qwen4/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf")
PROMPT = [248045, 846, 198, 7734, 264, 12654, 709, 421, 78161, 1330, 10300, 11140, 13, 248046, 198, 248045, 74455, 198]

needs_lib = pytest.mark.skipif(not q._LIB.exists(), reason="native library not built")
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
def test_context_overflow_is_rejected(model):
    with pytest.raises(RuntimeError, match="context"):
        model.generate(PROMPT, 250)
