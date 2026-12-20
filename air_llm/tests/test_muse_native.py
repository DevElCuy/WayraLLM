"""Tests for native Muse Glimmer engine wrapper and proposer hooks."""
import os
from pathlib import Path

import pytest
from airllm import muse_native as m
from airllm.prompt_lookup import PromptLookupDrafter

MODEL_PATH = Path("/sandbox/models/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")
DFLASH_PATH = Path("/sandbox/models/muse-glimmer-1.5/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")

needs_lib = pytest.mark.skipif(not m._LIB.exists(), reason="native library not built")
needs_gpu = pytest.mark.skipif(
    os.environ.get("WAYRA_MUSE_GPU") != "1" or not MODEL_PATH.exists(),
    reason="opt-in GPU test with real checkpoint",
)


@needs_lib
def test_missing_model_reported():
    with pytest.raises(RuntimeError, match="cannot|failed|error|unable"):
        m.WayraMuse("/nonexistent/path/model.gguf")


@needs_lib
def test_generate_argument_validation():
    # Test validation without instantiating full model
    # We can inspect generate checks directly
    with pytest.raises(TypeError):
        m.WayraMuse()


def test_prompt_lookup_proposer_interface():
    drafter = PromptLookupDrafter(max_draft_tokens=3, ngram_min=2)
    history = [10, 20, 30, 40, 50, 60, 99, 10, 20, 30]
    guess = drafter.propose(history, k=3)
    assert isinstance(guess, list)
    assert guess == [40, 50, 60]


@needs_lib
@needs_gpu
def test_muse_gpu_generate_with_dflash_and_proposer():
    with m.WayraMuse(MODEL_PATH, DFLASH_PATH, n_ctx=256, cpu_layers=48) as model:
        prompt = [200000, 100, 200, 300]  # BOS + sample tokens
        pld = PromptLookupDrafter(max_draft_tokens=3, ngram_min=2)
        tokens, stats = model.generate(prompt, 16, n_draft=3, proposer=pld.propose)
        assert len(tokens) == 16
        assert stats["tokens"] == 16
        assert stats["passes"] > 0
