"""Tests for PromptLookupDrafter."""
import pytest
from airllm.prompt_lookup import PromptLookupDrafter


def test_init_validation():
    with pytest.raises(ValueError, match="ngram_min"):
        PromptLookupDrafter(ngram_min=0)
    with pytest.raises(ValueError, match="ngram_max"):
        PromptLookupDrafter(ngram_min=3, ngram_max=2)
    with pytest.raises(ValueError, match="max_draft_tokens"):
        PromptLookupDrafter(max_draft_tokens=0)


def test_propose_basic_match():
    drafter = PromptLookupDrafter(max_draft_tokens=3, ngram_min=2, ngram_max=4)
    # Pattern: [10, 20, 30, 40, 50, 60, ..., 10, 20, 30]
    history = [10, 20, 30, 40, 50, 60, 99, 10, 20, 30]
    proposed = drafter.propose(history)
    # Suffix [10, 20, 30] matched at index 0..2, tokens following are [40, 50, 60]
    assert proposed == [40, 50, 60]


def test_propose_respects_k():
    drafter = PromptLookupDrafter(max_draft_tokens=5, ngram_min=2, ngram_max=4)
    history = [10, 20, 30, 40, 50, 60, 99, 10, 20, 30]
    assert drafter.propose(history, k=2) == [40, 50]
    assert drafter.propose(history, k=1) == [40]


def test_propose_backoff():
    drafter = PromptLookupDrafter(max_draft_tokens=3, ngram_min=1, ngram_max=4)
    # [1, 2, 99, 88, 77, 2] -> suffix [2] matches index 1, continuation is [99, 88, 77]
    history = [1, 2, 99, 88, 77, 2]
    proposed = drafter.propose(history)
    assert proposed == [99, 88, 77]


def test_propose_no_match():
    drafter = PromptLookupDrafter(max_draft_tokens=3, ngram_min=2, ngram_max=4)
    history = [1, 2, 3, 4, 5, 6, 7, 8]
    assert drafter.propose(history) == []


def test_propose_short_history():
    drafter = PromptLookupDrafter(max_draft_tokens=3, ngram_min=2, ngram_max=4)
    assert drafter.propose([]) == []
    assert drafter.propose([1]) == []
    assert drafter.propose([1, 2]) == []


def test_propose_recency_bias():
    drafter = PromptLookupDrafter(max_draft_tokens=2, ngram_min=2, ngram_max=2)
    # [1, 2, 10, 20, 1, 2, 30, 40, 1, 2]
    # Suffix [1, 2] appears at idx 0 (followed by 10, 20) and idx 4 (followed by 30, 40).
    # Recency bias should pick the latest continuation: [30, 40].
    history = [1, 2, 10, 20, 1, 2, 30, 40, 1, 2]
    assert drafter.propose(history) == [30, 40]
