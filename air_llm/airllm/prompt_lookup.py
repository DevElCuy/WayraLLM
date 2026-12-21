"""Zero-dependency Prompt Lookup speculative drafter for WayraLLM.

Implements n-gram pattern matching over prompt and generated token history.
Proposes continuation tokens following the most recent match of the current suffix.
The suffix search runs on the CPU without a neural forward pass.
"""
from typing import List, Optional, Sequence


class PromptLookupDrafter:
    """Prompt-lookup speculative drafter.

    Searches past token history for occurrences of the current suffix n-gram
    and proposes the candidate tokens that followed that occurrence.
    """

    def __init__(
        self,
        *,
        max_draft_tokens: int = 3,
        ngram_min: int = 3,
        ngram_max: int = 4,
    ) -> None:
        if ngram_min < 1:
            raise ValueError(f"ngram_min must be >= 1, got {ngram_min}")
        if ngram_max < ngram_min:
            raise ValueError(f"ngram_max ({ngram_max}) must be >= ngram_min ({ngram_min})")
        if max_draft_tokens < 1:
            raise ValueError(f"max_draft_tokens must be >= 1, got {max_draft_tokens}")
        self.max_draft_tokens = max_draft_tokens
        self.ngram_min = ngram_min
        self.ngram_max = ngram_max

    def propose(
        self,
        history: Sequence[int],
        k: Optional[int] = None,
    ) -> List[int]:
        """Propose up to k continuation token IDs given the current history.

        Args:
            history: Full sequence of token IDs (prompt + generated tokens).
            k: Maximum number of tokens to propose (defaults to self.max_draft_tokens).

        Returns:
            List of proposed token IDs, or empty list if no pattern match found.
        """
        k = self.max_draft_tokens if k is None else min(k, self.max_draft_tokens)
        if k <= 0 or len(history) < self.ngram_min + 1:
            return []

        # Try longest n-gram down to ngram_min
        max_n = min(self.ngram_max, len(history) - 1)
        for n in range(max_n, self.ngram_min - 1, -1):
            suffix = tuple(history[-n:])
            # Search backward in history prior to the current suffix
            # Valid match index must have at least 1 token after it before history[-n:]
            # i.e., match starts at i, ends at i + n <= len(history) - n
            limit = len(history) - n
            for i in range(limit - 1, -1, -1):
                if tuple(history[i : i + n]) == suffix:
                    # Match found! Extract continuation immediately following match
                    cand = list(history[i + n : min(i + n + k, limit)])
                    if cand:
                        return cand
        return []
