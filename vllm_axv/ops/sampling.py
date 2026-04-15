"""
Feature 11: Basic Sampling

Provides top-k / top-p / temperature / greedy sampling using
standard PyTorch operations.

For production use, vLLM's upstream sampling infrastructure handles
this natively.  This module provides a standalone implementation for
testing and for NPU platforms where the vLLM sampler may not be
directly usable.

All operations use standard PyTorch — no custom C++ operators.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def sample(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    greedy: bool = False,
) -> torch.Tensor:
    """
    Sample token IDs from logits.

    Args:
        logits:      Raw logits of shape ``[batch, vocab_size]``.
        temperature: Softmax temperature (1.0 = neutral, <1 = sharper, >1 = flatter).
        top_k:       If > 0, keep only top-k tokens.
        top_p:       If < 1.0, use nucleus (top-p) sampling.
        greedy:      If True, ignore temperature/top_k/top_p and take argmax.

    Returns:
        Token IDs of shape ``[batch]`` (int64).
    """
    if greedy:
        return logits.argmax(dim=-1)

    # Temperature scaling
    if temperature != 1.0:
        logits = logits / temperature

    # Top-k filtering
    if top_k > 0:
        logits = _top_k_filter(logits, top_k)

    # Top-p (nucleus) filtering
    if top_p < 1.0:
        logits = _top_p_filter(logits, top_p)

    # Convert to probabilities and sample
    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1).squeeze(-1)


def _top_k_filter(logits: torch.Tensor, top_k: int) -> torch.Tensor:
    """Zero out all logits except the top-k highest."""
    top_k = min(top_k, logits.size(-1))
    threshold = torch.topk(logits, top_k, dim=-1).values[:, -1:]
    return logits.masked_fill(logits < threshold, float("-inf"))


def _top_p_filter(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    """Zero out tokens below the nucleus probability threshold."""
    sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

    # Remove tokens with cumulative probability above the threshold
    # Shift right to keep at least one token
    sorted_mask = cumulative_probs - F.softmax(sorted_logits, dim=-1) >= top_p
    sorted_logits[sorted_mask] = float("-inf")

    # Un-sort
    return sorted_logits.scatter(1, sorted_indices, sorted_logits)


def apply_repetition_penalty(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    penalty: float = 1.0,
) -> torch.Tensor:
    """
    Apply repetition penalty to logits based on previously generated tokens.

    Args:
        logits:     ``[batch, vocab_size]``
        input_ids:  ``[batch, seq_len]`` — previously generated token IDs.
        penalty:    Penalty factor (1.0 = no penalty, >1.0 = penalize repetition).

    Returns:
        Modified logits with repetition penalty applied.
    """
    if penalty == 1.0:
        return logits

    # Gather logits for tokens that appeared in input
    score = torch.gather(logits, 1, input_ids)

    # Apply penalty: reduce positive scores, amplify negative scores
    score = torch.where(score < 0, score * penalty, score / penalty)

    # Scatter back
    return logits.scatter(1, input_ids, score)
