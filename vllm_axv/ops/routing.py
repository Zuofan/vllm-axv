"""
Feature 8: Sigmoid Routing + Correction Bias

Implements MiniMax-M2.5's non-standard expert routing:
  - Sigmoid scoring (instead of softmax)
  - Grouped top-k selection (256 experts / 32 groups)
  - Correction bias for expert selection (bias added before top-k,
    but original scores used as routing weights)
  - No renormalization (weights do not sum to 1)

All operations use standard PyTorch — no custom C++ operators.
"""

from __future__ import annotations

import torch


def sigmoid_routing_with_bias(
    router_logits: torch.Tensor,
    top_k: int = 8,
    num_expert_group: int = 32,
    topk_group: int = 8,
    e_score_correction_bias: torch.Tensor | None = None,
    renormalize: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    MiniMax-M2.5 expert routing: sigmoid + grouped top-k + correction bias.

    Args:
        router_logits: Raw logits from the gate layer, shape ``[N, E]``
                       where *E* = 256 (total experts).
        top_k:         Number of experts to select per token (default 8).
        num_expert_group: Number of expert groups (default 32).
        topk_group:    Number of groups to activate (default 8).
        e_score_correction_bias: Optional bias of shape ``[E]`` added
                                 before top-k selection (but not used
                                 for final routing weights).
        renormalize:   Whether to renormalize final weights to sum to 1
                       (MiniMax uses ``False``).

    Returns:
        topk_weights: Routing weights, shape ``[N, top_k]``, in float32.
        topk_ids:     Selected expert indices, shape ``[N, top_k]``, int64.
    """
    # Step 1: Sigmoid scoring (must use float32 for numerical stability)
    scores = router_logits.float().sigmoid()  # [N, E]
    original_scores = scores

    # Step 2: Add correction bias for selection (if provided)
    if e_score_correction_bias is not None:
        scores_for_selection = scores + e_score_correction_bias.unsqueeze(0).float()
    else:
        scores_for_selection = scores

    # Step 3: Grouped top-k
    topk_ids = _grouped_topk(
        scores_for_selection,
        top_k=top_k,
        num_expert_group=num_expert_group,
        topk_group=topk_group,
    )

    # Step 4: Gather original (unbiased) scores as routing weights
    topk_weights = original_scores.gather(1, topk_ids)  # [N, top_k]

    # Step 5: Optional renormalization (MiniMax does NOT renormalize)
    if renormalize:
        topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-20)

    return topk_weights, topk_ids


def _grouped_topk(
    scores: torch.Tensor,
    top_k: int,
    num_expert_group: int,
    topk_group: int,
) -> torch.Tensor:
    """
    Grouped top-k expert selection.

    1. Divide experts into ``num_expert_group`` groups.
    2. For each group, compute the max score.
    3. Select the top ``topk_group`` groups.
    4. Mask experts in unselected groups.
    5. Select top ``top_k`` from remaining experts.

    Args:
        scores: Routing scores of shape ``[N, E]``.
        top_k:  Number of experts to select.
        num_expert_group: Number of expert groups (e.g. 32).
        topk_group: Number of groups to activate (e.g. 8).

    Returns:
        Expert indices of shape ``[N, top_k]`` (int64).
    """
    N, E = scores.shape
    experts_per_group = E // num_expert_group

    # Reshape into groups: [N, num_groups, experts_per_group]
    grouped = scores.view(N, num_expert_group, experts_per_group)

    # Per-group max score: [N, num_groups]
    group_scores = grouped.max(dim=-1).values

    # Select top groups: [N, topk_group]
    top_group_indices = torch.topk(group_scores, k=topk_group, dim=-1).indices

    # Build group mask: [N, num_groups]
    group_mask = torch.zeros(N, num_expert_group, device=scores.device, dtype=scores.dtype)
    group_mask.scatter_(1, top_group_indices, 1.0)

    # Expand mask to expert level: [N, E]
    expert_mask = (
        group_mask
        .unsqueeze(-1)
        .expand(N, num_expert_group, experts_per_group)
        .reshape(N, E)
    )

    # Mask unselected experts
    masked_scores = scores * expert_mask + (~expert_mask.bool()).float() * float("-inf")

    # Select top-k experts from masked scores
    topk_ids = torch.topk(masked_scores, k=top_k, dim=-1).indices.to(torch.int64)

    return topk_ids


def select_experts(
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    top_k: int = 8,
    num_expert_group: int = 32,
    topk_group: int = 8,
    scoring_func: str = "sigmoid",
    e_score_correction_bias: torch.Tensor | None = None,
    renormalize: bool = False,
    use_grouped_topk: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Unified expert selection entry point.

    Supports both ``sigmoid`` (MiniMax) and ``softmax`` (standard) scoring.
    """
    if scoring_func == "sigmoid":
        return sigmoid_routing_with_bias(
            router_logits,
            top_k=top_k,
            num_expert_group=num_expert_group,
            topk_group=topk_group,
            e_score_correction_bias=e_score_correction_bias,
            renormalize=renormalize,
        )
    elif scoring_func == "softmax":
        scores = router_logits.float().softmax(dim=-1)
        if use_grouped_topk:
            topk_ids = _grouped_topk(scores, top_k, num_expert_group, topk_group)
            topk_weights = scores.gather(1, topk_ids)
        else:
            topk_weights, topk_ids = torch.topk(scores, k=top_k, dim=-1)
        if renormalize:
            topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-20)
        return topk_weights, topk_ids.to(torch.int64)
    else:
        raise ValueError(f"Unsupported scoring function: {scoring_func}")
