"""
Feature 3: MoE Forward (TP Mode)

Implements Mixture-of-Experts forward pass for MiniMax-M2.5:
  - 256 total experts, 8 activated per token
  - SwiGLU activation (gate_proj * up_proj → silu → down_proj)
  - TP mode: each GPU holds all experts but only a shard of each
    expert's weight; all_reduce after expert computation
  - Optimized token dispatch using sort-and-slice (avoids Python loops)

All operations use standard PyTorch — no custom C++ operators.

Architecture:
    gate_proj: [hidden_dim, intermediate_dim]  — "gate" for SwiGLU
    up_proj:   [hidden_dim, intermediate_dim]  — "up" projection
    down_proj: [intermediate_dim, hidden_dim]  — "down" projection
    activation: SiLU(gate) * up → down
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from vllm_axv.ops.routing import select_experts


class MoEExpertWeights:
    """
    Container for stacked expert weights.

    All expert weights are stacked into single tensors for efficient
    batch indexing:
        gate_proj_weight: [num_experts, intermediate_dim, hidden_dim]
        up_proj_weight:   [num_experts, intermediate_dim, hidden_dim]
        down_proj_weight: [num_experts, hidden_dim, intermediate_dim]
    """

    def __init__(
        self,
        num_experts: int,
        hidden_dim: int,
        intermediate_dim: int,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | None = None,
    ):
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        dev = device or torch.device("cpu")

        self.gate_proj_weight = torch.zeros(
            num_experts, intermediate_dim, hidden_dim, dtype=dtype, device=dev
        )
        self.up_proj_weight = torch.zeros(
            num_experts, intermediate_dim, hidden_dim, dtype=dtype, device=dev
        )
        self.down_proj_weight = torch.zeros(
            num_experts, hidden_dim, intermediate_dim, dtype=dtype, device=dev
        )

    def load_expert(self, expert_idx: int, gate: torch.Tensor, up: torch.Tensor, down: torch.Tensor) -> None:
        """Load weights for a single expert."""
        self.gate_proj_weight[expert_idx].copy_(gate)
        self.up_proj_weight[expert_idx].copy_(up)
        self.down_proj_weight[expert_idx].copy_(down)


def moe_forward_sorted(
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    gate_proj_weight: torch.Tensor,
    up_proj_weight: torch.Tensor,
    down_proj_weight: torch.Tensor,
    num_experts: int,
) -> torch.Tensor:
    """
    Optimized MoE forward using sort-and-slice dispatch.

    Instead of a Python loop over experts with boolean masking, this
    implementation:
      1. Flattens tokens × top_k into a 1D sequence.
      2. Sorts by expert ID to form contiguous expert-token blocks.
      3. Iterates over experts using slice indexing (much faster).
      4. Un-sorts and reduces to get the final output.

    Args:
        hidden_states:    [N, D] input tokens.
        topk_weights:     [N, top_k] routing weights (float32).
        topk_ids:         [N, top_k] selected expert indices.
        gate_proj_weight: [E, I, D] stacked gate projection weights.
        up_proj_weight:   [E, I, D] stacked up projection weights.
        down_proj_weight: [E, D, I] stacked down projection weights.
        num_experts:      Total number of experts (E).

    Returns:
        Output tensor of shape ``[N, D]``.
    """
    N, D = hidden_states.shape
    top_k = topk_ids.shape[1]

    # Flatten: [N * top_k]
    flat_ids = topk_ids.view(-1)             # [N*K]
    flat_weights = topk_weights.view(-1, 1)  # [N*K, 1]

    # Replicate hidden states: [N, D] → [N*K, D]
    x = hidden_states.unsqueeze(1).expand(-1, top_k, -1).reshape(-1, D)

    # Sort by expert ID for contiguous slicing
    sorted_expert_ids, sort_indices = flat_ids.sort(stable=True)
    x_sorted = x[sort_indices]
    weights_sorted = flat_weights[sort_indices]

    # Count tokens per expert
    expert_counts = torch.zeros(num_experts, dtype=torch.long, device=x.device)
    expert_counts.scatter_add_(0, sorted_expert_ids.long(), torch.ones_like(sorted_expert_ids, dtype=torch.long))

    # Compute output for each expert
    output_sorted = torch.empty_like(x_sorted)
    offset = 0

    for e_idx in range(num_experts):
        count = expert_counts[e_idx].item()
        if count == 0:
            continue
        end = offset + count
        tokens_e = x_sorted[offset:end]  # [count, D]

        # SwiGLU: silu(x @ gate^T) * (x @ up^T)
        gate_out = F.silu(tokens_e @ gate_proj_weight[e_idx].t())
        up_out = tokens_e @ up_proj_weight[e_idx].t()
        intermediate = gate_out * up_out

        # Down projection
        output_sorted[offset:end] = intermediate @ down_proj_weight[e_idx].t()
        offset = end

    # Un-sort
    unsorted_output = torch.empty_like(output_sorted)
    unsorted_output[sort_indices] = output_sorted

    # Apply routing weights and reduce
    weighted_output = unsorted_output * weights_sorted
    result = weighted_output.view(N, top_k, D).sum(dim=1)

    return result


class MoELayer(nn.Module):
    """
    Complete MoE layer for MiniMax-M2.5.

    Composes:
      - Gate linear projection (hidden → num_experts)
      - Sigmoid routing with grouped top-k and correction bias
      - Expert computation (SwiGLU FFN)
      - Optional TP all_reduce

    Args:
        hidden_dim:       Model hidden dimension (3072 for MiniMax-M2.5).
        intermediate_dim: Expert intermediate dimension.
        num_experts:      Total number of experts (256).
        top_k:            Experts activated per token (8).
        num_expert_group: Number of expert groups for grouped selection (32).
        topk_group:       Number of groups to activate (8).
        tp_size:          Tensor parallel world size.
    """

    def __init__(
        self,
        hidden_dim: int = 3072,
        intermediate_dim: int = 9216,
        num_experts: int = 256,
        top_k: int = 8,
        num_expert_group: int = 32,
        topk_group: int = 8,
        tp_size: int = 1,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | None = None,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.num_expert_group = num_expert_group
        self.topk_group = topk_group
        self.tp_size = tp_size

        # TP: each rank holds a shard of the intermediate dimension
        self.local_intermediate_dim = intermediate_dim // tp_size

        # Gate (always full size, not sharded)
        self.gate = nn.Linear(hidden_dim, num_experts, bias=False, dtype=torch.float32, device=device)

        # Correction bias (learnable, per-expert)
        self.e_score_correction_bias = nn.Parameter(
            torch.zeros(num_experts, dtype=torch.float32, device=device)
        )

        # Expert weights (stacked for efficient indexing)
        dev = device or torch.device("cpu")
        self.gate_proj_weight = nn.Parameter(
            torch.empty(num_experts, self.local_intermediate_dim, hidden_dim, dtype=dtype, device=dev)
        )
        self.up_proj_weight = nn.Parameter(
            torch.empty(num_experts, self.local_intermediate_dim, hidden_dim, dtype=dtype, device=dev)
        )
        self.down_proj_weight = nn.Parameter(
            torch.empty(num_experts, hidden_dim, self.local_intermediate_dim, dtype=dtype, device=dev)
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Args:
            hidden_states: [num_tokens, hidden_dim]

        Returns:
            Output tensor of shape ``[num_tokens, hidden_dim]``.
        """
        N, D = hidden_states.shape

        # 1. Routing
        router_logits = self.gate(hidden_states.float())  # [N, E]
        topk_weights, topk_ids = select_experts(
            hidden_states=hidden_states,
            router_logits=router_logits,
            top_k=self.top_k,
            num_expert_group=self.num_expert_group,
            topk_group=self.topk_group,
            scoring_func="sigmoid",
            e_score_correction_bias=self.e_score_correction_bias,
            renormalize=False,
        )

        # 2. Expert computation
        output = moe_forward_sorted(
            hidden_states=hidden_states,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            gate_proj_weight=self.gate_proj_weight,
            up_proj_weight=self.up_proj_weight,
            down_proj_weight=self.down_proj_weight,
            num_experts=self.num_experts,
        )

        # 3. TP all_reduce (each rank computed on a shard of intermediate_dim)
        if self.tp_size > 1:
            import torch.distributed as dist
            dist.all_reduce(output)

        return output
