"""
Feature 6: KV Head Replication & k_norm Weight Sharding

MiniMax-M2.5 has:
  - 64 Q heads, 8 KV heads, TP=8
  - With TP=8: each GPU gets 8 Q heads but only 1 KV head
  - KV heads must be REPLICATED (not split) when num_kv_heads <= tp_size
  - k_norm weight must be sharded by KV head dimension, not by TP rank

This module provides weight loading utilities that handle:
  1. Column-parallel splitting for Q/gate/up projections
  2. Row-parallel splitting for O/down projections
  3. KV head replication when num_kv_heads < tp_size
  4. k_norm weight sharding by KV head count

All operations use standard PyTorch — no custom C++ operators.
"""

from __future__ import annotations

import logging
from typing import Any

import torch

logger = logging.getLogger(__name__)


def compute_kv_head_mapping(
    num_kv_heads: int,
    tp_size: int,
    tp_rank: int,
) -> dict[str, Any]:
    """
    Compute how KV heads are distributed across TP ranks.

    When ``num_kv_heads >= tp_size``:
        Standard split — each rank gets ``num_kv_heads // tp_size`` heads.
    When ``num_kv_heads < tp_size``:
        Replication — multiple ranks share the same KV head.
        Each rank gets 1 KV head (replicated from the pool).

    Returns:
        Dict with:
          - ``local_kv_heads``: Number of KV heads on this rank.
          - ``kv_head_indices``: Which global KV heads this rank has.
          - ``replicated``: Whether replication is used.
          - ``replication_factor``: How many ranks share each KV head.
    """
    if num_kv_heads > tp_size:
        # Standard split
        heads_per_rank = num_kv_heads // tp_size
        start = tp_rank * heads_per_rank
        indices = list(range(start, start + heads_per_rank))
        return {
            "local_kv_heads": heads_per_rank,
            "kv_head_indices": indices,
            "replicated": False,
            "replication_factor": 1,
        }
    else:
        # Replication: each rank gets 1 KV head, replicated
        replication_factor = tp_size // num_kv_heads
        kv_head_idx = tp_rank // replication_factor
        return {
            "local_kv_heads": 1,
            "kv_head_indices": [kv_head_idx],
            "replicated": True,
            "replication_factor": replication_factor,
        }


def shard_qkv_weight(
    weight: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    tp_size: int,
    tp_rank: int,
    proj_type: str = "q",
) -> torch.Tensor:
    """
    Shard a Q/K/V projection weight for tensor parallelism.

    Args:
        weight:       Full weight tensor of shape ``[out_features, in_features]``.
        num_q_heads:  Total number of Q heads (e.g. 64).
        num_kv_heads: Total number of KV heads (e.g. 8).
        head_dim:     Head dimension (e.g. 128).
        tp_size:      Tensor parallel world size.
        tp_rank:      This rank's position.
        proj_type:    ``"q"`` for Q projection, ``"k"`` or ``"v"`` for KV.

    Returns:
        Sharded weight for this TP rank.
    """
    if proj_type == "q":
        # Q: standard column-parallel split
        total_dim = num_q_heads * head_dim
        shard_dim = total_dim // tp_size
        start = tp_rank * shard_dim
        return weight[start : start + shard_dim, :].contiguous()
    elif proj_type in ("k", "v"):
        mapping = compute_kv_head_mapping(num_kv_heads, tp_size, tp_rank)
        indices = mapping["kv_head_indices"]
        # Select the heads for this rank
        shards = []
        for idx in indices:
            start = idx * head_dim
            end = start + head_dim
            shards.append(weight[start:end, :])
        return torch.cat(shards, dim=0).contiguous()
    else:
        raise ValueError(f"Unknown proj_type: {proj_type}")


def shard_output_weight(
    weight: torch.Tensor,
    tp_size: int,
    tp_rank: int,
) -> torch.Tensor:
    """
    Shard output projection weight (row-parallel).

    The output projection splits along the input (column) dimension
    and requires all_reduce after the matmul.

    Args:
        weight: ``[hidden_dim, num_heads * head_dim]``
        tp_size: TP world size.
        tp_rank: This rank.

    Returns:
        Sharded weight: ``[hidden_dim, local_heads * head_dim]``
    """
    in_features = weight.shape[1]
    shard_size = in_features // tp_size
    start = tp_rank * shard_size
    return weight[:, start : start + shard_size].contiguous()


def shard_knorm_weight(
    knorm_weight: torch.Tensor,
    num_kv_heads: int,
    head_dim: int,
    tp_size: int,
    tp_rank: int,
) -> torch.Tensor:
    """
    Shard k_norm weight by KV head.

    k_norm has shape ``[num_kv_heads * head_dim]``.  When KV heads are
    replicated (num_kv_heads < tp_size), the norm weight is sharded by
    KV head — each rank loads only the weight slice for its KV head.

    Args:
        knorm_weight: Full k_norm weight ``[num_kv_heads * head_dim]``.
        num_kv_heads: Total KV heads.
        head_dim:     Head dimension.
        tp_size:      TP world size.
        tp_rank:      This rank.

    Returns:
        Sharded norm weight for this rank's KV head(s).
    """
    mapping = compute_kv_head_mapping(num_kv_heads, tp_size, tp_rank)
    indices = mapping["kv_head_indices"]
    shards = []
    for idx in indices:
        start = idx * head_dim
        end = start + head_dim
        shards.append(knorm_weight[start:end])
    return torch.cat(shards, dim=0).contiguous()


def shard_gate_weight(
    weight: torch.Tensor,
    tp_size: int,
    tp_rank: int,
) -> torch.Tensor:
    """
    Shard MoE gate (router) projection weight.

    Gate projects to num_experts, which is NOT sharded in TP mode
    (each rank needs the full gate to compute routing).
    Returns the full weight unchanged.
    """
    return weight


def shard_expert_weight(
    weight: torch.Tensor,
    tp_size: int,
    tp_rank: int,
    shard_dim: int = 0,
) -> torch.Tensor:
    """
    Shard an expert's weight tensor along the specified dimension.

    For gate_proj/up_proj: shard along ``intermediate_dim`` (dim=0).
    For down_proj: shard along ``intermediate_dim`` (dim=1).

    Args:
        weight:     Expert weight ``[out_dim, in_dim]``.
        tp_size:    TP world size.
        tp_rank:    This rank.
        shard_dim:  Dimension to shard (0 for column-parallel, 1 for row-parallel).

    Returns:
        Sharded weight slice for this rank.
    """
    total = weight.shape[shard_dim]
    shard_size = total // tp_size
    start = tp_rank * shard_size
    if shard_dim == 0:
        return weight[start : start + shard_size, :].contiguous()
    else:
        return weight[:, start : start + shard_size].contiguous()


class WeightLoader:
    """
    High-level weight loading orchestrator for MiniMax-M2.5.

    Handles the mapping from checkpoint parameter names to model parameters,
    including TP sharding, KV head replication, and FP8 dequantization.
    """

    def __init__(
        self,
        tp_size: int = 1,
        tp_rank: int = 0,
        num_q_heads: int = 64,
        num_kv_heads: int = 8,
        head_dim: int = 128,
        num_experts: int = 256,
        intermediate_dim: int = 9216,
    ):
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.num_experts = num_experts
        self.intermediate_dim = intermediate_dim

    def shard_weight(self, name: str, weight: torch.Tensor) -> torch.Tensor:
        """
        Given a checkpoint parameter name and its weight, return the
        TP-sharded weight for this rank.

        Pattern-matches on the name to determine the sharding strategy.
        """
        if self.tp_size <= 1:
            return weight

        # Q projection
        if "q_proj.weight" in name:
            return shard_qkv_weight(
                weight, self.num_q_heads, self.num_kv_heads,
                self.head_dim, self.tp_size, self.tp_rank, "q"
            )
        # K projection
        elif "k_proj.weight" in name:
            return shard_qkv_weight(
                weight, self.num_q_heads, self.num_kv_heads,
                self.head_dim, self.tp_size, self.tp_rank, "k"
            )
        # V projection
        elif "v_proj.weight" in name:
            return shard_qkv_weight(
                weight, self.num_q_heads, self.num_kv_heads,
                self.head_dim, self.tp_size, self.tp_rank, "v"
            )
        # Output projection (row-parallel)
        elif "o_proj.weight" in name:
            return shard_output_weight(weight, self.tp_size, self.tp_rank)
        # Beta projection (same sharding as Q)
        elif "beta_proj.weight" in name or "gate_proj_b.weight" in name:
            total = weight.shape[0]
            shard = total // self.tp_size
            start = self.tp_rank * shard
            return weight[start : start + shard, :].contiguous()
        # k_norm weight
        elif "k_norm" in name and "weight" in name:
            return shard_knorm_weight(
                weight, self.num_kv_heads, self.head_dim,
                self.tp_size, self.tp_rank,
            )
        # q_norm weight (split like Q heads)
        elif "q_norm" in name and "weight" in name:
            total = weight.shape[0]
            shard = total // self.tp_size
            start = self.tp_rank * shard
            return weight[start : start + shard].contiguous()
        # MoE gate (NOT sharded)
        elif "gate.weight" in name and "experts" not in name:
            return weight
        # MoE expert gate_proj / up_proj (column-parallel on intermediate_dim)
        elif any(p in name for p in ["gate_proj.weight", "up_proj.weight"]) and "experts" in name:
            return shard_expert_weight(weight, self.tp_size, self.tp_rank, shard_dim=0)
        # MoE expert down_proj (row-parallel on intermediate_dim)
        elif "down_proj.weight" in name and "experts" in name:
            return shard_expert_weight(weight, self.tp_size, self.tp_rank, shard_dim=1)
        # Embedding and LM head (column-parallel on vocab)
        elif "embed_tokens" in name or "lm_head" in name:
            vocab_size = weight.shape[0]
            shard = vocab_size // self.tp_size
            start = self.tp_rank * shard
            return weight[start : start + shard, :].contiguous()
        # Everything else: not sharded (layernorm, biases, etc.)
        else:
            return weight
