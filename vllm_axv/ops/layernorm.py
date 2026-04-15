"""
Feature 5: QK Norm with TP Awareness

Implements RMSNorm variants that are aware of Tensor Parallelism:
  - Standard RMSNorm (pure PyTorch)
  - TP-aware RMSNorm that computes global variance via all_reduce
  - Fused Add-RMSNorm (residual connection + normalization)

MiniMax-M2.5 applies per-layer RMSNorm to Q and K projections.
When TP splits heads across GPUs, each GPU only sees a shard of the
full vector.  The variance must be computed globally (all_reduce) and
then a correction factor applied locally.

All operations use standard PyTorch — no custom C++ operators.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    """
    Standard Root Mean Square Layer Normalization.

    ``y = x * weight / sqrt(mean(x^2) + eps)``
    """

    def __init__(self, hidden_size: int, eps: float = 1e-6, dtype: torch.dtype | None = None):
        super().__init__()
        self.hidden_size = hidden_size
        self.variance_epsilon = eps
        factory_kwargs = {"dtype": dtype} if dtype is not None else {}
        self.weight = nn.Parameter(torch.ones(hidden_size, **factory_kwargs))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        x_f32 = x.float()
        variance = x_f32.pow(2).mean(dim=-1, keepdim=True)
        x_normed = x_f32 * torch.rsqrt(variance + self.variance_epsilon)
        return (x_normed * self.weight).to(input_dtype)


class FusedAddRMSNorm(nn.Module):
    """
    Fused residual-add + RMSNorm.

    Computes ``residual = x + residual`` then ``output = RMSNorm(residual)``.
    Returns ``(output, residual)`` so the residual can be passed to the next layer.
    """

    def __init__(self, hidden_size: int, eps: float = 1e-6, dtype: torch.dtype | None = None):
        super().__init__()
        self.hidden_size = hidden_size
        self.variance_epsilon = eps
        factory_kwargs = {"dtype": dtype} if dtype is not None else {}
        self.weight = nn.Parameter(torch.ones(hidden_size, **factory_kwargs))

    def forward(
        self, x: torch.Tensor, residual: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        residual = residual + x
        x_f32 = residual.float()
        variance = x_f32.pow(2).mean(dim=-1, keepdim=True)
        x_normed = x_f32 * torch.rsqrt(variance + self.variance_epsilon)
        output = (x_normed * self.weight).to(x.dtype)
        return output, residual


class RMSNormTP(nn.Module):
    """
    TP-aware RMSNorm.

    When the input tensor is split across TP ranks (each rank holds a
    shard of the hidden dimension), the local variance is only a partial
    estimate.  This module computes the **global** variance via
    ``all_reduce`` and applies the correct normalization factor.

    Used for MiniMax-M2.5 QK Norm where Q heads are split across TP ranks.

    Math:
        local_var  = mean(x_local^2)
        global_var = all_reduce(local_var) / tp_size
        rstd       = rsqrt(global_var + eps)
        output     = x_local * rstd * weight
    """

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        tp_world_size: int = 1,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.full_hidden_size = hidden_size
        self.variance_epsilon = eps
        self.tp_world_size = tp_world_size
        local_size = hidden_size // tp_world_size if tp_world_size > 1 else hidden_size
        factory_kwargs = {"dtype": dtype} if dtype is not None else {}
        self.weight = nn.Parameter(torch.ones(local_size, **factory_kwargs))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        x_f32 = x.float()

        # Local partial variance
        local_var = x_f32.pow(2).mean(dim=-1, keepdim=True)  # [N, 1]

        if self.tp_world_size > 1:
            import torch.distributed as dist

            # All-reduce to get global variance sum
            global_var = local_var.clone()
            dist.all_reduce(global_var)
            global_var = global_var / self.tp_world_size
        else:
            global_var = local_var

        rstd = torch.rsqrt(global_var + self.variance_epsilon)
        x_normed = x_f32 * rstd
        return (x_normed * self.weight).to(input_dtype)


class MiniMaxRMSNormTP(nn.Module):
    """
    MiniMax-specific TP-aware RMSNorm for k_norm.

    When ``total_num_kv_heads < tp_size`` (e.g. 8 KV heads, TP=8),
    KV heads are **replicated** across TP ranks.  The norm weight is
    sharded by KV head, not by TP rank.

    ``weight_shard_world_size`` and ``weight_shard_rank`` control which
    slice of the full norm weight this rank loads.
    """

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        weight_shard_world_size: int = 1,
        weight_shard_rank: int = 0,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.full_hidden_size = hidden_size
        self.variance_epsilon = eps
        self.weight_shard_world_size = weight_shard_world_size
        self.weight_shard_rank = weight_shard_rank

        shard_size = hidden_size // weight_shard_world_size
        factory_kwargs = {"dtype": dtype} if dtype is not None else {}
        self.weight = nn.Parameter(torch.ones(shard_size, **factory_kwargs))

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor) -> None:
        """Custom weight loader that selects the correct shard."""
        shard_size = loaded_weight.shape[0] // self.weight_shard_world_size
        start = self.weight_shard_rank * shard_size
        end = start + shard_size
        param.data.copy_(loaded_weight[start:end])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        x_f32 = x.float()
        variance = x_f32.pow(2).mean(dim=-1, keepdim=True)
        x_normed = x_f32 * torch.rsqrt(variance + self.variance_epsilon)
        return (x_normed * self.weight).to(input_dtype)


def qk_norm_with_tp(
    q: torch.Tensor,
    k: torch.Tensor,
    q_norm: RMSNormTP | RMSNorm,
    k_norm: MiniMaxRMSNormTP | RMSNorm,
    tp_size: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Apply QK normalization with TP-aware variance computation.

    Optimization: fuse Q and K variance all_reduce into a single
    communication call by concatenating before the collective.

    Args:
        q: Query tensor, shape ``[N, local_q_dim]``.
        k: Key tensor, shape ``[N, local_k_dim]``.
        q_norm: RMSNorm module for Q.
        k_norm: RMSNorm module for K.
        tp_size: Tensor parallel world size.

    Returns:
        Normalized (q, k) tensors.
    """
    if tp_size <= 1:
        return q_norm(q), k_norm(k)

    import torch.distributed as dist

    input_dtype = q.dtype
    q_f32 = q.float()
    k_f32 = k.float()

    q_local_var = q_f32.pow(2).mean(dim=-1, keepdim=True)
    k_local_var = k_f32.pow(2).mean(dim=-1, keepdim=True)

    # Fused all_reduce: 1 call instead of 2
    qk_var = torch.cat([q_local_var, k_local_var], dim=-1)  # [N, 2]
    dist.all_reduce(qk_var)
    qk_var = qk_var / tp_size
    q_global_var, k_global_var = qk_var.chunk(2, dim=-1)

    q_rstd = torch.rsqrt(q_global_var + q_norm.variance_epsilon)
    k_rstd = torch.rsqrt(k_global_var + k_norm.variance_epsilon)

    q_out = (q_f32 * q_rstd).to(input_dtype) * q_norm.weight
    k_out = (k_f32 * k_rstd).to(input_dtype) * k_norm.weight

    return q_out, k_out
