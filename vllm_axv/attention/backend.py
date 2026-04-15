"""
Attention Backend for AXV Platform

Provides a unified attention backend that dispatches between:
  - Linear attention (GDN) for MiniMax-M2.5 (attn_type=1)
  - Standard scaled-dot-product attention for any standard layers

This backend integrates with vLLM's attention dispatch system.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F


class AXVAttentionBackend:
    """
    Attention backend for the AXV platform.

    Provides factory methods for creating attention metadata and
    dispatching attention computation.
    """

    @staticmethod
    def get_name() -> str:
        return "AXV"

    @staticmethod
    def get_impl_cls() -> type:
        return AXVAttentionImpl


class AXVAttentionImpl:
    """
    Attention implementation that supports both standard and linear attention.
    """

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        num_kv_heads: int | None = None,
        scale: float | None = None,
        attn_type: int = 0,
        **kwargs: Any,
    ):
        self.num_heads = num_heads
        self.head_size = head_size
        self.num_kv_heads = num_kv_heads or num_heads
        self.scale = scale or (1.0 / (head_size ** 0.5))
        self.attn_type = attn_type
        self.num_kv_groups = num_heads // self.num_kv_heads

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_metadata: Any = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """
        Dispatch to the appropriate attention implementation.

        For standard attention (attn_type=0):
            Uses PyTorch's scaled_dot_product_attention.
        For linear attention (attn_type=1):
            Should be handled externally by the model's attention layer
            using GatedDeltaNet. This method provides a fallback.
        """
        if self.attn_type == 1:
            # Linear attention should be handled by the model layer directly.
            # This fallback uses a simple linear approximation.
            return self._linear_attention_fallback(q, k, v)
        else:
            return self._standard_attention(q, k, v)

    def _standard_attention(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> torch.Tensor:
        """Standard scaled dot-product attention using PyTorch SDPA."""
        # Reshape for SDPA: [B, H, L, D]
        if q.dim() == 3:
            # [N, H, D] → [1, H, N, D]
            q = q.unsqueeze(0).transpose(1, 2)
            k = k.unsqueeze(0).transpose(1, 2)
            v = v.unsqueeze(0).transpose(1, 2)
            squeeze = True
        else:
            squeeze = False

        # Expand KV heads for GQA
        if self.num_kv_groups > 1:
            k = k.unsqueeze(2).expand(-1, -1, self.num_kv_groups, -1, -1)
            k = k.reshape(k.shape[0], -1, k.shape[3], k.shape[4])
            v = v.unsqueeze(2).expand(-1, -1, self.num_kv_groups, -1, -1)
            v = v.reshape(v.shape[0], -1, v.shape[3], v.shape[4])

        output = F.scaled_dot_product_attention(q, k, v, scale=self.scale)

        if squeeze:
            output = output.squeeze(0).transpose(0, 1)  # [N, H, D]

        return output

    def _linear_attention_fallback(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> torch.Tensor:
        """
        Simple linear attention fallback: o = (Q K^T) V / normalizer.
        This is NOT the GDN algorithm — just a compatibility fallback.
        The real GDN implementation is in linear_attention.py.
        """
        if q.dim() == 3:
            q = q.unsqueeze(0).transpose(1, 2)
            k = k.unsqueeze(0).transpose(1, 2)
            v = v.unsqueeze(0).transpose(1, 2)
            squeeze = True
        else:
            squeeze = False

        # Expand KV heads
        if self.num_kv_groups > 1:
            k = k.unsqueeze(2).expand(-1, -1, self.num_kv_groups, -1, -1)
            k = k.reshape(k.shape[0], -1, k.shape[3], k.shape[4])
            v = v.unsqueeze(2).expand(-1, -1, self.num_kv_groups, -1, -1)
            v = v.reshape(v.shape[0], -1, v.shape[3], v.shape[4])

        # Simple linear attention: softmax(Q) @ (softmax(K)^T @ V)
        q_prime = F.elu(q) + 1
        k_prime = F.elu(k) + 1
        kv = torch.matmul(k_prime.transpose(-2, -1), v)
        output = torch.matmul(q_prime, kv)
        normalizer = torch.matmul(q_prime, k_prime.transpose(-2, -1).sum(dim=-1, keepdim=True))
        output = output / (normalizer + 1e-6)

        if squeeze:
            output = output.squeeze(0).transpose(0, 1)

        return output
