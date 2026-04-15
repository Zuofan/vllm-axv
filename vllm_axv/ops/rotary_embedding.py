"""
Feature 9: RoPE (Partial Dimension Rotary Position Embedding)

MiniMax-M2.5 uses partial-dimension RoPE:
  - ``head_dim = 128``
  - ``rotary_dim = 64`` (only the first 64 dimensions are rotated)
  - The remaining 64 dimensions pass through unchanged.

This module provides a pure PyTorch implementation of RoPE that:
  1. Pre-computes cos/sin cache for all positions up to ``max_position``.
  2. Applies Neox-style rotation to only the first ``rotary_dim`` dimensions.

No custom C++ operators required.
"""

from __future__ import annotations


import torch
import torch.nn as nn


class RotaryEmbedding(nn.Module):
    """
    Rotary Position Embedding with partial-dimension support.

    Pre-computes a cos/sin cache indexed by position.  During forward,
    positions are used to look up the appropriate rotation matrices.
    """

    def __init__(
        self,
        head_dim: int = 128,
        rotary_dim: int | None = None,
        max_position_embeddings: int = 200000,
        base: float = 10000.0,
        dtype: torch.dtype = torch.float32,
        device: torch.device | None = None,
    ):
        super().__init__()
        self.head_dim = head_dim
        self.rotary_dim = rotary_dim or head_dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base

        # Compute inverse frequencies
        inv_freq = 1.0 / (
            base ** (torch.arange(0, self.rotary_dim, 2, dtype=torch.float32) / self.rotary_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        # Build cos/sin cache
        self._build_cache(max_position_embeddings, device or torch.device("cpu"), dtype)

    def _build_cache(self, max_pos: int, device: torch.device, dtype: torch.dtype) -> None:
        positions = torch.arange(max_pos, dtype=torch.float32, device=device)
        freqs = torch.outer(positions, self.inv_freq.to(device))  # [max_pos, rotary_dim/2]
        # Duplicate for (cos, sin) pairs: [max_pos, rotary_dim]
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos_cache", emb.cos().to(dtype), persistent=False)
        self.register_buffer("sin_cache", emb.sin().to(dtype), persistent=False)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Apply rotary embedding to Q and K.

        Args:
            q: ``[num_tokens, num_q_heads, head_dim]``
            k: ``[num_tokens, num_kv_heads, head_dim]``
            positions: ``[num_tokens]`` — position index for each token.

        Returns:
            Rotated ``(q, k)`` tensors with the same shape.
        """
        cos = self.cos_cache[positions]  # [N, rotary_dim]
        sin = self.sin_cache[positions]  # [N, rotary_dim]

        q = self._apply_rotary(q, cos, sin)
        k = self._apply_rotary(k, cos, sin)
        return q, k

    def _apply_rotary(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        """
        Apply rotation to the first ``rotary_dim`` dimensions.

        Args:
            x:   ``[N, num_heads, head_dim]``
            cos: ``[N, rotary_dim]``
            sin: ``[N, rotary_dim]``
        """
        rd = self.rotary_dim
        x_rot = x[..., :rd]       # Dimensions to rotate
        x_pass = x[..., rd:]      # Dimensions to pass through

        # Reshape cos/sin for broadcasting: [N, 1, rotary_dim]
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)

        # Neox-style rotation: [-x2, x1] paired with [x1, x2]
        x_rotated = x_rot * cos + _rotate_half(x_rot) * sin

        if x_pass.shape[-1] > 0:
            return torch.cat([x_rotated, x_pass], dim=-1)
        return x_rotated


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate half: split last dim in two halves and swap with negation."""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_partial_rotary_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    rotary_dim: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Standalone function to apply partial RoPE.

    This is a convenience wrapper for cases where the ``RotaryEmbedding``
    module's ``cos_sin_cache`` is managed externally (e.g. by vLLM).

    Args:
        q:              ``[N, num_heads, head_dim]``
        k:              ``[N, num_kv_heads, head_dim]``
        positions:      ``[N]``
        cos_sin_cache:  ``[max_pos, rotary_dim]`` — interleaved cos and sin.
        rotary_dim:     Number of dimensions to rotate (default 64).
    """
    half_rd = rotary_dim // 2
    cache = cos_sin_cache[positions]  # [N, rotary_dim]
    cos = cache[:, :half_rd]          # [N, half_rd]
    sin = cache[:, half_rd:]          # [N, half_rd]

    # Duplicate for full rotary_dim
    cos = torch.cat([cos, cos], dim=-1).unsqueeze(1)  # [N, 1, rotary_dim]
    sin = torch.cat([sin, sin], dim=-1).unsqueeze(1)

    q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
    k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]

    q_rot = q_rot * cos + _rotate_half(q_rot) * sin
    k_rot = k_rot * cos + _rotate_half(k_rot) * sin

    q = torch.cat([q_rot, q_pass], dim=-1) if q_pass.shape[-1] > 0 else q_rot
    k = torch.cat([k_rot, k_pass], dim=-1) if k_pass.shape[-1] > 0 else k_rot

    return q, k
