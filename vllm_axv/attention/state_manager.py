"""
Feature 10: KV Cache / State Management

For linear attention (GDN), there is NO traditional KV cache.
Instead, each layer maintains two state tensors:
  - ``ssm_state``: [batch, num_heads, head_dim, head_dim] — the recurrent
    memory matrix S (also called the "state" in the delta rule)
  - ``conv_state``: [batch, num_heads, conv_width, head_dim] — short
    convolution state used in some GDN variants for local context

This module manages allocation, indexing, and lifecycle of these states.

Memory analysis for MiniMax-M2.5 (per sequence, BF16):
  - ssm_state: 64 heads × 128 × 128 × 2 bytes = 2 MB / layer
  - 62 layers → 124 MB / sequence
  - For batch_size=32: ~3.9 GB total state memory

Compared to standard KV cache (which grows with sequence length),
linear attention state is **fixed size** — a major advantage for
long-context inference.

All operations use standard PyTorch — no custom C++ operators.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import torch

logger = logging.getLogger(__name__)


@dataclass
class LinearAttentionState:
    """State for a single layer's linear attention."""

    ssm_state: torch.Tensor          # [batch, num_heads, head_dim, head_dim]
    conv_state: torch.Tensor | None  # [batch, num_heads, conv_width, head_dim] or None

    @property
    def batch_size(self) -> int:
        return self.ssm_state.shape[0]

    @property
    def num_heads(self) -> int:
        return self.ssm_state.shape[1]

    @property
    def head_dim(self) -> int:
        return self.ssm_state.shape[2]

    def reset(self, batch_indices: torch.Tensor | None = None) -> None:
        """Reset state to zero for specific batch entries or all."""
        if batch_indices is None:
            self.ssm_state.zero_()
            if self.conv_state is not None:
                self.conv_state.zero_()
        else:
            self.ssm_state[batch_indices] = 0
            if self.conv_state is not None:
                self.conv_state[batch_indices] = 0


class StateManager:
    """
    Manages linear attention states across all layers and batch slots.

    Responsibilities:
      1. Pre-allocate state tensors for all layers at startup.
      2. Provide per-layer state access during forward pass.
      3. Handle batch slot management (assign/release/reset).
      4. Support state save/restore for speculative decoding rollback.

    Usage::

        manager = StateManager(
            num_layers=62,
            num_heads=64,
            head_dim=128,
            max_batch_size=32,
            device=torch.device("cuda"),
        )

        # During model forward:
        for layer_idx in range(62):
            state = manager.get_state(layer_idx)
            output, new_state = attention(x, state.ssm_state)
            manager.update_state(layer_idx, new_state)

        # When a sequence finishes:
        manager.release_slots([seq_id])
    """

    def __init__(
        self,
        num_layers: int = 62,
        num_heads: int = 64,
        head_dim: int = 128,
        max_batch_size: int = 32,
        conv_width: int | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
    ):
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.max_batch_size = max_batch_size
        self.conv_width = conv_width
        self.device = device or torch.device("cpu")
        self.dtype = dtype

        # Pre-allocate all states
        self.states: list[LinearAttentionState] = []
        for _ in range(num_layers):
            ssm = torch.zeros(
                max_batch_size, num_heads, head_dim, head_dim,
                device=self.device, dtype=self.dtype,
            )
            conv = None
            if conv_width is not None:
                conv = torch.zeros(
                    max_batch_size, num_heads, conv_width, head_dim,
                    device=self.device, dtype=self.dtype,
                )
            self.states.append(LinearAttentionState(ssm_state=ssm, conv_state=conv))

        # Slot management
        self._free_slots: set[int] = set(range(max_batch_size))
        self._active_slots: dict[int, int] = {}  # seq_id → slot_idx

        # State snapshot for speculative decoding rollback
        self._snapshots: dict[int, list[torch.Tensor]] = {}

        total_bytes = num_layers * max_batch_size * num_heads * head_dim * head_dim * _dtype_size(dtype)
        if conv_width is not None:
            total_bytes += num_layers * max_batch_size * num_heads * conv_width * head_dim * _dtype_size(dtype)
        logger.info(
            "StateManager: %d layers × %d slots × %d heads × %d dim = %.1f MB",
            num_layers, max_batch_size, num_heads, head_dim, total_bytes / 1e6,
        )

    # ------------------------------------------------------------------
    # State access
    # ------------------------------------------------------------------

    def get_state(self, layer_idx: int) -> LinearAttentionState:
        """Get the state object for a specific layer."""
        return self.states[layer_idx]

    def get_ssm_state(self, layer_idx: int, batch_indices: torch.Tensor | None = None) -> torch.Tensor:
        """Get ssm_state for a layer, optionally indexed by batch slots."""
        state = self.states[layer_idx].ssm_state
        if batch_indices is not None:
            return state[batch_indices]
        return state

    def update_state(
        self, layer_idx: int, new_ssm_state: torch.Tensor, batch_indices: torch.Tensor | None = None,
    ) -> None:
        """Update ssm_state for a layer (in-place)."""
        if batch_indices is not None:
            self.states[layer_idx].ssm_state[batch_indices] = new_ssm_state
        else:
            self.states[layer_idx].ssm_state.copy_(new_ssm_state)

    # ------------------------------------------------------------------
    # Slot management
    # ------------------------------------------------------------------

    def allocate_slot(self, seq_id: int) -> int:
        """Allocate a batch slot for a new sequence."""
        if not self._free_slots:
            raise RuntimeError(
                f"No free state slots (max_batch_size={self.max_batch_size}). "
                "Increase max_batch_size or release completed sequences."
            )
        slot = self._free_slots.pop()
        self._active_slots[seq_id] = slot
        # Reset state for this slot
        for state in self.states:
            state.ssm_state[slot] = 0
            if state.conv_state is not None:
                state.conv_state[slot] = 0
        return slot

    def release_slot(self, seq_id: int) -> None:
        """Release a batch slot when a sequence finishes."""
        if seq_id in self._active_slots:
            slot = self._active_slots.pop(seq_id)
            self._free_slots.add(slot)
            # Clear snapshot if any
            self._snapshots.pop(seq_id, None)

    def release_slots(self, seq_ids: list[int]) -> None:
        """Release multiple batch slots."""
        for seq_id in seq_ids:
            self.release_slot(seq_id)

    def get_slot(self, seq_id: int) -> int:
        """Get the batch slot index for a sequence."""
        return self._active_slots[seq_id]

    @property
    def num_active(self) -> int:
        return len(self._active_slots)

    @property
    def num_free(self) -> int:
        return len(self._free_slots)

    # ------------------------------------------------------------------
    # Speculative decoding support: snapshot & rollback
    # ------------------------------------------------------------------

    def snapshot(self, seq_id: int) -> None:
        """
        Save a snapshot of the current state for a sequence.
        Used before speculative decoding to enable rollback.
        """
        slot = self._active_slots[seq_id]
        snapshots = []
        for state in self.states:
            snapshots.append(state.ssm_state[slot].clone())
        self._snapshots[seq_id] = snapshots

    def rollback(self, seq_id: int) -> None:
        """
        Restore state from the last snapshot for a sequence.
        Used when speculative tokens are rejected.
        """
        if seq_id not in self._snapshots:
            raise ValueError(f"No snapshot for seq_id={seq_id}")
        slot = self._active_slots[seq_id]
        for layer_idx, snap in enumerate(self._snapshots[seq_id]):
            self.states[layer_idx].ssm_state[slot].copy_(snap)
        del self._snapshots[seq_id]

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def reset_all(self) -> None:
        """Reset all states and slot assignments."""
        for state in self.states:
            state.reset()
        self._free_slots = set(range(self.max_batch_size))
        self._active_slots.clear()
        self._snapshots.clear()

    def memory_usage_bytes(self) -> int:
        """Return total memory usage of all state tensors."""
        total = 0
        for state in self.states:
            total += state.ssm_state.nelement() * state.ssm_state.element_size()
            if state.conv_state is not None:
                total += state.conv_state.nelement() * state.conv_state.element_size()
        return total


def _dtype_size(dtype: torch.dtype) -> int:
    """Return byte size of a torch dtype."""
    return torch.tensor(0, dtype=dtype).element_size()
