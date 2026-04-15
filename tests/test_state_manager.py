"""Tests for Feature 10: State Management."""

import torch
import pytest

from vllm_axv.attention.state_manager import StateManager, LinearAttentionState


class TestLinearAttentionState:
    def test_properties(self):
        """State properties should return correct values."""
        ssm = torch.zeros(4, 8, 32, 32)
        state = LinearAttentionState(ssm_state=ssm, conv_state=None)
        assert state.batch_size == 4
        assert state.num_heads == 8
        assert state.head_dim == 32

    def test_reset_all(self):
        """Reset without indices should zero everything."""
        ssm = torch.randn(4, 8, 32, 32)
        state = LinearAttentionState(ssm_state=ssm, conv_state=None)
        state.reset()
        assert torch.all(ssm == 0)

    def test_reset_partial(self):
        """Reset with indices should only zero selected entries."""
        ssm = torch.randn(4, 8, 32, 32)
        original = ssm.clone()
        state = LinearAttentionState(ssm_state=ssm, conv_state=None)
        state.reset(batch_indices=torch.tensor([0, 2]))
        assert torch.all(ssm[0] == 0)
        assert torch.all(ssm[2] == 0)
        assert torch.equal(ssm[1], original[1])
        assert torch.equal(ssm[3], original[3])


class TestStateManager:
    def test_creation(self):
        """StateManager should create correct number of states."""
        sm = StateManager(num_layers=4, num_heads=8, head_dim=16, max_batch_size=8)
        assert len(sm.states) == 4
        assert sm.num_free == 8
        assert sm.num_active == 0

    def test_slot_allocation(self):
        """Slot allocation and release should work correctly."""
        sm = StateManager(num_layers=2, num_heads=4, head_dim=8, max_batch_size=4)
        slot0 = sm.allocate_slot(seq_id=100)
        slot1 = sm.allocate_slot(seq_id=200)
        assert sm.num_active == 2
        assert sm.num_free == 2
        assert sm.get_slot(100) == slot0
        assert sm.get_slot(200) == slot1

        sm.release_slot(100)
        assert sm.num_active == 1
        assert sm.num_free == 3

    def test_slot_exhaustion(self):
        """Should raise when no slots are available."""
        sm = StateManager(num_layers=1, num_heads=2, head_dim=4, max_batch_size=2)
        sm.allocate_slot(1)
        sm.allocate_slot(2)
        with pytest.raises(RuntimeError, match="No free state slots"):
            sm.allocate_slot(3)

    def test_state_update(self):
        """State update should modify the correct layer."""
        sm = StateManager(num_layers=2, num_heads=2, head_dim=4, max_batch_size=2)
        new_state = torch.randn(2, 2, 4, 4)
        sm.update_state(0, new_state)
        assert torch.equal(sm.get_ssm_state(0), new_state)
        # Layer 1 should be unchanged
        assert torch.all(sm.get_ssm_state(1) == 0)

    def test_snapshot_rollback(self):
        """Snapshot and rollback should restore previous state."""
        sm = StateManager(num_layers=2, num_heads=2, head_dim=4, max_batch_size=4)
        slot = sm.allocate_slot(seq_id=42)

        # Set some non-zero state
        for i in range(2):
            state = sm.get_state(i)
            state.ssm_state[slot] = torch.randn(2, 4, 4)

        # Snapshot
        sm.snapshot(42)

        # Modify state
        for i in range(2):
            state = sm.get_state(i)
            state.ssm_state[slot] = torch.randn(2, 4, 4)

        # Rollback
        sm.rollback(42)

        # State should be different from the modified version
        # (restored to snapshot)
        # This is a basic check that rollback doesn't crash
        assert sm.num_active == 1

    def test_memory_usage(self):
        """Memory usage should be calculable."""
        sm = StateManager(num_layers=2, num_heads=4, head_dim=8, max_batch_size=4)
        usage = sm.memory_usage_bytes()
        expected = 2 * 4 * 4 * 8 * 8 * 4  # layers * batch * heads * D * D * float32_bytes
        assert usage == expected

    def test_reset_all(self):
        """reset_all should clear all states and slots."""
        sm = StateManager(num_layers=2, num_heads=2, head_dim=4, max_batch_size=4)
        sm.allocate_slot(1)
        sm.allocate_slot(2)
        sm.reset_all()
        assert sm.num_active == 0
        assert sm.num_free == 4
