"""Tests for Feature 4: Linear Attention (GDN)."""

import torch

from vllm_axv.attention.linear_attention import (
    gated_delta_rule_recurrent_step,
    chunk_gated_delta_rule_forward,
    GatedDeltaNet,
)


class TestRecurrentStep:
    def test_output_shape(self):
        """Output shape should match input."""
        B, H, D = 2, 4, 32
        q = torch.randn(B, H, D)
        k = torch.randn(B, H, D)
        v = torch.randn(B, H, D)
        beta = torch.rand(B, H, 1)
        state = torch.zeros(B, H, D, D)

        output, new_state = gated_delta_rule_recurrent_step(q, k, v, beta, state)
        assert output.shape == (B, H, D)
        assert new_state.shape == (B, H, D, D)

    def test_state_update(self):
        """State should change after processing a token."""
        B, H, D = 1, 2, 16
        q = torch.randn(B, H, D)
        k = torch.randn(B, H, D)
        v = torch.randn(B, H, D)
        beta = torch.ones(B, H, 1) * 0.5
        state = torch.zeros(B, H, D, D)

        _, new_state = gated_delta_rule_recurrent_step(q, k, v, beta, state)
        assert not torch.allclose(new_state, state), "State should be updated"

    def test_zero_beta_preserves_state(self):
        """With beta=0, state should not change."""
        B, H, D = 1, 2, 16
        q = torch.randn(B, H, D)
        k = torch.randn(B, H, D)
        v = torch.randn(B, H, D)
        beta = torch.zeros(B, H, 1)
        state = torch.randn(B, H, D, D)

        _, new_state = gated_delta_rule_recurrent_step(q, k, v, beta, state)
        assert torch.allclose(new_state, state, atol=1e-6)


class TestChunkForward:
    def test_output_shape(self):
        """Chunk forward output shape should match input seq_len."""
        B, H, L, D = 1, 4, 128, 32
        q = torch.randn(B, H, L, D)
        k = torch.randn(B, H, L, D)
        v = torch.randn(B, H, L, D)
        beta = torch.rand(B, H, L, 1)

        output, state = chunk_gated_delta_rule_forward(q, k, v, beta, chunk_size=32)
        assert output.shape == (B, H, L, D)
        assert state.shape == (B, H, D, D)

    def test_non_divisible_length(self):
        """Should handle seq_len not divisible by chunk_size."""
        B, H, L, D = 1, 2, 50, 16
        q = torch.randn(B, H, L, D)
        k = torch.randn(B, H, L, D)
        v = torch.randn(B, H, L, D)
        beta = torch.rand(B, H, L, 1)

        output, state = chunk_gated_delta_rule_forward(q, k, v, beta, chunk_size=32)
        assert output.shape == (B, H, L, D)

    def test_initial_state(self):
        """Should accept initial state."""
        B, H, L, D = 1, 2, 32, 16
        q = torch.randn(B, H, L, D)
        k = torch.randn(B, H, L, D)
        v = torch.randn(B, H, L, D)
        beta = torch.rand(B, H, L, 1)
        init_state = torch.randn(B, H, D, D)

        output, state = chunk_gated_delta_rule_forward(
            q, k, v, beta, initial_state=init_state, chunk_size=32
        )
        assert output.shape == (B, H, L, D)


class TestGatedDeltaNet:
    def test_module_forward(self):
        """GatedDeltaNet module should produce correct output shape."""
        gdn = GatedDeltaNet(
            hidden_dim=64, num_q_heads=4, num_kv_heads=2,
            head_dim=16, chunk_size=8, dtype=torch.float32,
        )
        x = torch.randn(2, 10, 64)
        output, state = gdn(x, is_prefill=True)
        assert output.shape == (2, 10, 64)
        assert state.shape == (2, 4, 16, 16)

    def test_decode_mode(self):
        """Decode mode (single token) should work."""
        gdn = GatedDeltaNet(
            hidden_dim=64, num_q_heads=4, num_kv_heads=2,
            head_dim=16, dtype=torch.float32,
        )
        # First do a prefill
        x = torch.randn(1, 5, 64)
        _, state = gdn(x, is_prefill=True)

        # Then decode
        x_decode = torch.randn(1, 1, 64)
        output, new_state = gdn(x_decode, state=state, is_prefill=False)
        assert output.shape == (1, 1, 64)

    def test_2d_input(self):
        """Should handle 2D input [num_tokens, hidden_dim]."""
        gdn = GatedDeltaNet(
            hidden_dim=64, num_q_heads=4, num_kv_heads=2,
            head_dim=16, dtype=torch.float32,
        )
        x = torch.randn(10, 64)
        output, state = gdn(x, is_prefill=True)
        assert output.shape == (10, 64)
