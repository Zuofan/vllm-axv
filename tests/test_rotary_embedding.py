"""Tests for Feature 9: RoPE (Partial Dimension)."""

import torch

from vllm_axv.ops.rotary_embedding import RotaryEmbedding, _rotate_half


class TestRotaryEmbedding:
    def test_output_shape(self):
        """Output shapes should match input."""
        rope = RotaryEmbedding(head_dim=128, rotary_dim=64, max_position_embeddings=1000)
        N, Hq, Hkv, D = 8, 4, 2, 128
        q = torch.randn(N, Hq, D)
        k = torch.randn(N, Hkv, D)
        pos = torch.arange(N)
        q_out, k_out = rope(q, k, pos)
        assert q_out.shape == (N, Hq, D)
        assert k_out.shape == (N, Hkv, D)

    def test_partial_rotation(self):
        """Only first rotary_dim dimensions should be modified."""
        rope = RotaryEmbedding(head_dim=128, rotary_dim=64, max_position_embeddings=100)
        N, H, D = 4, 2, 128
        q = torch.randn(N, H, D)
        k = torch.randn(N, H, D)
        pos = torch.arange(N)
        q_out, k_out = rope(q, k, pos)

        # Last 64 dims should be unchanged
        assert torch.equal(q_out[..., 64:], q[..., 64:])
        assert torch.equal(k_out[..., 64:], k[..., 64:])

        # First 64 dims should be different (unless position=0 with specific init)
        # At non-zero positions, rotation should change values
        assert not torch.equal(q_out[1:, :, :64], q[1:, :, :64])

    def test_position_zero(self):
        """At position 0, cos=1 and sin=0, so output ≈ input for rotated dims."""
        rope = RotaryEmbedding(head_dim=64, rotary_dim=64, max_position_embeddings=100)
        q = torch.randn(1, 2, 64)
        k = torch.randn(1, 2, 64)
        pos = torch.zeros(1, dtype=torch.long)
        q_out, k_out = rope(q, k, pos)
        # At position 0: cos=1, sin=0 → rotation is identity
        assert torch.allclose(q_out, q, atol=1e-5)
        assert torch.allclose(k_out, k, atol=1e-5)

    def test_full_rotation(self):
        """When rotary_dim == head_dim, all dimensions should be rotated."""
        rope = RotaryEmbedding(head_dim=64, rotary_dim=64, max_position_embeddings=100)
        q = torch.randn(4, 2, 64)
        k = torch.randn(4, 2, 64)
        pos = torch.arange(4)
        q_out, k_out = rope(q, k, pos)
        assert q_out.shape == (4, 2, 64)


class TestRotateHalf:
    def test_rotate_half(self):
        """_rotate_half should swap halves with negation."""
        x = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
        rotated = _rotate_half(x)
        expected = torch.tensor([[-3.0, -4.0, 1.0, 2.0]])
        assert torch.equal(rotated, expected)
