"""Tests for Feature 3: MoE Forward."""

import torch
import torch.nn as nn

from vllm_axv.ops.moe import moe_forward_sorted, MoELayer


class TestMoEForwardSorted:
    def test_output_shape(self):
        """Output shape should match input."""
        N, D, E, inter, K = 8, 64, 16, 128, 4
        hidden = torch.randn(N, D)
        weights = torch.rand(N, K)
        ids = torch.randint(0, E, (N, K))
        gate_w = torch.randn(E, inter, D)
        up_w = torch.randn(E, inter, D)
        down_w = torch.randn(E, D, inter)

        output = moe_forward_sorted(hidden, weights, ids, gate_w, up_w, down_w, E)
        assert output.shape == (N, D)

    def test_zero_weight(self):
        """Zero routing weights should produce zero output."""
        N, D, E, inter, K = 4, 32, 8, 64, 2
        hidden = torch.randn(N, D)
        weights = torch.zeros(N, K)
        ids = torch.randint(0, E, (N, K))
        gate_w = torch.randn(E, inter, D)
        up_w = torch.randn(E, inter, D)
        down_w = torch.randn(E, D, inter)

        output = moe_forward_sorted(hidden, weights, ids, gate_w, up_w, down_w, E)
        assert torch.allclose(output, torch.zeros_like(output), atol=1e-6)

    def test_single_expert(self):
        """With K=1, output should be weighted expert output."""
        N, D, E, inter = 4, 32, 8, 64
        hidden = torch.randn(N, D)
        weights = torch.ones(N, 1)
        ids = torch.zeros(N, 1, dtype=torch.long)
        gate_w = torch.randn(E, inter, D)
        up_w = torch.randn(E, inter, D)
        down_w = torch.randn(E, D, inter)

        output = moe_forward_sorted(hidden, weights, ids, gate_w, up_w, down_w, E)
        assert output.shape == (N, D)
        assert not torch.all(output == 0)


class TestMoELayer:
    def test_forward_shape(self):
        """MoELayer should produce correct output shape."""
        layer = MoELayer(
            hidden_dim=64, intermediate_dim=128, num_experts=16,
            top_k=4, num_expert_group=4, topk_group=2,
            dtype=torch.float32,
        )
        x = torch.randn(8, 64)
        output = layer(x)
        assert output.shape == (8, 64)

    def test_deterministic(self):
        """Same input should produce same output."""
        torch.manual_seed(42)
        layer = MoELayer(
            hidden_dim=32, intermediate_dim=64, num_experts=8,
            top_k=2, num_expert_group=2, topk_group=2,
            dtype=torch.float32,
        )
        # Initialize weights with small values to avoid NaN
        nn.init.normal_(layer.gate_proj_weight, std=0.01)
        nn.init.normal_(layer.up_proj_weight, std=0.01)
        nn.init.normal_(layer.down_proj_weight, std=0.01)
        nn.init.normal_(layer.gate.weight, std=0.01)
        x = torch.randn(4, 32)
        y1 = layer(x)
        y2 = layer(x)
        assert torch.allclose(y1, y2, atol=1e-5), f"Outputs differ: max diff={torch.abs(y1-y2).max()}"
