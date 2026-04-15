"""Tests for Feature 5: QK Norm with TP Awareness."""

import torch

from vllm_axv.ops.layernorm import RMSNorm, FusedAddRMSNorm, RMSNormTP, MiniMaxRMSNormTP


class TestRMSNorm:
    def test_basic_shape(self):
        """Output shape should match input."""
        norm = RMSNorm(128)
        x = torch.randn(4, 128)
        y = norm(x)
        assert y.shape == (4, 128)

    def test_normalization_scale(self):
        """RMSNorm should normalize the RMS to approximately 1."""
        norm = RMSNorm(256)
        x = torch.randn(8, 256) * 10
        y = norm(x)
        rms = y.float().pow(2).mean(dim=-1).sqrt()
        # With weight=1, RMS should be close to 1
        assert torch.allclose(rms, torch.ones_like(rms), atol=0.1)

    def test_dtype_preservation(self):
        """Output dtype should match input dtype."""
        norm = RMSNorm(64, dtype=torch.bfloat16)
        x = torch.randn(4, 64, dtype=torch.bfloat16)
        y = norm(x)
        assert y.dtype == torch.bfloat16


class TestFusedAddRMSNorm:
    def test_residual_update(self):
        """Residual should be updated to x + residual."""
        norm = FusedAddRMSNorm(64)
        x = torch.randn(4, 64)
        residual = torch.randn(4, 64)
        expected_residual = x + residual
        output, new_residual = norm(x, residual)
        assert torch.allclose(new_residual, expected_residual, atol=1e-5)
        assert output.shape == (4, 64)


class TestRMSNormTP:
    def test_single_rank(self):
        """TP=1 should behave like standard RMSNorm."""
        norm_std = RMSNorm(128)
        norm_tp = RMSNormTP(128, tp_world_size=1)

        # Copy weights
        norm_tp.weight.data.copy_(norm_std.weight.data)

        x = torch.randn(4, 128)
        y_std = norm_std(x)
        y_tp = norm_tp(x)
        assert torch.allclose(y_std, y_tp, atol=1e-5)


class TestMiniMaxRMSNormTP:
    def test_weight_sharding(self):
        """Weight loader should select the correct shard."""
        norm = MiniMaxRMSNormTP(
            hidden_size=1024,
            weight_shard_world_size=8,
            weight_shard_rank=2,
        )
        full_weight = torch.arange(1024, dtype=torch.float32)
        norm.weight_loader(norm.weight, full_weight)
        expected = full_weight[256:384]  # rank 2, shard_size=128
        assert torch.equal(norm.weight.data, expected)

    def test_forward_shape(self):
        """Output shape should match input."""
        norm = MiniMaxRMSNormTP(hidden_size=1024, weight_shard_world_size=8, weight_shard_rank=0)
        x = torch.randn(4, 128)  # 128 = 1024 / 8
        y = norm(x)
        assert y.shape == (4, 128)
