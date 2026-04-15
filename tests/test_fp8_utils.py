"""Tests for Feature 7: FP8 Weight Loading."""

import torch
import pytest

from vllm_axv.ops.fp8_utils import (
    dequantize_fp8_block_weight,
    FP8WeightProcessor,
    should_dequantize_fp8,
)


class TestDequantizeFP8:
    def test_basic_dequant(self):
        """FP8 dequantization with identity scale should preserve values."""
        N, K = 256, 256
        block_n, block_k = 128, 128
        # Simulate an FP8 weight (using BF16 as proxy since FP8 may not be available)
        weight = torch.randn(N, K, dtype=torch.bfloat16)
        scale = torch.ones(N // block_n, K // block_k)
        result = dequantize_fp8_block_weight(weight, scale, (block_n, block_k))
        assert result.shape == (N, K)
        assert result.dtype == torch.bfloat16
        assert torch.allclose(result, weight, atol=1e-3)

    def test_scale_application(self):
        """Scale should multiply the weight correctly."""
        N, K = 128, 128
        weight = torch.ones(N, K, dtype=torch.bfloat16)
        scale = torch.full((1, 1), 2.0)
        result = dequantize_fp8_block_weight(weight, scale, (128, 128))
        assert torch.allclose(result, torch.full_like(result, 2.0), atol=1e-3)

    def test_multi_block(self):
        """Multiple blocks should each get their own scale."""
        N, K = 256, 256
        weight = torch.ones(N, K, dtype=torch.bfloat16)
        scale = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        result = dequantize_fp8_block_weight(weight, scale, (128, 128))
        assert result[:128, :128].mean().item() == pytest.approx(1.0, abs=0.01)
        assert result[:128, 128:].mean().item() == pytest.approx(2.0, abs=0.01)
        assert result[128:, :128].mean().item() == pytest.approx(3.0, abs=0.01)
        assert result[128:, 128:].mean().item() == pytest.approx(4.0, abs=0.01)

    def test_wrong_scale_shape_raises(self):
        """Mismatched scale shape should raise ValueError."""
        weight = torch.randn(256, 256, dtype=torch.bfloat16)
        scale = torch.ones(1, 1)  # Wrong shape
        with pytest.raises(ValueError, match="Expected scale shape"):
            dequantize_fp8_block_weight(weight, scale, (128, 128))

    def test_output_dtype(self):
        """Output should respect the requested dtype."""
        weight = torch.randn(128, 128, dtype=torch.bfloat16)
        scale = torch.ones(1, 1)
        result = dequantize_fp8_block_weight(weight, scale, (128, 128), output_dtype=torch.float32)
        assert result.dtype == torch.float32


class TestFP8WeightProcessor:
    def test_passthrough_non_fp8(self):
        """Non-FP8 tensors should pass through unchanged."""
        proc = FP8WeightProcessor(device_supports_fp8=True)
        t = torch.randn(10, 10)
        result = proc.process_tensor("model.weight", t)
        assert result is not None
        name, tensor = result
        assert name == "model.weight"
        assert torch.equal(tensor, t)

    def test_should_dequantize(self):
        """should_dequantize_fp8 returns correct value."""
        assert should_dequantize_fp8(device_supports_fp8=False) is True
        assert should_dequantize_fp8(device_supports_fp8=True) is False
