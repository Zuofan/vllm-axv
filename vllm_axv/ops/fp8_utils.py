"""
Feature 7: FP8 Weight Loading

Provides block-wise FP8 dequantization to BF16 using only standard
PyTorch tensor operations.  No custom C++ kernels required.

MiniMax-M2.5 ships weights in ``float8_e4m3fn`` with 128x128 block-wise
quantization.  Each block has an independent scale stored in
``weight_scale_inv``.

On H100, FP8 can be used natively. On a new NPU that does not support
FP8, this module dequantizes to BF16 at model-load time.
"""

from __future__ import annotations

import glob
import logging
from pathlib import Path

import torch

logger = logging.getLogger(__name__)


def dequantize_fp8_block_weight(
    fp8_weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    block_size: tuple[int, int] = (128, 128),
    output_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """
    Dequantize a block-wise FP8 weight tensor to *output_dtype*.

    Args:
        fp8_weight:       FP8 weight tensor of shape ``[N, K]``.
        weight_scale_inv: Per-block inverse scales, shape ``[ceil(N/bn), ceil(K/bk)]``.
        block_size:       ``(block_n, block_k)`` — the quantization block dimensions.
        output_dtype:     Target dtype (default ``bfloat16``).

    Returns:
        Dequantized weight tensor of shape ``[N, K]`` in *output_dtype*.
    """
    block_n, block_k = block_size
    n, k = fp8_weight.shape
    n_tiles = (n + block_n - 1) // block_n
    k_tiles = (k + block_k - 1) // block_k

    if tuple(weight_scale_inv.shape) != (n_tiles, k_tiles):
        raise ValueError(
            f"Expected scale shape ({n_tiles}, {k_tiles}), "
            f"got {tuple(weight_scale_inv.shape)}"
        )

    # Expand per-block scales to per-element scales
    expanded_scale = (
        weight_scale_inv
        .repeat_interleave(block_n, dim=0)
        .repeat_interleave(block_k, dim=1)
    )
    # Trim to actual weight dimensions (last blocks may be partial)
    expanded_scale = expanded_scale[:n, :k].to(dtype=output_dtype)

    return fp8_weight.to(dtype=output_dtype) * expanded_scale


def should_dequantize_fp8(device_supports_fp8: bool = False) -> bool:
    """
    Determine whether FP8 weights should be dequantized at load time.

    On H100 (native FP8 support), dequantization is unnecessary.
    On a new NPU without FP8 hardware, dequantize to BF16.
    """
    return not device_supports_fp8


class FP8WeightProcessor:
    """
    Stateful processor that pairs FP8 weight tensors with their
    corresponding scale tensors during streaming weight loading.
    """

    def __init__(
        self,
        block_size: tuple[int, int] = (128, 128),
        output_dtype: torch.dtype = torch.bfloat16,
        device_supports_fp8: bool = False,
    ):
        self.block_size = block_size
        self.output_dtype = output_dtype
        self.needs_dequant = should_dequantize_fp8(device_supports_fp8)

        # Pending unpaired tensors
        self._pending_fp8: dict[str, torch.Tensor] = {}
        self._pending_scale: dict[str, torch.Tensor] = {}

    def process_tensor(self, name: str, tensor: torch.Tensor) -> tuple[str, torch.Tensor] | None:
        """
        Process a single weight tensor from a checkpoint shard.

        Returns ``(weight_name, dequantized_weight)`` when a matching
        FP8/scale pair is found, or ``(name, tensor)`` for non-FP8 tensors.
        Returns ``None`` when the tensor is buffered awaiting its pair.
        """
        if not self.needs_dequant:
            return (name, tensor)

        # Scale tensor
        if name.endswith(".weight_scale_inv"):
            base_name = name[: -len("_scale_inv")]
            if base_name in self._pending_fp8:
                fp8_w = self._pending_fp8.pop(base_name)
                bf16_w = dequantize_fp8_block_weight(
                    fp8_w, tensor, self.block_size, self.output_dtype
                )
                logger.debug("Dequantized FP8 → %s: %s", self.output_dtype, base_name)
                return (base_name, bf16_w)
            self._pending_scale[name] = tensor
            return None

        # FP8 weight tensor
        is_fp8 = tensor.dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
        if is_fp8:
            scale_name = f"{name}_scale_inv"
            if scale_name in self._pending_scale:
                scale = self._pending_scale.pop(scale_name)
                bf16_w = dequantize_fp8_block_weight(
                    tensor, scale, self.block_size, self.output_dtype
                )
                logger.debug("Dequantized FP8 → %s: %s", self.output_dtype, name)
                return (name, bf16_w)
            self._pending_fp8[name] = tensor
            return None

        # Regular (non-FP8) tensor — pass through unchanged
        return (name, tensor)

    def finalize(self) -> None:
        """Assert that all FP8 weight/scale pairs have been matched."""
        if self._pending_fp8:
            raise RuntimeError(
                f"Unmatched FP8 weights (missing scales): {list(self._pending_fp8.keys())}"
            )
        if self._pending_scale:
            raise RuntimeError(
                f"Unmatched scales (missing FP8 weights): {list(self._pending_scale.keys())}"
            )


def load_safetensors_with_fp8(
    checkpoint_dir: str | Path,
    device_supports_fp8: bool = False,
    output_dtype: torch.dtype = torch.bfloat16,
    block_size: tuple[int, int] = (128, 128),
):
    """
    Generator that yields ``(name, tensor)`` pairs from a safetensors
    checkpoint directory, transparently dequantizing FP8 weights.

    Usage::

        for name, weight in load_safetensors_with_fp8("/path/to/model"):
            set_weight(model, name, weight)
    """
    from safetensors import safe_open

    processor = FP8WeightProcessor(
        block_size=block_size,
        output_dtype=output_dtype,
        device_supports_fp8=device_supports_fp8,
    )

    shard_files = sorted(glob.glob(str(Path(checkpoint_dir) / "*.safetensors")))
    if not shard_files:
        raise FileNotFoundError(f"No safetensors files found in {checkpoint_dir}")

    for shard_path in shard_files:
        with safe_open(shard_path, framework="pt", device="cpu") as f:
            for name in f.keys():
                tensor = f.get_tensor(name)
                result = processor.process_tensor(name, tensor)
                if result is not None:
                    yield result

    processor.finalize()
