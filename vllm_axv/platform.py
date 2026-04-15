"""
Feature 1: Platform Registration & Device Management

Registers the AXV platform with vLLM's plugin system.
This module provides device initialization, memory management, and stream control
using only standard PyTorch APIs.

Usage:
    Registered automatically via entry_points when installed:
        pip install -e .
    Then vLLM discovers the platform via:
        "vllm.platform_plugins": ["axv = vllm_axv:register"]
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    pass

# ---------------------------------------------------------------------------
# Attempt to import vLLM Platform base class. If vLLM is not installed,
# provide a lightweight stub so the rest of the code is still importable
# and testable in isolation.
# ---------------------------------------------------------------------------
try:
    from vllm.platforms import Platform, PlatformEnum

    _HAS_VLLM = True
except ImportError:
    _HAS_VLLM = False

    class PlatformEnum:  # type: ignore[no-redef]
        OOT = "OOT"
        CUDA = "CUDA"

    class Platform:  # type: ignore[no-redef]
        """Minimal stub when vLLM is not installed."""

        _enum = PlatformEnum.OOT
        device_name: str = ""
        device_type: str = ""
        device_control_env_var: str = ""
        dispatch_key: str = ""

        @classmethod
        def set_device(cls, device: torch.device) -> None:
            pass

        @classmethod
        def get_device_name(cls, device_id: int = 0) -> str:
            return ""

        @classmethod
        def inference_mode(cls):
            return torch.inference_mode()

        @classmethod
        def is_pin_memory_available(cls) -> bool:
            return False


class AXVPlatform(Platform):
    """
    AXV Platform: a pure-PyTorch vLLM plugin for new NPU hardware.

    For the MVP (running on CUDA/H100 as a reference), this delegates to
    standard PyTorch CUDA APIs. To port to a real new NPU, replace the
    ``torch.cuda.*`` calls with your NPU-specific torch extension calls
    (e.g. ``torch.my_npu.*``).
    """

    _enum = PlatformEnum.OOT
    device_name: str = "cuda"
    device_type: str = "cuda"
    ray_device_key: str = "GPU"
    device_control_env_var: str = "CUDA_VISIBLE_DEVICES"
    dispatch_key: str = "CUDA"

    # ------------------------------------------------------------------
    # Device lifecycle
    # ------------------------------------------------------------------

    @classmethod
    def set_device(cls, device: torch.device) -> None:
        """Set the current device."""
        torch.cuda.set_device(device)

    @classmethod
    def get_device_name(cls, device_id: int = 0) -> str:
        """Return the human-readable device name."""
        return torch.cuda.get_device_name(device_id)

    @classmethod
    def get_device_uuid(cls, device_id: int = 0) -> str:
        """Return a unique identifier for the device."""
        props = torch.cuda.get_device_properties(device_id)
        return f"AXV-{props.name}-{device_id}"

    @classmethod
    def get_device_total_memory(cls, device_id: int = 0) -> int:
        """Return total device memory in bytes."""
        return torch.cuda.get_device_properties(device_id).total_mem

    # ------------------------------------------------------------------
    # Memory management
    # ------------------------------------------------------------------

    @classmethod
    def get_current_memory_usage(cls, device: torch.device | None = None) -> float:
        """Return current memory usage in bytes."""
        if device is not None:
            torch.cuda.set_device(device)
        return float(torch.cuda.memory_allocated())

    @classmethod
    def empty_cache(cls) -> None:
        """Release all unoccupied cached memory."""
        torch.cuda.empty_cache()

    @classmethod
    def is_pin_memory_available(cls) -> bool:
        return True

    # ------------------------------------------------------------------
    # Execution context
    # ------------------------------------------------------------------

    @classmethod
    def inference_mode(cls):
        """Return a context manager that disables gradient computation."""
        return torch.inference_mode()

    @classmethod
    def synchronize(cls) -> None:
        """Wait for all streams to complete on the current device."""
        torch.cuda.synchronize()

    # ------------------------------------------------------------------
    # Stream management
    # ------------------------------------------------------------------

    @classmethod
    def create_stream(cls) -> torch.cuda.Stream:
        """Create a new computation stream."""
        return torch.cuda.Stream()

    @classmethod
    def current_stream(cls) -> torch.cuda.Stream:
        """Return the current stream."""
        return torch.cuda.current_stream()

    # ------------------------------------------------------------------
    # Configuration hooks (called by vLLM during startup)
    # ------------------------------------------------------------------

    @classmethod
    def check_and_update_config(cls, vllm_config: Any) -> None:
        """
        Validate and adjust vLLM configuration for this platform.

        Override this to enforce platform-specific constraints such as
        maximum TP size, supported quantization methods, dtype defaults, etc.
        """
        pass

    @classmethod
    def get_device_communicator_cls(cls) -> str:
        """Return the fully-qualified class name of the communicator."""
        return "vllm_axv.communicator.AXVCommunicator"

    @classmethod
    def get_attn_backend_cls(
        cls,
        head_size: int = 0,
        dtype: torch.dtype = torch.bfloat16,
        kv_cache_dtype: str | None = None,
        block_size: int = 16,
        is_attention_free: bool = False,
        use_mla: bool = False,
    ) -> str:
        """Return the attention backend class path."""
        return "vllm_axv.attention.backend.AXVAttentionBackend"

    @classmethod
    def get_device_capability(cls, device_id: int = 0) -> tuple[int, int]:
        """Return compute capability (major, minor)."""
        props = torch.cuda.get_device_properties(device_id)
        return (props.major, props.minor)

    @classmethod
    def manual_seed_all(cls, seed: int) -> None:
        """Seed all devices for reproducibility."""
        torch.cuda.manual_seed_all(seed)
