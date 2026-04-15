"""
Feature 2: Tensor Parallelism Basics — Communicator

Provides collective communication primitives (all_reduce, all_gather,
reduce_scatter) using only ``torch.distributed``.  No custom C++ operators
or hardware-specific communication libraries are required.

For a real NPU port, replace the ``nccl`` backend string with your
hardware's backend (e.g. ``hccl``).
"""

from __future__ import annotations

import torch
import torch.distributed as dist


class AXVCommunicator:
    """
    Pure-PyTorch device communicator for tensor-parallel inference.

    Wraps ``torch.distributed`` collective operations.  Compatible with
    any backend that PyTorch supports (NCCL, Gloo, HCCL, etc.).
    """

    def __init__(
        self,
        group: dist.ProcessGroup | None = None,
        device: torch.device | None = None,
    ) -> None:
        self.group = group
        self.device = device or torch.device("cuda")

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def world_size(self) -> int:
        if self.group is None:
            return dist.get_world_size() if dist.is_initialized() else 1
        return dist.get_world_size(group=self.group)

    @property
    def rank(self) -> int:
        if self.group is None:
            return dist.get_rank() if dist.is_initialized() else 0
        return dist.get_rank(group=self.group)

    # ------------------------------------------------------------------
    # Collective operations
    # ------------------------------------------------------------------

    def all_reduce(self, tensor: torch.Tensor) -> torch.Tensor:
        """In-place sum all-reduce across the group."""
        if self.world_size <= 1:
            return tensor
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM, group=self.group)
        return tensor

    def all_gather(self, tensor: torch.Tensor, dim: int = 0) -> torch.Tensor:
        """Gather tensors from all ranks and concatenate along *dim*."""
        if self.world_size <= 1:
            return tensor
        gather_list = [torch.empty_like(tensor) for _ in range(self.world_size)]
        dist.all_gather(gather_list, tensor, group=self.group)
        return torch.cat(gather_list, dim=dim)

    def reduce_scatter(self, tensor: torch.Tensor, dim: int = 0) -> torch.Tensor:
        """Reduce-scatter: sum-reduce then scatter along *dim*."""
        if self.world_size <= 1:
            return tensor
        assert tensor.shape[dim] % self.world_size == 0, (
            f"Tensor dim {dim} size {tensor.shape[dim]} not divisible by world_size {self.world_size}"
        )
        chunk_size = tensor.shape[dim] // self.world_size
        output_shape = list(tensor.shape)
        output_shape[dim] = chunk_size
        output = torch.empty(output_shape, dtype=tensor.dtype, device=tensor.device)
        dist.reduce_scatter_tensor(output, tensor, op=dist.ReduceOp.SUM, group=self.group)
        return output

    def broadcast(self, tensor: torch.Tensor, src: int = 0) -> torch.Tensor:
        """Broadcast *tensor* from rank *src* to all ranks."""
        if self.world_size <= 1:
            return tensor
        dist.broadcast(tensor, src=src, group=self.group)
        return tensor

    def barrier(self) -> None:
        """Synchronize all processes in the group."""
        if self.world_size <= 1:
            return
        dist.barrier(group=self.group)


# ---------------------------------------------------------------------------
# Convenience functions (mirror vLLM's distributed helpers)
# ---------------------------------------------------------------------------

_TP_GROUP: AXVCommunicator | None = None


def init_tp_group(tp_size: int, rank: int, backend: str = "nccl") -> AXVCommunicator:
    """
    Initialize the tensor-parallel process group.

    Call this once during worker startup.  For a real NPU, change
    *backend* to your communication library name (e.g. ``"hccl"``).
    """
    global _TP_GROUP
    if not dist.is_initialized():
        dist.init_process_group(backend=backend, world_size=tp_size, rank=rank)
    group = dist.group.WORLD
    _TP_GROUP = AXVCommunicator(group=group)
    return _TP_GROUP


def get_tp_group() -> AXVCommunicator:
    """Return the current TP communicator (must call ``init_tp_group`` first)."""
    if _TP_GROUP is None:
        # Return a dummy single-rank communicator for non-distributed usage
        return AXVCommunicator()
    return _TP_GROUP


def tensor_model_parallel_all_reduce(tensor: torch.Tensor) -> torch.Tensor:
    """All-reduce *tensor* across the TP group."""
    return get_tp_group().all_reduce(tensor)


def tensor_model_parallel_all_gather(tensor: torch.Tensor, dim: int = 0) -> torch.Tensor:
    """All-gather *tensor* across the TP group."""
    return get_tp_group().all_gather(tensor, dim=dim)


def get_tensor_model_parallel_world_size() -> int:
    """Return the TP world size."""
    return get_tp_group().world_size


def get_tensor_model_parallel_rank() -> int:
    """Return this process's rank within the TP group."""
    return get_tp_group().rank
