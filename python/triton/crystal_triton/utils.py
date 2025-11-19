"""Utility helpers for the Triton primitive reimplementation."""

from __future__ import annotations

import math
from typing import Callable, Optional

import torch
import triton


def ensure_cuda_tensor(tensor: torch.Tensor, name: str) -> torch.Tensor:
    """Validate that a tensor is CUDA resident and contiguous."""
    if tensor is None:
        raise ValueError(f"{name} must be a torch.Tensor")
    if not tensor.is_cuda:
        raise ValueError(f"{name} must live on a CUDA device")
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()
    return tensor


def ceil_div(n: int, d: int) -> int:
    return (n + d - 1) // d


def tile_size(block_threads: int, items_per_thread: int) -> int:
    if block_threads <= 0 or items_per_thread <= 0:
        raise ValueError("BLOCK_THREADS and ITEMS_PER_THREAD must be positive")
    return block_threads * items_per_thread


def build_grid(num_items: int, blk_threads: int, items_per_thread: int) -> Callable:
    t_size = tile_size(blk_threads, items_per_thread)

    def grid(meta):
        return (triton.cdiv(num_items, t_size),)

    return grid


def allocate_flags(num_items: int, value: int, device: torch.device) -> torch.Tensor:
    return torch.full((num_items,), value, dtype=torch.int32, device=device)


def maybe_create_flags(selection_flags: Optional[torch.Tensor], num_items: int, value: int, device: torch.device) -> torch.Tensor:
    if selection_flags is not None:
        return ensure_cuda_tensor(selection_flags, "selection_flags")
    return allocate_flags(num_items, value, device)


def as_int32(tensor: torch.Tensor) -> torch.Tensor:
    tensor = ensure_cuda_tensor(tensor, "tensor")
    if tensor.dtype != torch.int32:
        tensor = tensor.to(torch.int32)
    return tensor


def as_fp32(tensor: torch.Tensor) -> torch.Tensor:
    tensor = ensure_cuda_tensor(tensor, "tensor")
    if tensor.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        tensor = tensor.to(torch.float32)
    return tensor
