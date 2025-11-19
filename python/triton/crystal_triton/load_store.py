"""Block load/store primitives implemented in Triton."""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

from .utils import build_grid, ensure_cuda_tensor, tile_size


@triton.jit
def _block_copy_kernel(inp_ptr,
                       out_ptr,
                       num_items,
                       BLOCK_THREADS: tl.constexpr,
                       ITEMS_PER_THREAD: tl.constexpr,
                       TILE_ITEMS: tl.constexpr):
    pid = tl.program_id(0)
    tile_items = TILE_ITEMS
    thread_offsets = tl.arange(0, BLOCK_THREADS)[None, :]
    item_offsets = tl.arange(0, ITEMS_PER_THREAD)[:, None] * BLOCK_THREADS
    offsets = pid * tile_items + item_offsets + thread_offsets
    mask = offsets < num_items
    values = tl.load(inp_ptr + offsets, mask=mask, other=0)
    tl.store(out_ptr + offsets, values, mask=mask)


def block_load(tensor: torch.Tensor,
               num_items: Optional[int] = None,
               block_threads: int = 128,
               items_per_thread: int = 4,
               stream: Optional[torch.cuda.Stream] = None) -> torch.Tensor:
    """Copy a contiguous tile worth of data using the Triton block layout."""
    tensor = ensure_cuda_tensor(tensor, "tensor")
    count = tensor.numel() if num_items is None else num_items
    if count > tensor.numel():
        raise ValueError("num_items cannot exceed tensor length")

    out = torch.empty_like(tensor)
    grid = build_grid(count, block_threads, items_per_thread)
    launch = {
        "BLOCK_THREADS": block_threads,
        "ITEMS_PER_THREAD": items_per_thread,
        "TILE_ITEMS": block_threads * items_per_thread,
    }
    if stream is not None:
        launch["stream"] = stream
    _block_copy_kernel[grid](tensor, out, count, **launch)
    return out


def block_store(inp: torch.Tensor,
                out: torch.Tensor,
                num_items: Optional[int] = None,
                block_threads: int = 128,
                items_per_thread: int = 4,
                stream: Optional[torch.cuda.Stream] = None) -> torch.Tensor:
    """Store tensor data into ``out`` using the same tiling as ``BlockStore``."""
    inp = ensure_cuda_tensor(inp, "inp")
    out = ensure_cuda_tensor(out, "out")
    count = inp.numel() if num_items is None else num_items
    if count > inp.numel() or count > out.numel():
        raise ValueError("num_items cannot exceed buffer lengths")

    grid = build_grid(count, block_threads, items_per_thread)
    launch = {
        "BLOCK_THREADS": block_threads,
        "ITEMS_PER_THREAD": items_per_thread,
        "TILE_ITEMS": block_threads * items_per_thread,
    }
    if stream is not None:
        launch["stream"] = stream
    _block_copy_kernel[grid](inp, out, count, **launch)
    return out
