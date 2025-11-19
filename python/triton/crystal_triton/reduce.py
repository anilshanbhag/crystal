"""Reduction primitives."""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

from .utils import build_grid, ensure_cuda_tensor


@triton.jit
def _block_sum_kernel(inp_ptr,
                      out_ptr,
                      num_items,
                      BLOCK_THREADS: tl.constexpr,
                      ITEMS_PER_THREAD: tl.constexpr,
                      TILE_ITEMS: tl.constexpr):
    tile_items = TILE_ITEMS
    pid = tl.program_id(0)
    thread_offsets = tl.arange(0, BLOCK_THREADS)[None, :]
    item_offsets = tl.arange(0, ITEMS_PER_THREAD)[:, None] * BLOCK_THREADS
    offsets = pid * tile_items + item_offsets + thread_offsets
    mask = offsets < num_items
    values = tl.load(inp_ptr + offsets, mask=mask, other=0)
    tile_sum = tl.sum(values, axis=0)
    tile_sum = tl.sum(tile_sum, axis=0)
    tl.store(out_ptr + pid, tile_sum)


def block_sum(inp: torch.Tensor,
              num_items: Optional[int] = None,
              block_threads: int = 128,
              items_per_thread: int = 4,
              stream: Optional[torch.cuda.Stream] = None) -> torch.Tensor:
    inp = ensure_cuda_tensor(inp, "inp")
    count = inp.numel() if num_items is None else num_items
    if count > inp.numel():
        raise ValueError("num_items cannot exceed tensor length")
    tile_items = block_threads * items_per_thread
    num_tiles = triton.cdiv(count, tile_items)
    out = torch.zeros((num_tiles,), dtype=inp.dtype, device=inp.device)
    grid = build_grid(count, block_threads, items_per_thread)
    launch = {
        "BLOCK_THREADS": block_threads,
        "ITEMS_PER_THREAD": items_per_thread,
        "TILE_ITEMS": tile_items,
    }
    if stream is not None:
        launch["stream"] = stream
    _block_sum_kernel[grid](inp, out, count, **launch)
    return out
