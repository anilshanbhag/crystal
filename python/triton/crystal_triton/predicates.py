"""Predicate helpers implemented with Triton."""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

from .utils import allocate_flags, build_grid, ensure_cuda_tensor, maybe_create_flags, tile_size

_MODE_LOOKUP = {
    "lt": 0,
    "gt": 1,
    "lte": 2,
    "gte": 3,
    "eq": 4,
}

_COMBINE_LOOKUP = {
    "replace": 0,
    "and": 1,
    "or": 2,
}


@triton.jit
def _predicate_kernel(inp_ptr,
                      flags_ptr,
                      compare,
                      num_items,
                      BLOCK_THREADS: tl.constexpr,
                      ITEMS_PER_THREAD: tl.constexpr,
                      TILE_ITEMS: tl.constexpr,
                      MODE: tl.constexpr,
                      COMBINE: tl.constexpr):
    pid = tl.program_id(0)
    tile_items = TILE_ITEMS
    thread_offsets = tl.arange(0, BLOCK_THREADS)[None, :]
    item_offsets = tl.arange(0, ITEMS_PER_THREAD)[:, None] * BLOCK_THREADS
    offsets = pid * tile_items + item_offsets + thread_offsets
    mask = offsets < num_items
    values = tl.load(inp_ptr + offsets, mask=mask, other=0)
    current = tl.load(flags_ptr + offsets, mask=mask, other=0).to(tl.int1)

    if MODE == 0:
        cmp_result = values < compare
    elif MODE == 1:
        cmp_result = values > compare
    elif MODE == 2:
        cmp_result = values <= compare
    elif MODE == 3:
        cmp_result = values >= compare
    else:
        cmp_result = values == compare

    if COMBINE == 0:
        updated = cmp_result
    elif COMBINE == 1:
        updated = current & cmp_result
    else:
        updated = current | cmp_result

    tl.store(flags_ptr + offsets, updated.to(tl.int32), mask=mask)


def init_flags(num_items: int,
               value: int = 1,
               device: Optional[torch.device] = None) -> torch.Tensor:
    if device is None:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device required to initialize flags")
        device = torch.device("cuda", torch.cuda.current_device())
    return allocate_flags(num_items, value, device)


def block_predicate(inp: torch.Tensor,
                    compare,
                    op: str = "lt",
                    selection_flags: Optional[torch.Tensor] = None,
                    combine: str = "replace",
                    num_items: Optional[int] = None,
                    block_threads: int = 128,
                    items_per_thread: int = 4,
                    stream: Optional[torch.cuda.Stream] = None) -> torch.Tensor:
    inp = ensure_cuda_tensor(inp, "inp")
    count = inp.numel() if num_items is None else num_items
    if count > inp.numel():
        raise ValueError("num_items cannot exceed tensor length")
    op_id = _MODE_LOOKUP[op]
    combine_id = _COMBINE_LOOKUP[combine]
    flags = maybe_create_flags(selection_flags, count, 1, inp.device)
    if flags.numel() < count:
        raise ValueError("selection_flags length must cover num_items")
    compare_value = torch.as_tensor(compare, dtype=inp.dtype, device=inp.device).item()

    grid = build_grid(count, block_threads, items_per_thread)
    launch = {
        "BLOCK_THREADS": block_threads,
        "ITEMS_PER_THREAD": items_per_thread,
        "TILE_ITEMS": block_threads * items_per_thread,
        "MODE": op_id,
        "COMBINE": combine_id,
    }
    if stream is not None:
        launch["stream"] = stream
    _predicate_kernel[grid](inp, flags, compare_value, count, **launch)
    return flags


def block_pred_lt(inp, compare, **kwargs):
    return block_predicate(inp, compare, op="lt", **kwargs)


def block_pred_gt(inp, compare, **kwargs):
    return block_predicate(inp, compare, op="gt", **kwargs)


def block_pred_lte(inp, compare, **kwargs):
    return block_predicate(inp, compare, op="lte", **kwargs)


def block_pred_gte(inp, compare, **kwargs):
    return block_predicate(inp, compare, op="gte", **kwargs)


def block_pred_eq(inp, compare, **kwargs):
    return block_predicate(inp, compare, op="eq", **kwargs)


def block_pred_and(inp, compare, op="lt", **kwargs):
    return block_predicate(inp, compare, op=op, combine="and", **kwargs)


def block_pred_or(inp, compare, op="lt", **kwargs):
    return block_predicate(inp, compare, op=op, combine="or", **kwargs)
