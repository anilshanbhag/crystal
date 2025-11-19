"""Hash-table build/probe primitives in Triton."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from .utils import allocate_flags, build_grid, ensure_cuda_tensor, maybe_create_flags


@triton.jit
def _build_pht1_kernel(keys_ptr,
                       flags_ptr,
                       ht_ptr,
                       num_items,
                       ht_len,
                       keys_min,
                       BLOCK_THREADS: tl.constexpr,
                       ITEMS_PER_THREAD: tl.constexpr,
                       TILE_ITEMS: tl.constexpr):
    tile_items = TILE_ITEMS
    pid = tl.program_id(0)
    thread_offsets = tl.arange(0, BLOCK_THREADS)[None, :]
    item_offsets = tl.arange(0, ITEMS_PER_THREAD)[:, None] * BLOCK_THREADS
    offsets = pid * tile_items + item_offsets + thread_offsets
    mask = offsets < num_items
    keys = tl.load(keys_ptr + offsets, mask=mask, other=0)
    flags = tl.load(flags_ptr + offsets, mask=mask, other=0)
    active = mask & (flags != 0)
    hashes = (keys - keys_min) % ht_len
    ptrs = ht_ptr + hashes
    insert_vals = tl.where(active, keys, 0)
    zero = tl.zeros_like(insert_vals)
    tl.atomic_cas(ptrs, zero, insert_vals)


@triton.jit
def _build_pht2_kernel(keys_ptr,
                       values_ptr,
                       flags_ptr,
                       ht_ptr,
                       num_items,
                       ht_len,
                       keys_min,
                       BLOCK_THREADS: tl.constexpr,
                       ITEMS_PER_THREAD: tl.constexpr,
                       TILE_ITEMS: tl.constexpr):
    tile_items = TILE_ITEMS
    pid = tl.program_id(0)
    thread_offsets = tl.arange(0, BLOCK_THREADS)[None, :]
    item_offsets = tl.arange(0, ITEMS_PER_THREAD)[:, None] * BLOCK_THREADS
    offsets = pid * tile_items + item_offsets + thread_offsets
    mask = offsets < num_items
    keys = tl.load(keys_ptr + offsets, mask=mask, other=0)
    vals = tl.load(values_ptr + offsets, mask=mask, other=0)
    flags = tl.load(flags_ptr + offsets, mask=mask, other=0)
    active = mask & (flags != 0)
    hashes = (keys - keys_min) % ht_len
    base = hashes * 2
    key_ptrs = ht_ptr + base
    val_ptrs = key_ptrs + 1
    insert_vals = tl.where(active, keys, 0)
    zero = tl.zeros_like(insert_vals)
    inserted = tl.atomic_cas(key_ptrs, zero, insert_vals)
    owner = active & (inserted == 0) & (insert_vals != 0)
    tl.store(val_ptrs, vals, mask=owner)


@triton.jit
def _probe_pht1_kernel(keys_ptr,
                        flags_ptr,
                        ht_ptr,
                        num_items,
                        ht_len,
                        keys_min,
                        BLOCK_THREADS: tl.constexpr,
                        ITEMS_PER_THREAD: tl.constexpr,
                        TILE_ITEMS: tl.constexpr):
    tile_items = TILE_ITEMS
    pid = tl.program_id(0)
    thread_offsets = tl.arange(0, BLOCK_THREADS)[None, :]
    item_offsets = tl.arange(0, ITEMS_PER_THREAD)[:, None] * BLOCK_THREADS
    offsets = pid * tile_items + item_offsets + thread_offsets
    mask = offsets < num_items
    keys = tl.load(keys_ptr + offsets, mask=mask, other=0)
    flags = tl.load(flags_ptr + offsets, mask=mask, other=0).to(tl.int1)
    active = mask & flags
    hashes = (keys - keys_min) % ht_len
    slot_keys = tl.load(ht_ptr + hashes, mask=active, other=0)
    match = active & (slot_keys != 0)
    tl.store(flags_ptr + offsets, match.to(tl.int32), mask=mask)


@triton.jit
def _probe_pht2_kernel(keys_ptr,
                        out_ptr,
                        flags_ptr,
                        ht_ptr,
                        num_items,
                        ht_len,
                        keys_min,
                        BLOCK_THREADS: tl.constexpr,
                        ITEMS_PER_THREAD: tl.constexpr,
                        TILE_ITEMS: tl.constexpr):
    tile_items = TILE_ITEMS
    pid = tl.program_id(0)
    thread_offsets = tl.arange(0, BLOCK_THREADS)[None, :]
    item_offsets = tl.arange(0, ITEMS_PER_THREAD)[:, None] * BLOCK_THREADS
    offsets = pid * tile_items + item_offsets + thread_offsets
    mask = offsets < num_items
    keys = tl.load(keys_ptr + offsets, mask=mask, other=0)
    flags = tl.load(flags_ptr + offsets, mask=mask, other=0).to(tl.int1)
    active = mask & flags
    hashes = (keys - keys_min) % ht_len
    base = hashes * 2
    key_ptrs = ht_ptr + base
    val_ptrs = key_ptrs + 1
    slot_keys = tl.load(key_ptrs, mask=active, other=0)
    slot_vals = tl.load(val_ptrs, mask=active, other=0)
    match = active & (slot_keys != 0)
    tl.store(flags_ptr + offsets, match.to(tl.int32), mask=mask)
    tl.store(out_ptr + offsets, tl.where(match, slot_vals, 0), mask=mask)


def allocate_hash_table(num_slots: int,
                        with_values: bool = False,
                        device: Optional[torch.device] = None) -> torch.Tensor:
    if device is None:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device required to allocate hash table")
        device = torch.device("cuda", torch.cuda.current_device())
    slots = num_slots * (2 if with_values else 1)
    return torch.zeros((slots,), dtype=torch.int32, device=device)


def build_pht(keys: torch.Tensor,
              hash_table: torch.Tensor,
              selection_flags: Optional[torch.Tensor] = None,
              keys_min: int = 0,
              num_items: Optional[int] = None,
              block_threads: int = 128,
              items_per_thread: int = 4,
              stream: Optional[torch.cuda.Stream] = None) -> torch.Tensor:
    keys = ensure_cuda_tensor(keys, "keys").to(torch.int32)
    ht = ensure_cuda_tensor(hash_table, "hash_table").to(torch.int32)
    count = keys.numel() if num_items is None else num_items
    if count > keys.numel():
        raise ValueError("num_items cannot exceed number of keys")
    flags = maybe_create_flags(selection_flags, count, 1, keys.device)
    if flags.numel() < count:
        raise ValueError("selection_flags length must cover num_items")
    grid = build_grid(count, block_threads, items_per_thread)
    launch = {
        "BLOCK_THREADS": block_threads,
        "ITEMS_PER_THREAD": items_per_thread,
        "TILE_ITEMS": block_threads * items_per_thread,
    }
    if stream is not None:
        launch["stream"] = stream
    _build_pht1_kernel[grid](keys, flags, ht, count, ht.numel(), keys_min, **launch)
    return ht


def build_pht_kv(keys: torch.Tensor,
                 values: torch.Tensor,
                 hash_table: torch.Tensor,
                 selection_flags: Optional[torch.Tensor] = None,
                 keys_min: int = 0,
                 num_items: Optional[int] = None,
                 block_threads: int = 128,
                 items_per_thread: int = 4,
                 stream: Optional[torch.cuda.Stream] = None) -> torch.Tensor:
    keys = ensure_cuda_tensor(keys, "keys").to(torch.int32)
    values = ensure_cuda_tensor(values, "values").to(torch.int32)
    ht = ensure_cuda_tensor(hash_table, "hash_table").to(torch.int32)
    count = keys.numel() if num_items is None else num_items
    if count > keys.numel() or count > values.numel():
        raise ValueError("num_items cannot exceed input lengths")
    if ht.numel() % 2 != 0:
        raise ValueError("key/value hash table must have even length")
    flags = maybe_create_flags(selection_flags, count, 1, keys.device)
    if flags.numel() < count:
        raise ValueError("selection_flags length must cover num_items")
    grid = build_grid(count, block_threads, items_per_thread)
    launch = {
        "BLOCK_THREADS": block_threads,
        "ITEMS_PER_THREAD": items_per_thread,
        "TILE_ITEMS": block_threads * items_per_thread,
    }
    if stream is not None:
        launch["stream"] = stream
    _build_pht2_kernel[grid](
        keys,
        values,
        flags,
        ht,
        count,
        ht.numel() // 2,
        keys_min,
        **launch,
    )
    return ht


def probe_pht(keys: torch.Tensor,
              hash_table: torch.Tensor,
              selection_flags: Optional[torch.Tensor] = None,
              keys_min: int = 0,
              num_items: Optional[int] = None,
              block_threads: int = 128,
              items_per_thread: int = 4,
              stream: Optional[torch.cuda.Stream] = None) -> torch.Tensor:
    keys = ensure_cuda_tensor(keys, "keys").to(torch.int32)
    ht = ensure_cuda_tensor(hash_table, "hash_table").to(torch.int32)
    count = keys.numel() if num_items is None else num_items
    if count > keys.numel():
        raise ValueError("num_items cannot exceed keys length")
    flags = maybe_create_flags(selection_flags, count, 1, keys.device)
    if flags.numel() < count:
        raise ValueError("selection_flags length must cover num_items")
    grid = build_grid(count, block_threads, items_per_thread)
    launch = {
        "BLOCK_THREADS": block_threads,
        "ITEMS_PER_THREAD": items_per_thread,
        "TILE_ITEMS": block_threads * items_per_thread,
    }
    if stream is not None:
        launch["stream"] = stream
    _probe_pht1_kernel[grid](keys, flags, ht, count, ht.numel(), keys_min, **launch)
    return flags


def probe_pht_kv(keys: torch.Tensor,
                 hash_table: torch.Tensor,
                 selection_flags: Optional[torch.Tensor] = None,
                 keys_min: int = 0,
                 num_items: Optional[int] = None,
                 block_threads: int = 128,
                 items_per_thread: int = 4,
                 stream: Optional[torch.cuda.Stream] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    keys = ensure_cuda_tensor(keys, "keys").to(torch.int32)
    ht = ensure_cuda_tensor(hash_table, "hash_table").to(torch.int32)
    if ht.numel() % 2 != 0:
        raise ValueError("key/value hash table must have even length")
    count = keys.numel() if num_items is None else num_items
    if count > keys.numel():
        raise ValueError("num_items cannot exceed keys length")
    flags = maybe_create_flags(selection_flags, count, 1, keys.device)
    if flags.numel() < count:
        raise ValueError("selection_flags length must cover num_items")
    out = torch.zeros((count,), dtype=torch.int32, device=keys.device)
    grid = build_grid(count, block_threads, items_per_thread)
    launch = {
        "BLOCK_THREADS": block_threads,
        "ITEMS_PER_THREAD": items_per_thread,
        "TILE_ITEMS": block_threads * items_per_thread,
    }
    if stream is not None:
        launch["stream"] = stream
    _probe_pht2_kernel[grid](
        keys,
        out,
        flags,
        ht,
        count,
        ht.numel() // 2,
        keys_min,
        **launch,
    )
    return flags, out
