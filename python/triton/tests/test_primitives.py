"""Smoke tests for the Triton primitives."""

from __future__ import annotations

import pytest
import torch

from crystal_triton import (
    allocate_hash_table,
    block_load,
    block_pred_lt,
    block_store,
    block_sum,
    build_pht,
    build_pht_kv,
    probe_pht,
    probe_pht_kv,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")


def test_block_load_and_store_roundtrip():
    data = torch.arange(256, device="cuda", dtype=torch.float32)
    loaded = block_load(data, block_threads=64, items_per_thread=4)
    out = torch.empty_like(data)
    block_store(loaded, out, block_threads=64, items_per_thread=4)
    assert torch.allclose(out, data)


def test_block_predicate_lt_matches_torch():
    data = torch.randn(1024, device="cuda", dtype=torch.float32)
    flags = block_pred_lt(data, 0.0, block_threads=128, items_per_thread=2)
    expected = (data < 0).to(torch.int32)
    assert torch.equal(flags[: data.numel()], expected)


def test_block_sum_matches_torch():
    data = torch.randn(4096, device="cuda", dtype=torch.float32)
    partial = block_sum(data, block_threads=128, items_per_thread=4)
    assert torch.isclose(partial.sum(), data.sum(), rtol=1e-5, atol=1e-5)


def test_hash_build_probe_scalar():
    num_keys = 2048
    keys = torch.arange(1, num_keys + 1, device="cuda", dtype=torch.int32)
    ht = allocate_hash_table(4096)
    build_pht(keys, ht, block_threads=128, items_per_thread=2)
    flags = probe_pht(keys, ht, block_threads=128, items_per_thread=2)
    assert torch.all(flags[: num_keys] != 0)


def test_hash_build_probe_kv():
    num_keys = 1024
    keys = torch.arange(1, num_keys + 1, device="cuda", dtype=torch.int32)
    values = torch.arange(num_keys, device="cuda", dtype=torch.int32) * 2
    ht = allocate_hash_table(2048, with_values=True)
    build_pht_kv(keys, values, ht, block_threads=64, items_per_thread=4)
    flags, out = probe_pht_kv(keys, ht, block_threads=64, items_per_thread=4)
    assert torch.all(flags[: num_keys] != 0)
    assert torch.equal(out[: num_keys], values)
