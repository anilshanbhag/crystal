"""Triton implementation of SSB Query 11 (q11).

This file provides a Python runner that mirrors the CUDA `src/ssb/q11.cu`
behavior using the Triton-reimplemented Crystal primitives in
`python/triton/crystal_triton`.

Notes:
- Uses synthetic data by default. To reproduce exact dataset results, load
  the SSB columnar files and pass tensors to `run_q11` instead.
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Dict, List, Tuple

import torch

from crystal_triton import (
    init_flags,
    block_pred_gt,
    block_pred_lt,
    block_pred_and,
    block_pred_lte,
    block_pred_gte,
    block_sum,
)


from .utils import generate_lo_data, require_cuda, time_ms

def run_q11(
    lo_orderdate: torch.Tensor | None = None,
    lo_discount: torch.Tensor | None = None,
    lo_quantity: torch.Tensor | None = None,
    lo_extendedprice: torch.Tensor | None = None,
    num_items: int = 1 << 18,
    device: torch.device | None = None,
    seed: int = 0,
    block_threads: int = 128,
    items_per_thread: int = 4,
    num_trials: int = 1,
) -> List[Dict[str, float]]:
    """Run Query 11 using Triton primitives and return timing/results list.

    If column tensors are not provided, synthetic data will be created on `device`.
    Each returned dict contains `engine`, `time_query` (ms) and `revenue` (int).
    """
    if device is None:
        device = require_cuda()

    if lo_orderdate is None:
        lo_orderdate, lo_discount, lo_quantity, lo_extendedprice = generate_lo_data(num_items, device, seed)
    else:
        # Ensure all provided tensors are CUDA and same device
        if not lo_orderdate.is_cuda:
            raise ValueError("lo_orderdate must be a CUDA tensor")

    count = lo_orderdate.numel()
    results: List[Dict[str, float]] = []

    for _ in range(num_trials):
        # Initialize selection flags to true (1) as the CUDA kernel did
        flags = init_flags(count, value=1, device=device)

        def _query_body():
            # Date range: >=19930000 and <19940000
            block_pred_gt(lo_orderdate, 19930000, selection_flags=flags, combine="replace",
                          block_threads=block_threads, items_per_thread=items_per_thread)
            block_pred_and(lo_orderdate, 19940000, selection_flags=flags,
                           block_threads=block_threads, items_per_thread=items_per_thread)

            # quantity < 25
            block_pred_and(lo_quantity, 25, selection_flags=flags,
                           block_threads=block_threads, items_per_thread=items_per_thread)

            # discount between 1 and 3 inclusive
            block_pred_and(lo_discount, 1, op="gte", selection_flags=flags,
                           block_threads=block_threads, items_per_thread=items_per_thread)
            block_pred_and(lo_discount, 3, op="lte", selection_flags=flags,
                           block_threads=block_threads, items_per_thread=items_per_thread)

            # compute per-item contribution: discount * extendedprice * flag
            # promote to int64 to avoid overflow for large sums
            disc64 = lo_discount.to(torch.int64)
            ext64 = lo_extendedprice.to(torch.int64)
            flags64 = flags.to(torch.int64)
            contrib = disc64 * ext64 * flags64

            # block_sum returns per-tile sums; reduce on host
            tile_sums = block_sum(contrib, block_threads=block_threads, items_per_thread=items_per_thread)
            total = torch.sum(tile_sums).item()
            return total

        time_ms_val = time_ms(lambda: _query_body())
        revenue = _query_body()

        results.append({
            "engine": "triton-ssb-q11",
            "time_query": time_ms_val,
            "revenue": int(revenue),
        })

    return results


def _cli_main():
    parser = argparse.ArgumentParser(description="Run SSB Query 11 using Triton primitives")
    parser.add_argument("--num-items", type=int, default=1 << 18)
    parser.add_argument("--num-trials", type=int, default=3)
    parser.add_argument("--block-threads", type=int, default=128)
    parser.add_argument("--items-per-thread", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = _require_cuda()
    rows = run_q11(num_items=args.num_items, device=device, seed=args.seed,
                   block_threads=args.block_threads, items_per_thread=args.items_per_thread,
                   num_trials=args.num_trials)
    for r in rows:
        print(json.dumps(r))


if __name__ == "__main__":
    _cli_main()
