"""Triton implementation of SSB Query 1.3 (q13)."""

from __future__ import annotations

import argparse
import json
from typing import Dict, List

import torch

from crystal_triton import (
    init_flags,
    block_pred_and,
    block_pred_gte,
    block_pred_lte,
    block_sum,
)
from .utils import generate_lo_data, require_cuda, time_ms


def run_q13(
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
    if device is None:
        device = require_cuda()

    if lo_orderdate is None:
        lo_orderdate, lo_discount, lo_quantity, lo_extendedprice = generate_lo_data(num_items, device, seed)
    else:
        if not lo_orderdate.is_cuda:
            raise ValueError("lo_orderdate must be a CUDA tensor")

    count = lo_orderdate.numel()
    results: List[Dict[str, float]] = []

    for _ in range(num_trials):
        flags = init_flags(count, value=1, device=device)

        def _query_body():
            # Date range: [19940204, 19940210]
            block_pred_gte(lo_orderdate, 19940204, selection_flags=flags, combine="replace",
                           block_threads=block_threads, items_per_thread=items_per_thread)
            block_pred_lte(lo_orderdate, 19940210, selection_flags=flags, combine="and",
                           block_threads=block_threads, items_per_thread=items_per_thread)

            # Quantity: [26, 35]
            block_pred_gte(lo_quantity, 26, selection_flags=flags, combine="and",
                           block_threads=block_threads, items_per_thread=items_per_thread)
            block_pred_lte(lo_quantity, 35, selection_flags=flags, combine="and",
                           block_threads=block_threads, items_per_thread=items_per_thread)

            # Discount: [5, 7]
            block_pred_gte(lo_discount, 5, selection_flags=flags, combine="and",
                           block_threads=block_threads, items_per_thread=items_per_thread)
            block_pred_lte(lo_discount, 7, selection_flags=flags, combine="and",
                           block_threads=block_threads, items_per_thread=items_per_thread)

            disc64 = lo_discount.to(torch.int64)
            ext64 = lo_extendedprice.to(torch.int64)
            flags64 = flags.to(torch.int64)
            contrib = disc64 * ext64 * flags64

            tile_sums = block_sum(contrib, block_threads=block_threads, items_per_thread=items_per_thread)
            total = torch.sum(tile_sums).item()
            return total

        time_ms_val = time_ms(lambda: _query_body())
        revenue = _query_body()

        results.append({
            "engine": "triton-ssb-q13",
            "time_query": time_ms_val,
            "revenue": int(revenue),
        })

    return results


def _cli_main():
    parser = argparse.ArgumentParser(description="Run SSB Query 1.3 using Triton primitives")
    parser.add_argument("--num-items", type=int, default=1 << 18)
    parser.add_argument("--num-trials", type=int, default=3)
    parser.add_argument("--block-threads", type=int, default=128)
    parser.add_argument("--items-per-thread", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = require_cuda()
    rows = run_q13(num_items=args.num_items, device=device, seed=args.seed,
                   block_threads=args.block_threads, items_per_thread=args.items_per_thread,
                   num_trials=args.num_trials)
    for r in rows:
        print(json.dumps(r))


if __name__ == "__main__":
    _cli_main()
