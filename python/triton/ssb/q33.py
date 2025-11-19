"""Triton implementation of SSB Query 3.3 (q33)."""

from __future__ import annotations

import argparse
import json
from typing import Dict, List

import torch

from crystal_triton import (
    allocate_hash_table,
    build_pht,
    build_pht_kv,
    probe_pht,
    probe_pht_kv,
)
from .utils import generate_ssb_data, require_cuda, time_ms


def run_q33(
    lo: Dict[str, torch.Tensor] | None = None,
    p: Dict[str, torch.Tensor] | None = None,
    s: Dict[str, torch.Tensor] | None = None,
    c: Dict[str, torch.Tensor] | None = None,
    d: Dict[str, torch.Tensor] | None = None,
    num_items: int = 1 << 18,
    device: torch.device | None = None,
    seed: int = 0,
    block_threads: int = 128,
    items_per_thread: int = 4,
    num_trials: int = 1,
) -> List[Dict[str, float]]:
    if device is None:
        device = require_cuda()

    if lo is None:
        lo, p, s, c, d = generate_ssb_data(num_items, device, seed)
    
    lo_orderdate, lo_custkey, lo_suppkey, lo_revenue = lo["lo_orderdate"], lo["lo_custkey"], lo["lo_suppkey"], lo["lo_revenue"]
    s_suppkey, s_city = s["s_suppkey"], s["s_city"]
    c_custkey, c_city = c["c_custkey"], c["c_city"]
    d_datekey, d_year = d["d_datekey"], d["d_year"]

    ht_s = allocate_hash_table(s_suppkey.numel() * 2, with_values=True, device=device)
    ht_c = allocate_hash_table(c_custkey.numel() * 2, with_values=True, device=device)
    ht_d = allocate_hash_table(d_datekey.numel() * 2, with_values=True, device=device)

    results: List[Dict[str, float]] = []

    for _ in range(num_trials):
        ht_s.zero_()
        ht_c.zero_()
        ht_d.zero_()

        def _build():
            # Supplier: city in [231, 235]
            # ('UNITED KI1', 'UNITED KI5')
            s_mask = (s_city == 231) | (s_city == 235)
            build_pht_kv(s_suppkey[s_mask], s_city[s_mask], ht_s, block_threads=block_threads, items_per_thread=items_per_thread)

            # Customer: city in [231, 235]
            c_mask = (c_city == 231) | (c_city == 235)
            build_pht_kv(c_custkey[c_mask], c_city[c_mask], ht_c, block_threads=block_threads, items_per_thread=items_per_thread)

            # Date: year in [1992, 1997]
            d_mask = (d_year >= 1992) & (d_year <= 1997)
            build_pht_kv(d_datekey[d_mask], d_year[d_mask], ht_d, block_threads=block_threads, items_per_thread=items_per_thread)

        def _probe():
            flags_s, s_cities = probe_pht_kv(lo_suppkey, ht_s, block_threads=block_threads, items_per_thread=items_per_thread)
            flags_c, c_cities = probe_pht_kv(lo_custkey, ht_c, selection_flags=flags_s, 
                                             block_threads=block_threads, items_per_thread=items_per_thread)
            flags_d, years = probe_pht_kv(lo_orderdate, ht_d, selection_flags=flags_c,
                                          block_threads=block_threads, items_per_thread=items_per_thread)
            
            valid_mask = flags_d.bool()
            if not valid_mask.any():
                return 0
            
            v_s_cities = s_cities[valid_mask]
            v_c_cities = c_cities[valid_mask]
            v_years = years[valid_mask]
            v_revenue = lo_revenue[valid_mask]
            
            # Hash: (s_city * 250 * 7 + c_city * 7 + (year - 1992)) % size
            res_size = (1998 - 1992 + 1) * 250 * 250
            h = (v_s_cities * 250 * 7 + v_c_cities * 7 + (v_years - 1992)) % res_size
            
            agg = torch.bincount(h.to(torch.int64), weights=v_revenue.to(torch.int64), minlength=res_size)
            return agg.sum().item()

        def _full_run():
            _build()
            return _probe()

        full_time = time_ms(_full_run)
        rev = _full_run()

        results.append({
            "engine": "triton-ssb-q33",
            "time_query": full_time,
            "revenue": int(rev),
        })

    return results


def _cli_main():
    parser = argparse.ArgumentParser(description="Run SSB Query 3.3 using Triton primitives")
    parser.add_argument("--num-items", type=int, default=1 << 18)
    parser.add_argument("--num-trials", type=int, default=3)
    parser.add_argument("--block-threads", type=int, default=128)
    parser.add_argument("--items-per-thread", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = require_cuda()
    rows = run_q33(num_items=args.num_items, device=device, seed=args.seed,
                   block_threads=args.block_threads, items_per_thread=args.items_per_thread,
                   num_trials=args.num_trials)
    for r in rows:
        print(json.dumps(r))


if __name__ == "__main__":
    _cli_main()
