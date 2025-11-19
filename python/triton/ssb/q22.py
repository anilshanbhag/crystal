"""Triton implementation of SSB Query 2.2 (q22)."""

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
from .utils import generate_q2_data, require_cuda, time_ms


def run_q22(
    lo: Dict[str, torch.Tensor] | None = None,
    p: Dict[str, torch.Tensor] | None = None,
    s: Dict[str, torch.Tensor] | None = None,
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
        lo, p, s, d = generate_q2_data(num_items, device, seed)
    
    lo_orderdate, lo_partkey, lo_suppkey, lo_revenue = lo["lo_orderdate"], lo["lo_partkey"], lo["lo_suppkey"], lo["lo_revenue"]
    p_partkey, p_brand1 = p["p_partkey"], p["p_brand1"]
    s_suppkey, s_region = s["s_suppkey"], s["s_region"]
    d_datekey, d_year = d["d_datekey"], d["d_year"]

    ht_s = allocate_hash_table(s_suppkey.numel() * 2, with_values=False, device=device)
    ht_p = allocate_hash_table(p_partkey.numel() * 2, with_values=True, device=device)
    ht_d = allocate_hash_table(d_datekey.numel() * 2, with_values=True, device=device)

    results: List[Dict[str, float]] = []

    for _ in range(num_trials):
        ht_s.zero_()
        ht_p.zero_()
        ht_d.zero_()

        def _build():
            # Supplier: region == 2 ('ASIA')
            s_mask = (s_region == 2)
            s_keys_filtered = s_suppkey[s_mask]
            build_pht(s_keys_filtered, ht_s, block_threads=block_threads, items_per_thread=items_per_thread)

            # Part: brand1 between 260 and 267
            p_mask = (p_brand1 >= 260) & (p_brand1 <= 267)
            p_keys_filtered = p_partkey[p_mask]
            p_vals_filtered = p_brand1[p_mask]
            build_pht_kv(p_keys_filtered, p_vals_filtered, ht_p, block_threads=block_threads, items_per_thread=items_per_thread)

            # Date: no filter
            build_pht_kv(d_datekey, d_year, ht_d, block_threads=block_threads, items_per_thread=items_per_thread)

        def _probe():
            flags_s = probe_pht(lo_suppkey, ht_s, block_threads=block_threads, items_per_thread=items_per_thread)
            flags_p, brands = probe_pht_kv(lo_partkey, ht_p, selection_flags=flags_s, 
                                           block_threads=block_threads, items_per_thread=items_per_thread)
            flags_d, years = probe_pht_kv(lo_orderdate, ht_d, selection_flags=flags_p,
                                          block_threads=block_threads, items_per_thread=items_per_thread)
            
            valid_mask = flags_d.bool()
            if not valid_mask.any():
                return 0
            
            v_brands = brands[valid_mask]
            v_years = years[valid_mask]
            v_revenue = lo_revenue[valid_mask]
            
            res_size = (1998 - 1992 + 1) * 1000
            h = (v_brands * 7 + (v_years - 1992)) % res_size
            agg = torch.bincount(h.to(torch.int64), weights=v_revenue.to(torch.int64), minlength=res_size)
            return agg.sum().item()

        def _full_run():
            _build()
            return _probe()

        full_time = time_ms(_full_run)
        rev = _full_run()

        results.append({
            "engine": "triton-ssb-q22",
            "time_query": full_time,
            "revenue": int(rev),
        })

    return results


def _cli_main():
    parser = argparse.ArgumentParser(description="Run SSB Query 2.2 using Triton primitives")
    parser.add_argument("--num-items", type=int, default=1 << 18)
    parser.add_argument("--num-trials", type=int, default=3)
    parser.add_argument("--block-threads", type=int, default=128)
    parser.add_argument("--items-per-thread", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = require_cuda()
    rows = run_q22(num_items=args.num_items, device=device, seed=args.seed,
                   block_threads=args.block_threads, items_per_thread=args.items_per_thread,
                   num_trials=args.num_trials)
    for r in rows:
        print(json.dumps(r))


if __name__ == "__main__":
    _cli_main()
