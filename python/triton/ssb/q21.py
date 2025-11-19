"""Triton implementation of SSB Query 2.1 (q21)."""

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
    init_flags,
    block_pred_eq,
)
from .utils import generate_q2_data, require_cuda, time_ms


def run_q21(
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
    
    # Unpack
    lo_orderdate, lo_partkey, lo_suppkey, lo_revenue = lo["lo_orderdate"], lo["lo_partkey"], lo["lo_suppkey"], lo["lo_revenue"]
    p_partkey, p_brand1, p_category = p["p_partkey"], p["p_brand1"], p["p_category"]
    s_suppkey, s_region = s["s_suppkey"], s["s_region"]
    d_datekey, d_year = d["d_datekey"], d["d_year"]

    # Alloc hash tables
    # Sizes from CUDA code or heuristics
    ht_s = allocate_hash_table(s_suppkey.numel() * 2, with_values=False, device=device)
    ht_p = allocate_hash_table(p_partkey.numel() * 2, with_values=True, device=device)
    ht_d = allocate_hash_table(d_datekey.numel() * 2, with_values=True, device=device)

    results: List[Dict[str, float]] = []

    for _ in range(num_trials):
        ht_s.zero_()
        ht_p.zero_()
        ht_d.zero_()

        def _build():
            # Build Supplier HT (Filter: region == 1 'AMERICA')
            # We need to filter s_suppkey based on s_region
            # Crystal does this with BlockPredEQ then BlockBuildSelectivePHT
            # We can do this by passing a mask to build_pht if we had one, 
            # or by pre-filtering. Crystal primitives fuse this.
            # Our `build_pht` doesn't currently take a selection mask (it takes keys/vals).
            # But we can just filter the indices first.
            # Wait, `crystal_triton` `build_pht` takes keys.
            # We should probably filter on the fly or pre-filter.
            # For now, let's pre-filter using PyTorch (fast enough for build side usually).
            # Or use `block_pred_eq` to get flags, then `build_pht` with those flags?
            # My `build_pht` implementation in `hash_join.py` doesn't accept `selection_flags`.
            # I should probably add `selection_flags` support to `build_pht` to match Crystal.
            # For now, I'll mask the input tensors.
            
            # Supplier: region == 1
            s_mask = (s_region == 1)
            s_keys_filtered = s_suppkey[s_mask]
            build_pht(s_keys_filtered, ht_s, block_threads=block_threads, items_per_thread=items_per_thread)

            # Part: category == 1 ('MFGR#12')
            p_mask = (p_category == 1)
            p_keys_filtered = p_partkey[p_mask]
            p_vals_filtered = p_brand1[p_mask]
            build_pht_kv(p_keys_filtered, p_vals_filtered, ht_p, block_threads=block_threads, items_per_thread=items_per_thread)

            # Date: no filter (just map datekey -> year)
            # Actually q21.cu builds d_datekey -> d_year
            build_pht_kv(d_datekey, d_year, ht_d, block_threads=block_threads, items_per_thread=items_per_thread)

        def _probe():
            # Probe Supplier
            flags_s = probe_pht(lo_suppkey, ht_s, block_threads=block_threads, items_per_thread=items_per_thread)
            
            # Probe Part (using flags_s)
            flags_p, brands = probe_pht_kv(lo_partkey, ht_p, selection_flags=flags_s, 
                                           block_threads=block_threads, items_per_thread=items_per_thread)
            
            # Probe Date (using flags_p)
            flags_d, years = probe_pht_kv(lo_orderdate, ht_d, selection_flags=flags_p,
                                          block_threads=block_threads, items_per_thread=items_per_thread)
            
            # Aggregation
            # Group by (year, brand), sum(revenue)
            # Filtered by flags_d
            
            # We need to materialize the valid rows to do the aggregation efficiently
            # or use scatter_add with a computed hash.
            
            # Hash function from q21.cu:
            # hash = (brand * 7 + (year - 1992)) % ((1998-1992+1) * (5*5*40))
            # res_size = ((1998-1992+1) * (5 * 5 * 40))
            
            valid_mask = flags_d.bool()
            if not valid_mask.any():
                return 0
            
            v_brands = brands[valid_mask]
            v_years = years[valid_mask]
            v_revenue = lo_revenue[valid_mask]
            
            # Compute hash
            # Note: brands and years are int32
            res_size = (1998 - 1992 + 1) * 1000 # 5*5*40 = 1000? Wait.
            # q21.cu: (5*5*40) = 1000.
            # Total size = 7 * 1000 = 7000.
            
            # Ensure years are in range [1992, 1998]
            # Ensure brands are valid.
            
            h = (v_brands * 7 + (v_years - 1992)) % res_size
            
            # Aggregate
            # We can use torch.bincount or scatter_add
            # bincount is fast for 1D int accumulation
            # weights must be float for bincount? No, can be whatever.
            # But bincount returns float if weights are float.
            # lo_revenue is int.
            
            # torch.bincount supports weights.
            # output size minlength=res_size
            
            agg = torch.bincount(h.to(torch.int64), weights=v_revenue.to(torch.int64), minlength=res_size)
            
            # Total revenue (just for checking)
            return agg.sum().item()

        # We run it again to get the result? Or just capture it.
        # The harness usually times the whole thing including build?
        # Crystal q21.cu times the whole `runQuery` which includes build and probe.
        # So we should wrap both.
        
        # Let's re-run to measure properly
        def _full_run():
            _build()
            return _probe()

        full_time = time_ms(_full_run)
        rev = _full_run()

        results.append({
            "engine": "triton-ssb-q21",
            "time_query": full_time,
            "revenue": int(rev),
        })

    return results


def _cli_main():
    parser = argparse.ArgumentParser(description="Run SSB Query 2.1 using Triton primitives")
    parser.add_argument("--num-items", type=int, default=1 << 18)
    parser.add_argument("--num-trials", type=int, default=3)
    parser.add_argument("--block-threads", type=int, default=128)
    parser.add_argument("--items-per-thread", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = require_cuda()
    rows = run_q21(num_items=args.num_items, device=device, seed=args.seed,
                   block_threads=args.block_threads, items_per_thread=args.items_per_thread,
                   num_trials=args.num_trials)
    for r in rows:
        print(json.dumps(r))


if __name__ == "__main__":
    _cli_main()
