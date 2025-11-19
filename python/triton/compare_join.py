"""Compare the CUDA hash join harness with the Triton primitives."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from typing import Dict, List

import torch

from crystal_triton import allocate_hash_table, build_pht_kv, probe_pht_kv


def _require_cuda() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA device is required to run the Triton benchmark")
    torch.cuda.init()
    return torch.device("cuda", torch.cuda.current_device())


def _time_ms(func) -> float:
    torch.cuda.synchronize()
    start = time.perf_counter()
    func()
    torch.cuda.synchronize()
    end = time.perf_counter()
    return (end - start) * 1e3


def _generate_data(num_dim: int, num_fact: int, device: torch.device, seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    dim_keys = torch.arange(1, num_dim + 1, device=device, dtype=torch.int32)
    perm = torch.randperm(num_dim, device=device)
    dim_keys = dim_keys[perm]
    dim_vals = torch.arange(num_dim, device=device, dtype=torch.int32)

    fact_idx = torch.randint(0, num_dim, (num_fact,), device=device)
    fact_fkeys = dim_keys[fact_idx]
    fact_vals = torch.arange(num_fact, device=device, dtype=torch.int32)
    return dim_keys, dim_vals, fact_fkeys, fact_vals


def _run_triton(args) -> List[Dict[str, float]]:
    device = _require_cuda()
    dim_keys, dim_vals, fact_fkeys, fact_vals = _generate_data(
        args.num_dim, args.num_fact, device, args.seed
    )
    table = allocate_hash_table(args.hash_slots or args.num_dim, with_values=True, device=device)

    results: List[Dict[str, float]] = []
    for _ in range(args.num_trials):
        table.zero_()

        def _build():
            build_pht_kv(
                dim_keys,
                dim_vals,
                table,
                block_threads=args.block_threads,
                items_per_thread=args.items_per_thread,
            )

        def _probe():
            flags, join_vals = probe_pht_kv(
                fact_fkeys,
                table,
                block_threads=args.block_threads,
                items_per_thread=args.items_per_thread,
            )
            match = (fact_vals.to(torch.int64) * join_vals.to(torch.int64)) * flags.to(torch.int64)
            total = torch.sum(match)
            return total.item()

        build_ms = _time_ms(_build)
        probe_total = {}

        def _probe_and_reduce():
            probe_total["sum"] = _probe()

        probe_ms = _time_ms(_probe_and_reduce)
        results.append(
            {
                "engine": "triton",
                "time_build": build_ms,
                "time_probe": probe_ms,
                "join_sum": probe_total["sum"],
            }
        )
    return results


def _parse_json_lines(blob: str) -> List[Dict[str, float]]:
    out: List[Dict[str, float]] = []
    for line in blob.splitlines():
        line = line.strip()
        if not line or line[0] != "{" or line[-1] != "}":
            continue
        try:
            payload = json.loads(line)
            out.append(payload)
        except json.JSONDecodeError:
            continue
    return out


def _run_cuda(args) -> List[Dict[str, float]]:
    if args.skip_cuda:
        return []
    path = args.cuda_bin
    if not os.path.exists(path):
        print(f"[warn] CUDA binary '{path}' not found; skipping", file=sys.stderr)
        return []
    cmd = [
        path,
        f"--n={args.num_fact}",
        f"--d={args.num_dim}",
        f"--t={args.num_trials}",
    ]
    env = os.environ.copy()
    try:
        completed = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=True,
            env=env,
        )
    except subprocess.CalledProcessError as exc:
        print(exc.stdout, file=sys.stderr)
        print(exc.stderr, file=sys.stderr)
        raise
    output = completed.stdout
    return [dict(engine="cuda", **entry) for entry in _parse_json_lines(output)]


def main():
    parser = argparse.ArgumentParser(description="Compare CUDA join harness with Triton primitives")
    parser.add_argument("--cuda-bin", default="bin/ops/join", help="Path to the CUDA join benchmark binary")
    parser.add_argument("--skip-cuda", action="store_true", help="Only run the Triton benchmark")
    parser.add_argument("--num-factor", dest="num_fact", type=int, default=1 << 18)
    parser.add_argument("--num-dimension", dest="num_dim", type=int, default=1 << 16)
    parser.add_argument("--num-trials", dest="num_trials", type=int, default=3)
    parser.add_argument("--block-threads", type=int, default=128)
    parser.add_argument("--items-per-thread", type=int, default=4)
    parser.add_argument("--hash-slots", type=int, default=None, help="Override number of hash slots (defaults to num_dim)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    cuda_results = _run_cuda(args)
    triton_results = _run_triton(args)

    for row in cuda_results + triton_results:
        print(json.dumps(row))

if __name__ == "__main__":
    main()
