"""Compare CUDA SSB benchmarks with Triton implementations."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from typing import Dict, List, Optional

import torch

# Import query runners
from ssb.q11 import run_q11
from ssb.q12 import run_q12
from ssb.q13 import run_q13
from ssb.q21 import run_q21
from ssb.q22 import run_q22
from ssb.q23 import run_q23
from ssb.q31 import run_q31
from ssb.q32 import run_q32
from ssb.q33 import run_q33
from ssb.q34 import run_q34
from ssb.q41 import run_q41
from ssb.q42 import run_q42
from ssb.q43 import run_q43

# Registry of available queries
QUERY_RUNNERS = {
    "q11": run_q11,
    "q12": run_q12,
    "q13": run_q13,
    "q21": run_q21,
    "q22": run_q22,
    "q23": run_q23,
    "q31": run_q31,
    "q32": run_q32,
    "q33": run_q33,
    "q34": run_q34,
    "q41": run_q41,
    "q42": run_q42,
    "q43": run_q43,
}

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


def _run_cuda(query: str, bin_path: str, num_trials: int) -> List[Dict[str, float]]:
    if not os.path.exists(bin_path):
        print(f"[warn] CUDA binary '{bin_path}' not found; skipping", file=sys.stderr)
        return []
    
    cmd = [
        bin_path,
        f"--t={num_trials}",
    ]
    # Note: The CUDA SSB binaries typically expect data to be loaded from files 
    # configured in ssb_utils.h or similar, or they might use hardcoded paths.
    # They don't always accept --n/--d like the microbenchmark.
    # We assume the environment is set up for them to run if they exist.
    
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
        print(f"[error] CUDA binary failed: {exc}", file=sys.stderr)
        print(exc.stdout, file=sys.stderr)
        print(exc.stderr, file=sys.stderr)
        return []
        
    output = completed.stdout
    # Tag results with engine=cuda
    return [dict(engine=f"cuda-{query}", **entry) for entry in _parse_json_lines(output)]


def _run_triton(query: str, args) -> List[Dict[str, float]]:
    runner = QUERY_RUNNERS.get(query)
    if not runner:
        print(f"[error] No Triton runner found for {query}", file=sys.stderr)
        return []

    device = torch.device("cuda") if torch.cuda.is_available() else None
    if not device:
        print("[error] No CUDA device available for Triton run", file=sys.stderr)
        return []

    # Run the query
    # Note: We use synthetic data generation inside the runner if no data is passed.
    # This matches the behavior of the microbenchmark comparison.
    # For exact data matching, one would need to load the same SSB files.
    try:
        results = runner(
            num_items=args.num_items,
            device=device,
            seed=args.seed,
            block_threads=args.block_threads,
            items_per_thread=args.items_per_thread,
            num_trials=args.num_trials
        )
        return results
    except Exception as e:
        print(f"[error] Triton run failed: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        return []


def main():
    parser = argparse.ArgumentParser(description="Compare CUDA SSB benchmarks with Triton implementations")
    parser.add_argument("query", choices=QUERY_RUNNERS.keys(), help="Query to run (e.g. q11)")
    parser.add_argument("--cuda-bin", default=None, help="Path to the CUDA query binary (default: bin/ssb/<query>)")
    parser.add_argument("--skip-cuda", action="store_true", help="Only run the Triton benchmark")
    parser.add_argument("--num-items", type=int, default=1 << 18, help="Number of items (for synthetic data generation)")
    parser.add_argument("--num-trials", type=int, default=3)
    parser.add_argument("--block-threads", type=int, default=128)
    parser.add_argument("--items-per-thread", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    # Determine CUDA binary path
    cuda_bin = args.cuda_bin
    if cuda_bin is None:
        cuda_bin = f"bin/ssb/{args.query}"

    cuda_results = []
    if not args.skip_cuda:
        cuda_results = _run_cuda(args.query, cuda_bin, args.num_trials)

    triton_results = _run_triton(args.query, args)

    for row in cuda_results + triton_results:
        print(json.dumps(row))

if __name__ == "__main__":
    main()
