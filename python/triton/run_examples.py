"""Tiny driver showcasing the Triton primitives."""

from __future__ import annotations

import argparse
import json
import time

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


def _require_cuda():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device is required to run the Triton examples")
    torch.cuda.init()


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _time(func):
    start = time.perf_counter()
    func()
    _sync()
    end = time.perf_counter()
    return (end - start) * 1e3


def run_load(args):
    data = torch.randn(args.num_items, device="cuda", dtype=torch.float32)
    ms = _time(lambda: block_load(data,
                                  block_threads=args.block_threads,
                                  items_per_thread=args.items_per_thread))
    print(json.dumps({"op": "load", "ms": ms}))


def run_store(args):
    data = torch.randn(args.num_items, device="cuda", dtype=torch.float32)
    out = torch.empty_like(data)
    ms = _time(lambda: block_store(data,
                                   out,
                                   block_threads=args.block_threads,
                                   items_per_thread=args.items_per_thread))
    print(json.dumps({"op": "store", "ms": ms}))


def run_pred(args):
    data = torch.randn(args.num_items, device="cuda", dtype=torch.float32)
    ms = _time(lambda: block_pred_lt(data,
                                     args.compare,
                                     block_threads=args.block_threads,
                                     items_per_thread=args.items_per_thread))
    print(json.dumps({"op": "pred_lt", "ms": ms}))


def run_reduce(args):
    data = torch.randn(args.num_items, device="cuda", dtype=torch.float32)
    ms = _time(lambda: block_sum(data,
                                 block_threads=args.block_threads,
                                 items_per_thread=args.items_per_thread))
    print(json.dumps({"op": "reduce", "ms": ms}))


def run_join(args):
    keys = torch.randint(args.keys_min, args.keys_min + args.hash_size, (args.num_items,), device="cuda", dtype=torch.int32)
    values = torch.arange(args.num_items, device="cuda", dtype=torch.int32)
    flags = torch.ones_like(keys)
    table = allocate_hash_table(args.hash_size, with_values=args.with_values)

    def _build():
        if args.with_values:
            build_pht_kv(keys,
                         values,
                         table,
                         selection_flags=flags,
                         keys_min=args.keys_min,
                         block_threads=args.block_threads,
                         items_per_thread=args.items_per_thread)
        else:
            build_pht(keys,
                      table,
                      selection_flags=flags,
                      keys_min=args.keys_min,
                      block_threads=args.block_threads,
                      items_per_thread=args.items_per_thread)

    build_ms = _time(_build)

    def _probe():
        if args.with_values:
            probe_pht_kv(keys,
                         table,
                         selection_flags=flags,
                         keys_min=args.keys_min,
                         block_threads=args.block_threads,
                         items_per_thread=args.items_per_thread)
        else:
            probe_pht(keys,
                      table,
                      selection_flags=flags,
                      keys_min=args.keys_min,
                      block_threads=args.block_threads,
                      items_per_thread=args.items_per_thread)

    probe_ms = _time(_probe)
    print(json.dumps({"op": "join", "time_build": build_ms, "time_probe": probe_ms}))


def main():
    parser = argparse.ArgumentParser(description="Crystal Triton primitive demo")
    parser.add_argument("--op", choices=["load", "store", "pred", "reduce", "join"], required=True)
    parser.add_argument("--num-items", type=int, default=1 << 20)
    parser.add_argument("--block-threads", type=int, default=128)
    parser.add_argument("--items-per-thread", type=int, default=4)
    parser.add_argument("--compare", type=float, default=0.0)
    parser.add_argument("--hash-size", type=int, default=1 << 20)
    parser.add_argument("--keys-min", type=int, default=0)
    parser.add_argument("--with-values", action="store_true")
    args = parser.parse_args()

    _require_cuda()

    dispatch = {
        "load": run_load,
        "store": run_store,
        "pred": run_pred,
        "reduce": run_reduce,
        "join": run_join,
    }
    dispatch[args.op](args)


+if __name__ == "__main__":
+    main()
