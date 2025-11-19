# Crystal Triton Primitives

This package provides Triton reimplementations of the CUDA block primitives that live under `crystal/` (`BlockLoad`, `BlockStore`, predicate combinators, reductions, and selective hash-table build/probe helpers). The kernels are tuned for Ada/Lovelace-era GPUs (e.g., RTX 5090) but run on any CUDA device supported by Triton 3.x.

## Layout

```
python/triton/
  ├── crystal_triton/    # Triton kernels + high level helpers
  ├── run_examples.py    # Minimal driver showing how to call the primitives
  ├── requirements.txt   # torch + triton + pytest
  └── tests/             # Pytest-based validation of the kernels
```

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r python/triton/requirements.txt
python python/triton/run_examples.py --op reduce --num-items 1048576
```

The example runner allocates random tensors on the current CUDA device, launches the Triton kernels, and prints timing summaries in the same JSON style as the native CUDA harnesses.

## Testing

```bash
pytest python/triton/tests -q
```

Tests automatically skip when `torch.cuda.is_available()` is false, so you can still run them on a CPU-only dev box.

## CUDA vs Triton comparison

To compare the Triton primitives with the original CUDA hash-join harness:

```bash
make bin/ops/join
python python/triton/compare_join.py --cuda-bin bin/ops/join --num-factor 1048576 --num-dimension 65536 --num-trials 3
```

The script prints JSON rows with an `engine` field (`cuda` or `triton`) so you can feed the output into your existing analysis pipelines. Pass `--skip-cuda` to focus on the Triton path or tweak tiling parameters with `--block-threads`/`--items-per-thread`.

## Design notes

- Kernels mirror the CUDA structure: `BLOCK_THREADS` × `ITEMS_PER_THREAD` tiles with strided loads/stores, predicate fusion via logical AND/OR, warp-style reductions, and 2-slot hash-table layouts for key/value joins.
- Launch helpers derive Triton grids from the tile size so that tuning `BLOCK_THREADS`/`ITEMS_PER_THREAD` works the same way it does in Crystal.
- Hash tables are plain `torch.int32` buffers (keys only) or `torch.int32` pairs laid out as `[key0, value0, key1, value1, ...]`, enabling 64-bit packed loads during probes just like the CUDA version. Keys must be strictly positive (Crystal uses `0` as the empty-slot sentinel); remap any zero-valued keys before building the hash table.
- Keys must be strictly positive (Crystal uses `0` as the empty-slot sentinel); shift or remap domains before calling the build/probe helpers if your source data includes zeros.
- All wrappers accept optional `torch.cuda.Stream` handles so you can integrate the Triton primitives inside larger pipelines without additional synchronization.
