"""Public surface for the Triton reimplementation of Crystal primitives."""

from .load_store import block_load, block_store
from .predicates import (
    block_pred_eq,
    block_pred_gt,
    block_pred_gte,
    block_pred_lt,
    block_pred_lte,
    block_pred_or,
    block_pred_and,
    init_flags,
)
from .reduce import block_sum
from .hash_join import (
    allocate_hash_table,
    build_pht,
    build_pht_kv,
    probe_pht,
    probe_pht_kv,
)

__all__ = [
    "block_load",
    "block_store",
    "block_sum",
    "block_pred_lt",
    "block_pred_gt",
    "block_pred_lte",
    "block_pred_gte",
    "block_pred_eq",
    "block_pred_and",
    "block_pred_or",
    "init_flags",
    "allocate_hash_table",
    "build_pht",
    "build_pht_kv",
    "probe_pht",
    "probe_pht_kv",
]
