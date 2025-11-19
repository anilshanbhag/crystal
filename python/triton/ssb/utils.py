"""Shared utilities for SSB queries."""

from __future__ import annotations

import time
from typing import Tuple

import torch

def require_cuda() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA device is required to run the Triton SSB queries")
    torch.cuda.init()
    return torch.device("cuda", torch.cuda.current_device())


def time_ms(func) -> float:
    torch.cuda.synchronize()
    start = time.perf_counter()
    func()
    torch.cuda.synchronize()
    end = time.perf_counter()
    return (end - start) * 1e3


def generate_lo_data(num_items: int, device: torch.device, seed: int = 0) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate synthetic LO columns: orderdate, discount, quantity, extendedprice.
    
    Used for Q1.x queries.
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Orderdate range: 19920101 to 19981230 roughly
    # Q1.1 filters: 19930000-19940000
    # Q1.2 filters: 19940101-19940131
    # Q1.3 filters: 19940204-19940210
    # We'll generate a range that covers these.
    orderdate = torch.randint(19920000, 19990000, (num_items,), dtype=torch.int32, device=device)
    
    discount = torch.randint(0, 10, (num_items,), dtype=torch.int32, device=device)
    quantity = torch.randint(1, 50, (num_items,), dtype=torch.int32, device=device)
    extendedprice = torch.arange(1, num_items + 1, dtype=torch.int32, device=device)
    return orderdate, discount, quantity, extendedprice


def generate_ssb_data(num_items: int, device: torch.device, seed: int = 0) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """Generate synthetic data for all SSB queries (LineOrder, Part, Supplier, Customer, Date)."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Dimensions
    s_len = max(100, num_items // 100)
    p_len = max(100, num_items // 100)
    c_len = max(100, num_items // 100)
    d_len = 2556 # 7 years

    # Supplier
    s_suppkey = torch.arange(1, s_len + 1, dtype=torch.int32, device=device)
    s_region = torch.randint(0, 5, (s_len,), dtype=torch.int32, device=device)
    s_nation = torch.randint(0, 25, (s_len,), dtype=torch.int32, device=device)
    s_city = torch.randint(0, 250, (s_len,), dtype=torch.int32, device=device)

    # Part
    p_partkey = torch.arange(1, p_len + 1, dtype=torch.int32, device=device)
    p_brand1 = torch.randint(0, 1000, (p_len,), dtype=torch.int32, device=device)
    p_category = torch.randint(0, 25, (p_len,), dtype=torch.int32, device=device)
    p_mfgr = torch.randint(0, 5, (p_len,), dtype=torch.int32, device=device)

    # Customer
    c_custkey = torch.arange(1, c_len + 1, dtype=torch.int32, device=device)
    c_region = torch.randint(0, 5, (c_len,), dtype=torch.int32, device=device)
    c_nation = torch.randint(0, 25, (c_len,), dtype=torch.int32, device=device)
    c_city = torch.randint(0, 250, (c_len,), dtype=torch.int32, device=device)

    # Date
    d_datekey = torch.arange(19920101, 19920101 + d_len, dtype=torch.int32, device=device)
    d_year = torch.randint(1992, 1999, (d_len,), dtype=torch.int32, device=device)
    d_yearmonthnum = torch.randint(199201, 199812, (d_len,), dtype=torch.int32, device=device)

    # LineOrder
    lo_orderdate = d_datekey[torch.randint(0, d_len, (num_items,), device=device)]
    lo_partkey = p_partkey[torch.randint(0, p_len, (num_items,), device=device)]
    lo_suppkey = s_suppkey[torch.randint(0, s_len, (num_items,), device=device)]
    lo_custkey = c_custkey[torch.randint(0, c_len, (num_items,), device=device)]
    lo_revenue = torch.randint(1, 10000, (num_items,), dtype=torch.int32, device=device)
    lo_supplycost = torch.randint(1, 5000, (num_items,), dtype=torch.int32, device=device)

    lo = {
        "lo_orderdate": lo_orderdate,
        "lo_partkey": lo_partkey,
        "lo_suppkey": lo_suppkey,
        "lo_custkey": lo_custkey,
        "lo_revenue": lo_revenue,
        "lo_supplycost": lo_supplycost
    }
    p = {"p_partkey": p_partkey, "p_brand1": p_brand1, "p_category": p_category, "p_mfgr": p_mfgr}
    s = {"s_suppkey": s_suppkey, "s_region": s_region, "s_nation": s_nation, "s_city": s_city}
    c = {"c_custkey": c_custkey, "c_region": c_region, "c_nation": c_nation, "c_city": c_city}
    d = {"d_datekey": d_datekey, "d_year": d_year, "d_yearmonthnum": d_yearmonthnum}

    return lo, p, s, c, d


# Backwards compatibility for Q2
def generate_q2_data(num_items: int, device: torch.device, seed: int = 0):
    lo, p, s, c, d = generate_ssb_data(num_items, device, seed)
    return lo, p, s, d
