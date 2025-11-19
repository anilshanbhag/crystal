import torch

from ssb.q11 import run_q11


def test_q11_smoke():
    device = torch.device("cuda") if torch.cuda.is_available() else None
    # Run a very small query to verify the pipeline works
    rows = run_q11(num_items=1024, device=device, seed=1, block_threads=64, items_per_thread=2, num_trials=1)
    assert isinstance(rows, list)
    assert len(rows) == 1
    r = rows[0]
    assert "engine" in r and r["engine"].startswith("triton-ssb-q11")
    assert "time_query" in r and r["time_query"] >= 0
    assert "revenue" in r and isinstance(r["revenue"], int)
