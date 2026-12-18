"""Retrieval throughput and latency benchmark. Free: no LLM, no network."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

from .metrics import percentile


def retrieval_benchmark(retriever, queries: list[str], threads: tuple[int, ...] = (1, 4), repeats: int = 5) -> dict:
    """Run every query `repeats` times at each thread count. Returns QPS per thread count and latency percentiles (ms)."""
    work = [q for _ in range(repeats) for q in queries]
    for q in queries[:2]:
        retriever.retrieve(q)                       # warm-up so the first call's setup cost is not counted
    out: dict = {"queries": len(work), "qps": {}, "latency_ms": {}}
    for n in threads:
        lat: list[float] = []

        def one(q: str) -> None:
            t = time.perf_counter()
            retriever.retrieve(q)
            lat.append((time.perf_counter() - t) * 1000)

        t0 = time.perf_counter()
        if n == 1:
            for q in work:
                one(q)
        else:
            with ThreadPoolExecutor(max_workers=n) as ex:
                list(ex.map(one, work))
        wall = time.perf_counter() - t0
        out["qps"][n] = round(len(work) / wall, 1)
        out["latency_ms"][n] = {"p50": round(percentile(lat, 50), 2), "p95": round(percentile(lat, 95), 2), "p99": round(percentile(lat, 99), 2)}
    return out
