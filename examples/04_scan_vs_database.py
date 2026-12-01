"""When does a vector database beat a plain scan?

Study result (768-d vectors, one machine): below ~25K documents an exact numpy scan
is as fast as a database; somewhere between 25K and 50K the database pulls ahead.
At 1M: Qdrant 4.5 ms vs full scan 72.5 ms, with Qdrant matching the exact top 10
98.2-99.6% of the time. See results/scale1m_local_benchmark.json.

This script measures the scan side on your machine so you can find your own crossover.
"""
import time

import numpy as np


def exact_top10(matrix, query):
    scores = matrix @ query
    idx = np.argpartition(-scores, 10)[:10]
    return idx[np.argsort(-scores[idx])]


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    for n in (5_000, 25_000, 50_000, 100_000, 1_000_000):
        m = rng.standard_normal((n, 768), dtype=np.float32)
        m /= np.linalg.norm(m, axis=1, keepdims=True)
        q = m[0]
        times = []
        for _ in range(30):
            t = time.perf_counter()
            exact_top10(m, q)
            times.append((time.perf_counter() - t) * 1e3)
        print(f"{n:>9,} docs  scan p95 {np.percentile(times, 95):7.2f} ms")
