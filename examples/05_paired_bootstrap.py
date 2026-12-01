"""How we compared two retrieval setups on the same questions: paired bootstrap.

Each question is scored under both setups (e.g. nDCG@10). We resample questions
with replacement and take the 95% interval of the mean difference. Pairing matters:
hard questions are hard for both setups, so comparing per question removes that noise.

This is the exact function from the study. The demo prints the real result for
"reranked merged top 50" minus "merged top 10" on 117 BRIGHT questions.
"""
import json
from pathlib import Path

import numpy as np


def paired_bootstrap(a, b, repetitions=10000, seed=42):
    a, b = np.asarray(a), np.asarray(b)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(a), size=(repetitions, len(a)))
    deltas = (a[draws] - b[draws]).mean(axis=1)
    return {"mean_delta": float((a - b).mean()),
            "ci95": [float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))],
            "wins": int((a > b).sum()), "losses": int((a < b).sum()), "ties": int((a == b).sum())}


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    base = rng.uniform(0, 0.5, 117)
    print("toy example:", paired_bootstrap(base + rng.normal(-0.05, 0.1, 117), base))

    summary = json.loads((Path(__file__).parents[1] / "results/bright100k_reranker_summary.json").read_text())
    real = summary["paired_ndcg10"]["mxbai_rrf50_minus_rrf_top10"]
    print("study result (reranker minus merged):",
          f"mean {real['mean_delta']:+.3f}, 95% CI [{real['ci95'][0]:+.3f}, {real['ci95'][1]:+.3f}],",
          f"wins {real['wins']} / losses {real['losses']} / ties {real['ties']}")
