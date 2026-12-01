"""Merge keyword (BM25) and vector results with Reciprocal Rank Fusion.

This is the exact fusion used in the study (k=60). On 117 hard BRIGHT questions
at 100K documents, merged search ranked best (nDCG@10 0.212) vs keyword 0.168,
vector 0.115, and merged-then-reranked 0.154. See results/bright100k_reranker_summary.json.
"""
from collections import Counter


def rrf(rankings, k=60, top_k=None):
    """Fuse ranked lists of doc IDs. Ties break on doc ID so results are deterministic."""
    scores = Counter()
    for ranking in rankings:
        for rank, doc in enumerate(dict.fromkeys(map(str, ranking)), 1):
            scores[doc] += 1.0 / (k + rank)
    fused = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return fused if top_k is None else fused[:top_k]


if __name__ == "__main__":
    keyword = ["d3", "d1", "d7", "d2"]
    vector = ["d1", "d9", "d3", "d4"]
    for doc, score in rrf([keyword, vector], top_k=5):
        print(f"{doc}  {score:.5f}")
