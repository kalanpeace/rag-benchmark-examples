"""Write and query a turbopuffer namespace with a source filter.

Same calls the study made at 1,000,000 documents (768-d EmbeddingGemma vectors).
Study result: filtering by source raised nDCG@10 0.616 -> 0.659 on turbopuffer;
top-10 agreement with exact search 95.6% (Qdrant local: 99.6%) with the same ranking quality.
Cost of the 1M tests: $3.11. See results/turbopuffer_1m_cloud_benchmark.json.

pip install turbopuffer ; export TURBOPUFFER_API_KEY=...  (never hard-code it)
"""
import os
import time

import turbopuffer

SCHEMA = {"vector": {"type": "[768]f32", "ann": True}, "dataset": {"type": "string", "filterable": True}}


def namespace(name, region="gcp-us-east4"):
    client = turbopuffer.Turbopuffer(api_key=os.environ["TURBOPUFFER_API_KEY"], region=region)
    return client.namespace(name)


def upsert(ns, ids, vectors, datasets, first_batch=False):
    kwargs = {"upsert_columns": {"id": ids, "vector": vectors, "dataset": datasets},
              "distance_metric": "cosine_distance"}
    if first_batch:
        kwargs["schema"] = SCHEMA
    return ns.write(**kwargs)


def search(ns, vector, dataset=None, top_k=10):
    kwargs = {"rank_by": ("vector", "ANN", vector), "top_k": top_k, "include_attributes": False}
    if dataset:
        kwargs["filters"] = ("dataset", "Eq", dataset)
    start = time.perf_counter()
    response = ns.query(**kwargs)
    wall_ms = (time.perf_counter() - start) * 1e3
    # Server time vs wall time: the study saw ~17 ms on their side, ~81 ms from our machine,
    # and ~617 ms for the first query after an hour idle. Report both.
    return response, wall_ms


if __name__ == "__main__":
    import random
    ns = namespace("rag-benchmark-examples-demo")
    vecs = [[random.gauss(0, 1) for _ in range(768)] for _ in range(4)]
    upsert(ns, [1, 2, 3, 4], vecs, ["scifact", "scifact", "bright", "nq"], first_batch=True)
    response, wall = search(ns, vecs[0], dataset="scifact")
    print(f"{len(response.rows)} rows, {wall:.1f} ms wall, server {response.performance}")
