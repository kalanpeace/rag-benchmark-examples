"""Filtered search on Qdrant: why the payload index matters.

Study result (Qdrant 1.20.1, 1,000,000 docs, 867 filtered questions, local, $0):
  unfiltered p95                4.2 ms
  filter, no payload index      219.1 ms p95
  filter + keyword index        8.5 ms p95   (nDCG@10 unchanged: 0.6446)
See results/qdrant_1m_indexed_filter.json.

Needs a running Qdrant (docker run -p 6333:6333 qdrant/qdrant) and a collection
whose points carry a "dataset" payload. Standard library only.
"""
import json
import statistics
import time
import urllib.request

QDRANT = "http://localhost:6333"
COLLECTION = "docs"


def call(method, path, body=None):
    req = urllib.request.Request(QDRANT + path, method=method, data=json.dumps(body).encode() if body else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read())


def create_keyword_index(field="dataset"):
    # The one line of setup.
    return call("PUT", f"/collections/{COLLECTION}/index?wait=true", {"field_name": field, "field_schema": "keyword"})


def filtered_search(vector, dataset, limit=10):
    body = {"query": vector, "limit": limit,
            "filter": {"must": [{"key": "dataset", "match": {"value": dataset}}]}}
    return call("POST", f"/collections/{COLLECTION}/points/query", body)


def p95_ms(vectors, dataset):
    times = []
    for v in vectors:
        t = time.perf_counter()
        filtered_search(v, dataset)
        times.append((time.perf_counter() - t) * 1e3)
    return statistics.quantiles(times, n=100)[94]


if __name__ == "__main__":
    import random
    dim = call("GET", f"/collections/{COLLECTION}")["result"]["config"]["params"]["vectors"]["size"]
    queries = [[random.gauss(0, 1) for _ in range(dim)] for _ in range(200)]
    print("before index p95 ms:", round(p95_ms(queries, "scifact"), 2))
    print(create_keyword_index())
    print("after index  p95 ms:", round(p95_ms(queries, "scifact"), 2))
