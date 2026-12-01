# RAG benchmark: code examples and results

Code examples and the real result files behind **[Is RAG Still Worth It? A 1-Million-Document Stress Test](https://caeliai.com/research/is-rag-still-worth-it)**.
The paper is the main write-up. This repo is the short version for engineers: the calls we made and the numbers we got.

## The results in four lines
1. **Keyword search did most of the work.** No search 142 → keyword 217 right of 300 (SciFact). Vectors + reranker on top: 215.
2. **A vector database pays off past ~25–50K docs.** At 1M: Qdrant 4.5 ms vs exact scan 72.5 ms, top-10 match 98.2–99.6%.
3. **Most add-ons gave nothing or hurt.** Reranker on hard questions: nDCG@10 0.212 → 0.154, +9.5 s. Smaller chunks: 0.212 → 0.184.
4. **Let the model pick 5 of 20 sources.** 72 → 94 fully correct of 139 at 1M docs, one call, ties a 3-step chain at under half the cost.

## Examples
| File | What it shows | Result it backs |
|---|---|---|
| `examples/01_hybrid_rrf.py` | Keyword + vector merge (RRF, k=60), the exact function used | Merged ranked best on BRIGHT hard: 0.212 |
| `examples/02_qdrant_payload_index.py` | Filtered search before/after a keyword payload index | 219 ms → 8.5 ms p95 at 1M, ranking unchanged |
| `examples/03_turbopuffer_filtered_query.py` | Schema, write, ANN query with a source filter | Filter: nDCG@10 0.616 → 0.659 at 1M; $3.11 total |
| `examples/04_scan_vs_database.py` | Exact numpy scan latency by corpus size | Scan is fine under ~25K docs |

Examples 02 and 04 run locally. 03 writes a tiny namespace to turbopuffer (needs `TURBOPUFFER_API_KEY`, costs fractions of a cent).

## Result files (`results/`)
| File | Run |
|---|---|
| `qdrant_1m_indexed_filter.json` | Qdrant 1.20.1, 1M docs, 867 filtered queries, indexed vs unindexed |
| `turbopuffer_1m_cloud_benchmark.json` | turbopuffer at 1M docs: recall vs exact, server/wall latency, cold start |
| `scale1m_local_benchmark.json` | Qdrant vs exact scan from 5K to 1M |
| `scale1m_quality_summary.json` | Ranking quality at 1M, with and without source filter |
| `scale1m_answers_summary.json` | Answer accuracy at 1M (Plain / 3-step chain / pick 5 of 20) |
| `bright100k_reranker_summary.json` | mxbai-rerank-large-v2 over hybrid top 50, 117 BRIGHT questions |

## Setup
- Model held fixed: Inkling 2 Mini (local, llama.cpp, RTX 5060). Embeddings: EmbeddingGemma, 768-d.
- Datasets: SciFact, BRIGHT (Stack Overflow), TREC-COVID, CQADupStack, CodeSearchNet, mixed up to 1,000,000 docs.
- Significance: paired bootstrap. Total cloud spend for the whole study: about $4.

## Limits
- One model, one machine, public datasets. Cloud latency includes network, so local vs cloud speed is not ranked.
- Freshness (changing data over time) and an "I don't know" gate were not tested.

Kalan Peace · [caeliai.com/research](https://caeliai.com/research)
