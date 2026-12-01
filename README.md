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
| `examples/05_paired_bootstrap.py` | How two setups were compared on the same questions | Reranker vs merged: −0.058, 95% CI [−0.107, −0.008] |

Examples 01, 04 and 05 run locally with no setup (04 needs ~3 GB RAM). 02 needs a local Qdrant. 03 writes a tiny namespace to turbopuffer (needs `TURBOPUFFER_API_KEY`, costs fractions of a cent).

## Decision guide (`skill/rag-decision-guide/SKILL.md`)
All findings as one decision guide: which search to use at which corpus size, what to skip, cost per 100K questions, and what was not tested.
It's written as an agent skill, so you can drop it into Claude Code (or any agent) and ask it to design or review a RAG setup with these numbers.

## Result files (`results/`)
| File | Run |
|---|---|
| `qdrant_1m_indexed_filter.json` | Qdrant 1.20.1, 1M docs, 867 filtered queries, indexed vs unindexed |
| `turbopuffer_1m_cloud_benchmark.json` | turbopuffer at 1M docs: recall vs exact, server/wall latency, cold start |
| `scale1m_local_benchmark.json` | Qdrant vs exact scan from 5K to 1M |
| `scale1m_quality_summary.json` | Ranking quality at 1M, with and without source filter |
| `scale1m_answers_summary.json` | Answer accuracy at 1M (Plain / 3-step chain / pick 5 of 20) |
| `bright100k_reranker_summary.json` | mxbai-rerank-large-v2 over hybrid top 50, 117 BRIGHT questions |

## Datasets
Five public retrieval datasets, mixed into one 1,000,000-document pile. Each is pinned to an exact Hugging Face revision.

| Dataset | What it is | Docs used | Questions | License | Source |
|---|---|---:|---:|---|---|
| SciFact | Science claims checked against paper abstracts | 5,183 | 300 | CC BY-SA 4.0 (BEIR) | [BeIR/scifact](https://huggingface.co/datasets/BeIR/scifact/tree/b3b5335604bf5ee3c4447671af975ea25143d4f5) · [original](https://github.com/allenai/scifact) · [paper](https://aclanthology.org/2020.emnlp-main.609/) |
| BRIGHT (Stack Overflow) | Hard questions that need reasoning to find the right doc | 100,000 | 117 | CC BY 4.0 | [xlangai/BRIGHT](https://huggingface.co/datasets/xlangai/BRIGHT/tree/8c3fa985016abc6b0e914d82dd01950e0669c0b7) · [site](https://brightbenchmark.github.io/) · [paper](https://arxiv.org/abs/2407.12883) |
| TREC-COVID | COVID-19 research papers | 171,332 | 50 | CC BY-SA 4.0 (BEIR) | [BeIR/trec-covid](https://huggingface.co/datasets/BeIR/trec-covid/tree/7e16fde3016c639c7f856e803f4bab92645562c4) |
| CQADupStack | StackExchange duplicate-question posts | 457,199 | 200 | CC BY-SA 4.0 (BEIR) | [BeIR/cqadupstack](https://huggingface.co/datasets/BeIR/cqadupstack/tree/e84b7220ce5a4e6c49aeb568983b0ec5a7584c2c) |
| CodeSearchNet (CoIR) | Code questions against function descriptions | 266,286 | 200 | not stated on the card; research use only | [CoIR-Retrieval/CodeSearchNet](https://huggingface.co/datasets/CoIR-Retrieval/CodeSearchNet/tree/25e0292562b7bee26dd9b2d83a03981795862c77) · [CoIR](https://github.com/CoIR-team/coir) |

Totals: 1,000,000 documents. BEIR: [beir-cellar/beir](https://github.com/beir-cellar/beir).
Note: in the pinned CoIR files the indexed documents are natural-language descriptions and the questions are code, the reverse of what the name suggests. We kept the published direction.

## Setup
- Model held fixed: Inkling 2 Mini (local, llama.cpp, RTX 5060). Embeddings: EmbeddingGemma, 768-d.
- Datasets: see the table above.
- Significance: paired bootstrap. Total cloud spend for the whole study: about $4.

## Limits
- One model, one machine, public datasets. Cloud latency includes network, so local vs cloud speed is not ranked.
- Freshness (changing data over time) and an "I don't know" gate were not tested.

Kalan Peace · [Read the paper](https://caeliai.com/research/is-rag-still-worth-it) · [caeliai.com](https://caeliai.com)
