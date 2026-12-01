---
name: rag-decision-guide
description: >-
  Evidence-backed decision guide for designing, scaling, and budgeting RAG pipelines
  from 5,000 to 1,000,000 documents. Use when deciding between BM25, dense vectors,
  hybrid RRF, rerankers, in-memory scans vs vector databases (Qdrant, Chroma,
  turbopuffer), chunking, LLM candidate picking (Pick 5 of 20), quote verification,
  or estimating RAG latency and API/storage costs.
---

# RAG Decision Guide (From the 1-Million-Document Stress Test)

Use these rules when designing or reviewing retrieval-augmented generation (RAG) systems. Every rule below comes from the Caeliai `Inkling 2 Mini` 1M-document study (paper: https://caeliai.com/research/is-rag-still-worth-it ; result files in `results/`). Do not overstate unmeasured items as proven benchmarks.

## 1. Quick Architecture Recipe

```text
Question
  ├─ Corpus < ~25K docs   → Exact in-memory NumPy cosine scan + BM25 (skip vector DB)
  ├─ Corpus 25K–50K docs  → Measure both NumPy exact and Qdrant HNSW on your data
  └─ Corpus ≥ 50K–1M docs → Vector DB (Qdrant local HNSW or turbopuffer cloud)
                              └─ Always create a payload/attribute index on filtered fields (1M Qdrant: 219 ms → 8.5 ms p95)
  │
  ├─ Clear factual queries   → BM25 keyword search often captures the main gain (+25 pp)
  └─ Hard/mixed/code queries → Hybrid (BM25 + modern dense vectors via RRF k=60)
  │
  ├─ Skip cross-encoder rerankers by default (hurt SciFact, +3–9 s p95, OOM risk on 8 GB VRAM)
  └─ Keep whole documents where possible (naive smaller chunking C1 hurt BRIGHT Hybrid 0.212 → 0.184)
  │
  ▼ Top 20 candidates
LLM Pick Step (read top 20, keep best 5) → +15.8 pp verified accuracy vs plain top 5 at 1M
  │
  ▼ 5 passages
Answer Step (require doc IDs + exact quotes) → Run free deterministic string check on quotes
  │
  ▼ Gate
Add an explicit "I don't know / sufficient evidence?" gate before customer display (untested here)
```

## 2. Measured Rules of Thumb & Numbers

| Decision | Verified Finding | Evidence Scope / Caveat |
|---|---|---|
| **Do you need RAG at all?** | Local BM25 lifted `Inkling 2 Mini` from `142/300` (`47.3%`) to `217/300` (`72.3%`, `p = 2.8e-11`). | SciFact (`5,183` abstracts), `temperature = 0`. |
| **Keyword vs Vector on clean facts** | `EmbeddingGemma 2` beat BM25 in ranking (`0.851` vs `0.665` nDCG@10), yet both tied at **`226/300`** answers (`17` wins each, `p = 1.0`). | Hosted `Inkling 2 Mini`, `5` passages capped at `1,800` chars. |
| **Keyword vs Hybrid on hard queries** | Over `100K` Stack Overflow docs (`BRIGHT`), `BM25 + Gemma` RRF scored `0.212` vs `0.168` BM25 and `0.115` dense (`+0.043`, CI `[+0.012, +0.077]`). | Ranking (`nDCG@10`), not end-to-end answers. |
| **Should you add a reranker?** | **No by default.** `mxbai-large` (`0.822`) and `Jina v3.5` (`0.803`) scored below `Gemma` alone (`0.851`) on SciFact and added `3.2–9.1 s` at p95. On `BRIGHT` `100K`, `mxbai` reranking the Hybrid RRF top 50 scored `0.154` vs `0.212` for Hybrid RRF alone (`9.5 s` p95); reranking the Gemma top 50 scored `0.137`. Jina OOM'd on `8 GB` VRAM. | Hybrid-50 rerank: all `117` questions; Gemma-50 rerank: `114`. Ranking only, not answers. |
| **When does a vector DB pay off?** | Below `~25K` docs, NumPy exact (`0.68–1.98 ms`) matches/beats Qdrant (`2.00–2.10 ms`). Between `25K–50K`, Qdrant wins (`1.91 ms` vs `4.38 ms`) and stays `4.51 ms` at `1M` (`99.57%` exact overlap) vs NumPy `72.50 ms`. | Warm p95 top-10 lookup, `768d float32`. |
| **What breaks at `1M` mixed docs?** | Unfiltered cross-topic crowding: `57.1%` of SciFact's `1M` top 10 were intruders (`1,679` TREC-COVID hits), cutting BM25 accuracy `226 → 209/300` (`p = 0.006`). Pure-Python `FrozenBM25` also peaked at `17.95 GB` RAM (`5.05 s` cold). | Filter by source dataset; **index the filter field** (at `1M`, Qdrant's filtered warm p95 was `219.06 ms` unindexed vs `8.55 ms` with a `keyword` index on `dataset`; unfiltered `4.19 ms`; same nDCG@10). |
| **Best LLM layer at `1M` (`T9`)** | **Pick 5 of 20** hit **`94/139` (`67.6%`)** vs Plain top 5 **`72/139` (`51.8%`)** (`+15.8 pp`, `p = 0.0003`), tying 3-step `Combined` (`93/139`, `p = 1.0`) at `~$0.00054/q` (`1.96 s` prod p50) vs `$0.00152/q` (`10.45 s` p50). | `139` authored source-backed questions; blind model judge (`58/60` second-model agreement). |
| **Known reliability trap** | Extra LLM calls reduced `"I don't know"` abstentions on `15` no-gold questions: `7/15` Plain → `5/15` Check → `2/15` Pick → `1/15` Rewrite → `0/15` Combined. | Build a dedicated pre-answer abstention check before user-facing launch. |

## 3. Cost Estimation Guardrails

When budgeting for a user:
1. **Inference dominates the monthly bill:** At `100,000` questions/month (Nov 25, 2026 `Inkling 2 Mini` OpenRouter rates):
   - Plain top 5 (`$0.000165/q`) ≈ **`$16.50 / mo`**
   - Pick 5 of 20 (`$0.000536/q`) ≈ **`$53.61 / mo`**
   - Combined 3-step (`$0.001522/q` post-retry) ≈ **`$152.20 / mo`**
2. **Vector storage is smaller or free:** Local `Qdrant` costs `$0` software (`~3.35 GB` disk, `~13.5 GB` peak combined RSS at `1M × 768d`). Cloud `turbopuffer` has a `$16/mo` Launch floor (`$3.11` metered writes + queries for the `1M` test; `$1.02/mo` estimated storage).
3. **Quote checking is free:** Deterministic string normalization + substring checks caught formatting mismatches (`95.2%` normalized vs `68.8%` strict char-for-char in Pick) at `$0` API cost.

## 4. Boundaries (Do Not Overclaim)

- Tested only one small model (`Inkling 2 Mini`); stronger frontier models were not tested against the `68 → 88` reading ceiling.
- No human expert graded the `139` T9 answers (only `10` authored questions were human spot-checked pre-freeze).
- The indexed-payload `Qdrant` filter at `1M` (`8.55 ms` p95) and the `BRIGHT` Hybrid top-50 `mxbai` rerank (`0.154`) were measured later in `$0` offline follow-ups, each in its own session.
