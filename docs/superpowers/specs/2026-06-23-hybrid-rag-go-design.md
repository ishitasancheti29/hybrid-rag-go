# Hybrid RAG Service + Eval Harness (Go) — Design

**Date:** 2026-06-23
**Status:** Approved (pending spec review)
**Repo:** `hybrid-rag-go`

## 1. Purpose

A portfolio-grade Retrieval-Augmented Generation service written in Go. It answers
questions over the **SciFact** corpus (a BEIR fact-verification dataset) using
**hybrid retrieval** — dense embeddings + BM25 fused with Reciprocal Rank Fusion
(RRF) — and returns an **LLM-generated answer with inline `[doc-id]` citations**.

It ships with a **standalone evaluation harness** that measures retrieval quality
against SciFact's human relevance judgments (qrels) and reports answer faithfulness
via an LLM judge. The eval harness is the distinguishing feature: it produces
defensible, human-labeled metrics rather than a demo-only result.

### Goals
- Own RAG end-to-end in Go (rare, differentiating) with real, citeable metrics.
- Implement BM25 and the evaluation metrics from scratch to demonstrate depth.
- Be runnable as a single static binary with minimal external dependencies.

### Non-goals (YAGNI — explicitly out of scope)
- No pgvector/Qdrant/Docker (in-memory index is correct at this scale).
- No web UI, no auth, no multi-corpus support, no document chunking pipeline
  (SciFact documents are abstract-sized and fit in context as-is).

## 2. Corpus & Evaluation Data

- **Dataset:** BEIR / **SciFact** (~5,000 documents, ~300 test queries, with
  `qrels` relevance judgments). Laptop-friendly; supports answers-with-citations
  because each claim maps to supporting/refuting evidence abstracts.
- **Loader** reads the standard BEIR layout: `corpus.jsonl`, `queries.jsonl`,
  `qrels/test.tsv`.

## 3. Architecture

Single Go module with three entrypoints and focused internal packages.

```
cmd/server    HTTP API: POST /query, GET /search, GET /healthz
cmd/eval      eval harness CLI: prints metrics table, writes JSON + markdown report
cmd/ingest    one-time: load SciFact, embed corpus, build indexes, persist to disk

internal/corpus      SciFact loader (docs, queries, qrels)
internal/embed       Embedder interface; OpenAI impl + on-disk embedding cache
internal/index/dense in-memory flat cosine index (behind VectorStore interface)
internal/index/bm25  BM25 scoring implemented from scratch (tf, idf, length norm)
internal/retrieve    RRF fusion + top-k; the Retriever interface (3 modes)
internal/answer      LLM answer generation + citation assembly
internal/eval        precision@k, recall@k, nDCG@k, faithfulness judge
internal/llm         LLM client interface (provider-agnostic); OpenAI/Anthropic impls
```

### Key design decisions
- **Vector store: in-memory flat cosine index**, not pgvector. ~5k docs → brute-force
  cosine is <10ms and is the right engineering choice here. Hidden behind a
  `VectorStore` interface so a pgvector/Qdrant backend is a one-file swap later
  (documented in README as "scales to pgvector").
- **BM25 from scratch** (~60 lines): term frequency, inverse document frequency,
  document-length normalization (k1=1.2, b=0.75 defaults). No search library.
- **Embeddings:** OpenAI `text-embedding-3-small` over HTTP, **cached to disk**
  (keyed by content hash) so re-runs are free (~$0.01 one-time for the corpus).
  Behind an `Embedder` interface for swappability.
- **LLM (answer + judge):** provider-agnostic `llm.Client` interface. Default
  `gpt-4o-mini`; swappable to Claude Haiku via config. Used for answer generation
  and, separately, for the faithfulness judge.

## 4. Data Flow — `POST /query`

1. Embed the query → dense top-N candidates.
2. In parallel, BM25 top-N candidates.
3. **RRF fusion** of the two ranked lists → single ranked list → take top-k.
4. Build a grounded prompt from the top-k evidence documents.
5. LLM generates an answer that cites evidence as `[doc-id]`.
6. Response: `{ answer, citations: [doc-id...], retrieved: [{id, score, title}] }`.

`GET /search` returns step 3 only (ranked results, no LLM) for inspection/eval.

### RRF formula
`score(d) = Σ_over_lists 1 / (k_rrf + rank_list(d))`, with `k_rrf = 60` (standard).

## 5. Evaluation Harness (the differentiator)

### Layer 1 — Retrieval quality (rigorous, human-labeled)
Run every SciFact test query through each mode — **BM25-only**, **dense-only**,
**hybrid(RRF)** — and compute against qrels:
- **precision@5**, **recall@10**, **nDCG@10** (nDCG implemented from scratch).

Output: a comparison table (stdout) + a markdown/JSON report. This yields the
defensible resume number, e.g. "hybrid improved nDCG@10 from 0.71 → 0.83 vs BM25."

### Layer 2 — Answer faithfulness (sampled)
For ~30 generated answers, an LLM judge labels each answer claim as supported /
unsupported by its cited document. Report "% of answer claims backed by a cited
doc." Clearly labeled as a sampled, LLM-judged metric — honest framing.

## 6. Error Handling

- Embedding/LLM API calls: retry with backoff (3 attempts); on persistent failure
  return a clean error. The eval harness continues and reports coverage (how many
  queries succeeded) rather than aborting.
- Empty retrieval: the answer layer returns "insufficient evidence to answer"
  instead of hallucinating — a deliberate faithfulness property to highlight.
- Missing/invalid dataset files: `cmd/ingest` fails fast with a clear message.

## 7. Testing

- **Unit (no network):**
  - BM25 scoring on a tiny hand-computed fixture corpus (assert exact scores).
  - RRF fusion ordering on crafted rank lists.
  - nDCG/precision/recall math against a known textbook example.
- **Integration (deterministic, no API):** ingest→search on a 20-doc subset using
  a stubbed `Embedder` and stubbed `llm.Client`, runnable in CI.
- API keys are never required for `go test`.

## 8. Repository Layout & Tooling

- Single Go module (`go 1.25`), `cmd/` + `internal/` layout above.
- `Makefile`: `ingest`, `serve`, `eval`, `test`.
- `README.md`: architecture diagram, how to run, **results table**, and the
  "scales to pgvector" note. The results table is the centerpiece for recruiters.
- Config via env vars (`LLM_PROVIDER`, `OPENAI_API_KEY` / `ANTHROPIC_API_KEY`,
  model name, `k`, `k_rrf`).

## 9. Resume Bullet (fill X/Y/Z from a real run)

> **Hybrid RAG Service with Eval Harness (Go)** — Built a RAG API combining dense +
> BM25 retrieval via Reciprocal Rank Fusion with LLM-generated, citation-grounded
> answers. Implemented BM25 and the evaluation metrics from scratch; on BEIR/SciFact,
> hybrid retrieval improved **nDCG@10 from X to Y** over BM25-only, with **Z% answer
> faithfulness** under an LLM judge.

## 10. Implementation Order (high level)

1. `corpus` loader + tiny fixtures.
2. `bm25` index + unit tests.
3. `embed` (OpenAI + disk cache) + `dense` index.
4. `retrieve` (RRF) + `eval` metrics + unit tests.
5. `cmd/ingest`, then `cmd/eval` → produce the Layer-1 results table.
6. `llm` client + `answer` layer + `cmd/server` (`/query`, `/search`).
7. Faithfulness judge (Layer-2 eval).
8. README with results, Makefile, integration test.

Each step is independently runnable; the resume-critical metrics exist after step 5.
