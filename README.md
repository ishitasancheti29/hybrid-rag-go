# hybrid-rag-go

A hybrid Retrieval-Augmented Generation (RAG) service in Go, with a
from-scratch evaluation harness. Dense (embedding) retrieval and BM25 keyword
retrieval are fused with Reciprocal Rank Fusion (RRF); an LLM produces answers
that cite their sources; and a two-layer eval harness reports retrieval quality
(precision@k / recall@k / nDCG@k) and answer faithfulness on BEIR/SciFact.

No third-party search or vector libraries — BM25, cosine similarity, RRF, and
every eval metric are implemented by hand.

## Architecture

```
                 ┌────────────┐
   corpus ─────▶ │   ingest   │ embeds docs (cached on disk by content hash)
                 └────────────┘
                        │
                 ┌──────▼───────────────────────────────────┐
                 │                engine                     │
                 │  ┌────────┐   ┌─────────┐   ┌──────────┐  │
   query ──────▶ │  │ BM25   │   │ dense   │   │   RRF    │  │
                 │  │ (kw)   │   │ (cosine)│   │  fusion  │  │
                 │  └────────┘   └─────────┘   └──────────┘  │
                 └──────┬───────────────────────────┬────────┘
                        │ retrieved docs            │ retrieved docs
                 ┌──────▼──────┐             ┌──────▼──────┐
                 │   eval      │             │   answer    │ LLM answer
                 │  metrics    │             │ + citations │ with [docID] cites
                 └─────────────┘             └─────────────┘
```

| Package | Responsibility |
|---|---|
| `internal/corpus` | Load SciFact docs, queries, and qrels (relevance judgments). |
| `internal/index/bm25` | Hand-written BM25 keyword index (TF saturation, IDF, length norm). |
| `internal/embed` | Embedder interface + OpenAI impl + disk cache (by SHA-256 of text). |
| `internal/index/dense` | Flat cosine vector store behind a `VectorStore` interface. |
| `internal/retrieve` | Reciprocal Rank Fusion of ranked lists. |
| `internal/engine` | Wires BM25 + dense + RRF into bm25/dense/hybrid retrieval modes. |
| `internal/eval` | precision@k, recall@k, nDCG@k, and LLM-judge faithfulness. |
| `internal/llm` | LLM client interface + OpenAI chat impl. |
| `internal/answer` | Builds evidence prompt, generates cited answers, parses citations. |
| `cmd/ingest` | Validates dataset and warms the embedding cache. |
| `cmd/eval` | Runs all modes, prints the metrics table, writes `data/results.md`. |
| `cmd/server` | HTTP API: `POST /query`, `GET /search?q=`, `GET /healthz`. |

All retrieval logic is exercised by unit + integration tests that run with **no
network and no API key** (deterministic stubs stand in for OpenAI), so
`go test ./...` is fully offline.

## Results

_Populated by `make eval` once the dataset and an API key are available.
Replace the table below with the contents of `data/results.md`._

| mode | precision@5 | recall@10 | nDCG@10 |
|---|---|---|---|
| bm25 | _tbd_ | _tbd_ | _tbd_ |
| dense | _tbd_ | _tbd_ | _tbd_ |
| hybrid | _tbd_ | _tbd_ | _tbd_ |

## Run

1. Download SciFact from the BEIR release into `./data/scifact`
   (`corpus.jsonl`, `queries.jsonl`, `qrels/test.tsv`).
2. Set your API key:
   - bash: `export OPENAI_API_KEY=...`
   - PowerShell: `$env:OPENAI_API_KEY="..."`
3. `make ingest` — embeds the corpus and warms the on-disk cache.
4. `make eval` — prints the metrics table and writes `data/results.md`.
5. `make serve` — starts the HTTP API on `:8080`.

### Example requests

```bash
curl "localhost:8080/search?q=does+aspirin+reduce+fever"
curl -X POST localhost:8080/query \
  -H 'content-type: application/json' \
  -d '{"query":"does aspirin reduce fever"}'
```

## Testing

```bash
make test   # go test ./...  — offline, no API key required
```
