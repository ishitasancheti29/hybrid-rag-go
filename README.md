# hybrid-rag-go

Hybrid RAG service in Go: dense + BM25 retrieval fused with Reciprocal Rank
Fusion, LLM answers with citations, and a from-scratch eval harness on
BEIR/SciFact.

## Results
_(populated by `make eval` — see Task 14)_

## Run
1. Download SciFact into `./data/scifact` (corpus.jsonl, queries.jsonl, qrels/test.tsv).
2. `export OPENAI_API_KEY=...`
3. `make ingest && make eval && make serve`
