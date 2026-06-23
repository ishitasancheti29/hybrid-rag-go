# Hybrid RAG Service + Eval Harness (Go) — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a Go RAG service over BEIR/SciFact with hybrid retrieval (dense + BM25 + RRF), LLM answers with citations, and a from-scratch eval harness reporting precision@k / recall@k / nDCG@k plus answer faithfulness.

**Architecture:** Single Go module. Three entrypoints (`cmd/ingest`, `cmd/eval`, `cmd/server`) over focused `internal/` packages. In-memory indexes (flat cosine + hand-written BM25) behind interfaces. Embeddings via OpenAI with on-disk cache; LLM provider-agnostic.

**Tech Stack:** Go 1.25, stdlib `net/http`, OpenAI embeddings/LLM (or Anthropic), no third-party search/vector libraries.

## Global Constraints

- Go version floor: `go 1.25`.
- Module path: `github.com/ishitasancheti29/hybrid-rag-go` (rename if your GitHub login differs).
- No third-party retrieval libraries — BM25, cosine, RRF, and all eval metrics are implemented from scratch.
- `go test ./...` MUST pass with NO network access and NO API keys (use stubs).
- In-memory vector store hidden behind a `VectorStore` interface (swappable to pgvector later).
- Embeddings cached to disk by content hash; re-runs must not re-call the API.
- Conventional commit messages; commit after every task. No `Co-Authored-By` lines.

---

### Task 1: Project scaffold

**Files:**
- Create: `go.mod`
- Create: `.gitignore`
- Create: `Makefile`
- Create: `README.md`

**Interfaces:**
- Consumes: nothing.
- Produces: a buildable empty module; module path `github.com/ishitasancheti29/hybrid-rag-go`.

- [ ] **Step 1: Initialize the module and repo**

```bash
cd E:/Projects/hybrid-rag-go
git init
go mod init github.com/ishitasancheti29/hybrid-rag-go
```

- [ ] **Step 2: Create `.gitignore`**

```
/bin/
/data/
*.gob
*.cache
.env
```

- [ ] **Step 3: Create `Makefile`**

```makefile
.PHONY: test ingest eval serve
test:
	go test ./...
ingest:
	go run ./cmd/ingest --data ./data/scifact
eval:
	go run ./cmd/eval --data ./data/scifact
serve:
	go run ./cmd/server --data ./data/scifact
```

- [ ] **Step 4: Create `README.md` skeleton**

```markdown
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
```

- [ ] **Step 5: Verify build and commit**

Run: `go build ./... && go test ./...`
Expected: builds clean; `no test files` (no failure).

```bash
git add -A
git commit -m "chore: scaffold go module, makefile, readme"
```

---

### Task 2: Corpus types and SciFact loader

**Files:**
- Create: `internal/corpus/corpus.go`
- Create: `internal/corpus/testdata/corpus.jsonl`
- Create: `internal/corpus/testdata/queries.jsonl`
- Create: `internal/corpus/testdata/qrels.tsv`
- Test: `internal/corpus/corpus_test.go`

**Interfaces:**
- Consumes: nothing.
- Produces:
  - `type Doc struct { ID, Title, Text string }`
  - `type Query struct { ID, Text string }`
  - `type Qrels map[string]map[string]int` (queryID → docID → relevance)
  - `func LoadCorpus(path string) ([]Doc, error)`
  - `func LoadQueries(path string) ([]Query, error)`
  - `func LoadQrels(path string) (Qrels, error)`

- [ ] **Step 1: Write fixtures**

`internal/corpus/testdata/corpus.jsonl`:
```
{"_id":"d1","title":"Aspirin","text":"Aspirin reduces fever and pain."}
{"_id":"d2","title":"Vitamin C","text":"Vitamin C supports immune function."}
```
`internal/corpus/testdata/queries.jsonl`:
```
{"_id":"q1","text":"does aspirin reduce fever"}
```
`internal/corpus/testdata/qrels.tsv` (header then tab-separated `query-id  corpus-id  score`):
```
query-id	corpus-id	score
q1	d1	1
```

- [ ] **Step 2: Write the failing test**

```go
package corpus

import "testing"

func TestLoadCorpus(t *testing.T) {
	docs, err := LoadCorpus("testdata/corpus.jsonl")
	if err != nil {
		t.Fatal(err)
	}
	if len(docs) != 2 {
		t.Fatalf("want 2 docs, got %d", len(docs))
	}
	if docs[0].ID != "d1" || docs[0].Title != "Aspirin" {
		t.Fatalf("bad doc[0]: %+v", docs[0])
	}
}

func TestLoadQrels(t *testing.T) {
	q, err := LoadQrels("testdata/qrels.tsv")
	if err != nil {
		t.Fatal(err)
	}
	if q["q1"]["d1"] != 1 {
		t.Fatalf("want rel 1, got %d", q["q1"]["d1"])
	}
}
```

- [ ] **Step 3: Run test to verify it fails**

Run: `go test ./internal/corpus/ -v`
Expected: FAIL (undefined: LoadCorpus).

- [ ] **Step 4: Implement `internal/corpus/corpus.go`**

```go
package corpus

import (
	"bufio"
	"encoding/json"
	"os"
	"strconv"
	"strings"
)

type Doc struct {
	ID    string `json:"_id"`
	Title string `json:"title"`
	Text  string `json:"text"`
}

type Query struct {
	ID   string `json:"_id"`
	Text string `json:"text"`
}

type Qrels map[string]map[string]int

func LoadCorpus(path string) ([]Doc, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var docs []Doc
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1024*1024), 1024*1024)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		var d Doc
		if err := json.Unmarshal([]byte(line), &d); err != nil {
			return nil, err
		}
		docs = append(docs, d)
	}
	return docs, sc.Err()
}

func LoadQueries(path string) ([]Query, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var qs []Query
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1024*1024), 1024*1024)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		var q Query
		if err := json.Unmarshal([]byte(line), &q); err != nil {
			return nil, err
		}
		qs = append(qs, q)
	}
	return qs, sc.Err()
}

func LoadQrels(path string) (Qrels, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	out := Qrels{}
	sc := bufio.NewScanner(f)
	first := true
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		if first {
			first = false
			if strings.HasPrefix(line, "query-id") {
				continue
			}
		}
		parts := strings.Split(line, "\t")
		if len(parts) < 3 {
			continue
		}
		score, err := strconv.Atoi(strings.TrimSpace(parts[2]))
		if err != nil {
			return nil, err
		}
		if out[parts[0]] == nil {
			out[parts[0]] = map[string]int{}
		}
		out[parts[0]][parts[1]] = score
	}
	return out, sc.Err()
}
```

- [ ] **Step 5: Run tests and commit**

Run: `go test ./internal/corpus/ -v`
Expected: PASS.

```bash
git add internal/corpus
git commit -m "feat(corpus): scifact loader for docs, queries, qrels"
```

---

### Task 3: BM25 index (from scratch)

**Files:**
- Create: `internal/index/bm25/bm25.go`
- Test: `internal/index/bm25/bm25_test.go`

**Interfaces:**
- Consumes: `corpus.Doc`.
- Produces:
  - `type Index struct { ... }`
  - `func New(docs []corpus.Doc, k1, b float64) *Index`
  - `func (ix *Index) Search(query string, topN int) []Hit`
  - `type Hit struct { DocID string; Score float64 }`
  - tokenization helper `func tokenize(s string) []string` (lowercase, split on non-alphanumeric).

- [ ] **Step 1: Write the failing test**

```go
package bm25

import (
	"testing"

	"github.com/ishitasancheti29/hybrid-rag-go/internal/corpus"
)

func TestBM25RanksRelevantFirst(t *testing.T) {
	docs := []corpus.Doc{
		{ID: "d1", Text: "aspirin reduces fever and pain"},
		{ID: "d2", Text: "vitamin c supports immune function"},
	}
	ix := New(docs, 1.2, 0.75)
	hits := ix.Search("aspirin fever", 2)
	if len(hits) == 0 || hits[0].DocID != "d1" {
		t.Fatalf("expected d1 first, got %+v", hits)
	}
	if len(hits) == 2 && hits[0].Score < hits[1].Score {
		t.Fatalf("scores not sorted desc: %+v", hits)
	}
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `go test ./internal/index/bm25/ -v`
Expected: FAIL (undefined: New).

- [ ] **Step 3: Implement `internal/index/bm25/bm25.go`**

```go
package bm25

import (
	"math"
	"regexp"
	"sort"
	"strings"

	"github.com/ishitasancheti29/hybrid-rag-go/internal/corpus"
)

type Hit struct {
	DocID string
	Score float64
}

type Index struct {
	k1, b    float64
	docIDs   []string
	docLen   []int
	avgLen   float64
	postings map[string][]posting // term -> docs containing it
	docFreq  map[string]int        // term -> # docs containing it
	nDocs    int
}

type posting struct {
	docIdx int
	tf     int
}

var tokenRe = regexp.MustCompile(`[a-z0-9]+`)

func tokenize(s string) []string {
	return tokenRe.FindAllString(strings.ToLower(s), -1)
}

func New(docs []corpus.Doc, k1, b float64) *Index {
	ix := &Index{
		k1: k1, b: b,
		postings: map[string][]posting{},
		docFreq:  map[string]int{},
		nDocs:    len(docs),
	}
	totalLen := 0
	for i, d := range docs {
		toks := tokenize(d.Title + " " + d.Text)
		ix.docIDs = append(ix.docIDs, d.ID)
		ix.docLen = append(ix.docLen, len(toks))
		totalLen += len(toks)
		tf := map[string]int{}
		for _, t := range toks {
			tf[t]++
		}
		for term, c := range tf {
			ix.postings[term] = append(ix.postings[term], posting{docIdx: i, tf: c})
			ix.docFreq[term]++
		}
	}
	if len(docs) > 0 {
		ix.avgLen = float64(totalLen) / float64(len(docs))
	}
	return ix
}

func (ix *Index) idf(term string) float64 {
	n := float64(ix.docFreq[term])
	if n == 0 {
		return 0
	}
	return math.Log(1 + (float64(ix.nDocs)-n+0.5)/(n+0.5))
}

func (ix *Index) Search(query string, topN int) []Hit {
	scores := map[int]float64{}
	for _, term := range tokenize(query) {
		idf := ix.idf(term)
		if idf == 0 {
			continue
		}
		for _, p := range ix.postings[term] {
			dl := float64(ix.docLen[p.docIdx])
			tf := float64(p.tf)
			denom := tf + ix.k1*(1-ix.b+ix.b*dl/ix.avgLen)
			scores[p.docIdx] += idf * (tf * (ix.k1 + 1)) / denom
		}
	}
	hits := make([]Hit, 0, len(scores))
	for idx, s := range scores {
		hits = append(hits, Hit{DocID: ix.docIDs[idx], Score: s})
	}
	sort.Slice(hits, func(i, j int) bool { return hits[i].Score > hits[j].Score })
	if topN > 0 && len(hits) > topN {
		hits = hits[:topN]
	}
	return hits
}
```

- [ ] **Step 4: Run tests and commit**

Run: `go test ./internal/index/bm25/ -v`
Expected: PASS.

```bash
git add internal/index/bm25
git commit -m "feat(bm25): from-scratch bm25 index with idf and length norm"
```

---

### Task 4: Embedder interface, OpenAI impl, disk cache

**Files:**
- Create: `internal/embed/embed.go`
- Create: `internal/embed/openai.go`
- Create: `internal/embed/cache.go`
- Test: `internal/embed/cache_test.go`

**Interfaces:**
- Consumes: nothing.
- Produces:
  - `type Embedder interface { Embed(ctx context.Context, texts []string) ([][]float32, error) }`
  - `type OpenAIEmbedder struct { ... }` + `func NewOpenAI(apiKey, model string) *OpenAIEmbedder`
  - `func NewCached(inner Embedder, dir string) *Cached` (wraps any Embedder, caches by sha256 of text)
  - `type StubEmbedder struct { Vecs map[string][]float32 }` for tests (deterministic, no network).

- [ ] **Step 1: Write the failing test (cache + stub, no network)**

```go
package embed

import (
	"context"
	"testing"
)

func TestCachedReusesAndDelegates(t *testing.T) {
	calls := 0
	stub := EmbedFunc(func(_ context.Context, texts []string) ([][]float32, error) {
		calls++
		out := make([][]float32, len(texts))
		for i := range texts {
			out[i] = []float32{float32(len(texts[i]))}
		}
		return out, nil
	})
	c := NewCached(stub, t.TempDir())
	ctx := context.Background()
	if _, err := c.Embed(ctx, []string{"hello"}); err != nil {
		t.Fatal(err)
	}
	if _, err := c.Embed(ctx, []string{"hello"}); err != nil {
		t.Fatal(err)
	}
	if calls != 1 {
		t.Fatalf("expected 1 underlying call (second cached), got %d", calls)
	}
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `go test ./internal/embed/ -v`
Expected: FAIL (undefined: EmbedFunc, NewCached).

- [ ] **Step 3: Implement `internal/embed/embed.go`**

```go
package embed

import "context"

type Embedder interface {
	Embed(ctx context.Context, texts []string) ([][]float32, error)
}

// EmbedFunc adapts a function to the Embedder interface (handy for tests).
type EmbedFunc func(ctx context.Context, texts []string) ([][]float32, error)

func (f EmbedFunc) Embed(ctx context.Context, texts []string) ([][]float32, error) {
	return f(ctx, texts)
}
```

- [ ] **Step 4: Implement `internal/embed/cache.go`**

```go
package embed

import (
	"context"
	"crypto/sha256"
	"encoding/gob"
	"encoding/hex"
	"os"
	"path/filepath"
)

type Cached struct {
	inner Embedder
	dir   string
}

func NewCached(inner Embedder, dir string) *Cached {
	_ = os.MkdirAll(dir, 0o755)
	return &Cached{inner: inner, dir: dir}
}

func (c *Cached) keyPath(text string) string {
	sum := sha256.Sum256([]byte(text))
	return filepath.Join(c.dir, hex.EncodeToString(sum[:])+".gob")
}

func (c *Cached) Embed(ctx context.Context, texts []string) ([][]float32, error) {
	out := make([][]float32, len(texts))
	var missTexts []string
	var missIdx []int
	for i, t := range texts {
		if v, ok := c.read(t); ok {
			out[i] = v
		} else {
			missTexts = append(missTexts, t)
			missIdx = append(missIdx, i)
		}
	}
	if len(missTexts) > 0 {
		vecs, err := c.inner.Embed(ctx, missTexts)
		if err != nil {
			return nil, err
		}
		for j, v := range vecs {
			out[missIdx[j]] = v
			c.write(missTexts[j], v)
		}
	}
	return out, nil
}

func (c *Cached) read(text string) ([]float32, bool) {
	f, err := os.Open(c.keyPath(text))
	if err != nil {
		return nil, false
	}
	defer f.Close()
	var v []float32
	if err := gob.NewDecoder(f).Decode(&v); err != nil {
		return nil, false
	}
	return v, true
}

func (c *Cached) write(text string, v []float32) {
	f, err := os.Create(c.keyPath(text))
	if err != nil {
		return
	}
	defer f.Close()
	_ = gob.NewEncoder(f).Encode(v)
}
```

- [ ] **Step 5: Implement `internal/embed/openai.go`**

```go
package embed

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"time"
)

type OpenAIEmbedder struct {
	apiKey string
	model  string
	client *http.Client
}

func NewOpenAI(apiKey, model string) *OpenAIEmbedder {
	if model == "" {
		model = "text-embedding-3-small"
	}
	return &OpenAIEmbedder{apiKey: apiKey, model: model, client: &http.Client{Timeout: 60 * time.Second}}
}

func (e *OpenAIEmbedder) Embed(ctx context.Context, texts []string) ([][]float32, error) {
	body, _ := json.Marshal(map[string]any{"model": e.model, "input": texts})
	req, _ := http.NewRequestWithContext(ctx, http.MethodPost, "https://api.openai.com/v1/embeddings", bytes.NewReader(body))
	req.Header.Set("Authorization", "Bearer "+e.apiKey)
	req.Header.Set("Content-Type", "application/json")
	resp, err := e.client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("openai embeddings: status %d", resp.StatusCode)
	}
	var parsed struct {
		Data []struct {
			Embedding []float32 `json:"embedding"`
		} `json:"data"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&parsed); err != nil {
		return nil, err
	}
	out := make([][]float32, len(parsed.Data))
	for i, d := range parsed.Data {
		out[i] = d.Embedding
	}
	return out, nil
}
```

- [ ] **Step 6: Run tests and commit**

Run: `go test ./internal/embed/ -v`
Expected: PASS.

```bash
git add internal/embed
git commit -m "feat(embed): embedder interface, openai impl, disk cache"
```

---

### Task 5: Dense index (cosine) behind VectorStore interface

**Files:**
- Create: `internal/index/dense/dense.go`
- Test: `internal/index/dense/dense_test.go`

**Interfaces:**
- Consumes: `bm25.Hit` shape is mirrored here as `dense.Hit { DocID string; Score float64 }`.
- Produces:
  - `type VectorStore interface { Add(docID string, vec []float32); Search(query []float32, topN int) []Hit }`
  - `type FlatStore struct { ... }` + `func NewFlat() *FlatStore`
  - `func cosine(a, b []float32) float64`
  - `type Hit struct { DocID string; Score float64 }`

- [ ] **Step 1: Write the failing test**

```go
package dense

import "testing"

func TestFlatStoreCosineRanking(t *testing.T) {
	s := NewFlat()
	s.Add("d1", []float32{1, 0})
	s.Add("d2", []float32{0, 1})
	hits := s.Search([]float32{1, 0}, 2)
	if hits[0].DocID != "d1" {
		t.Fatalf("expected d1 first, got %+v", hits)
	}
	if hits[0].Score <= hits[1].Score == false && hits[0].Score < hits[1].Score {
		t.Fatalf("scores not sorted: %+v", hits)
	}
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `go test ./internal/index/dense/ -v`
Expected: FAIL (undefined: NewFlat).

- [ ] **Step 3: Implement `internal/index/dense/dense.go`**

```go
package dense

import (
	"math"
	"sort"
)

type Hit struct {
	DocID string
	Score float64
}

type VectorStore interface {
	Add(docID string, vec []float32)
	Search(query []float32, topN int) []Hit
}

type FlatStore struct {
	ids  []string
	vecs [][]float32
}

func NewFlat() *FlatStore { return &FlatStore{} }

func (s *FlatStore) Add(docID string, vec []float32) {
	s.ids = append(s.ids, docID)
	s.vecs = append(s.vecs, vec)
}

func (s *FlatStore) Search(query []float32, topN int) []Hit {
	hits := make([]Hit, 0, len(s.ids))
	for i, v := range s.vecs {
		hits = append(hits, Hit{DocID: s.ids[i], Score: cosine(query, v)})
	}
	sort.Slice(hits, func(i, j int) bool { return hits[i].Score > hits[j].Score })
	if topN > 0 && len(hits) > topN {
		hits = hits[:topN]
	}
	return hits
}

func cosine(a, b []float32) float64 {
	if len(a) != len(b) || len(a) == 0 {
		return 0
	}
	var dot, na, nb float64
	for i := range a {
		dot += float64(a[i]) * float64(b[i])
		na += float64(a[i]) * float64(a[i])
		nb += float64(b[i]) * float64(b[i])
	}
	if na == 0 || nb == 0 {
		return 0
	}
	return dot / (math.Sqrt(na) * math.Sqrt(nb))
}
```

- [ ] **Step 4: Run tests and commit**

Run: `go test ./internal/index/dense/ -v`
Expected: PASS.

```bash
git add internal/index/dense
git commit -m "feat(dense): flat cosine vector store behind interface"
```

---

### Task 6: Retrieval + RRF fusion (3 modes)

**Files:**
- Create: `internal/retrieve/retrieve.go`
- Test: `internal/retrieve/retrieve_test.go`

**Interfaces:**
- Consumes: `bm25.Hit`, `dense.Hit`.
- Produces:
  - `type Result struct { DocID string; Score float64 }`
  - `func RRF(lists [][]string, k float64, topN int) []Result` (lists are ranked docID slices)
  - `func ToIDs(...)` helpers omitted — caller converts hits to `[]string` of docIDs in rank order.

- [ ] **Step 1: Write the failing test**

```go
package retrieve

import "testing"

func TestRRFFavorsConsensus(t *testing.T) {
	bm := []string{"d2", "d1", "d3"}
	dn := []string{"d1", "d2", "d4"}
	out := RRF([][]string{bm, dn}, 60, 4)
	if out[0].DocID != "d1" && out[0].DocID != "d2" {
		t.Fatalf("expected a consensus doc first, got %+v", out)
	}
	// d1 appears at ranks 1(dn)+2(bm); d2 at 1(bm)+2(dn); both beat d3/d4 singletons.
	if out[0].DocID != "d1" {
		t.Fatalf("d1 has best combined rank, want d1 first, got %+v", out)
	}
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `go test ./internal/retrieve/ -v`
Expected: FAIL (undefined: RRF).

- [ ] **Step 3: Implement `internal/retrieve/retrieve.go`**

```go
package retrieve

import "sort"

type Result struct {
	DocID string
	Score float64
}

// RRF fuses ranked docID lists. score(d) = sum 1/(k + rank), rank is 1-based.
func RRF(lists [][]string, k float64, topN int) []Result {
	scores := map[string]float64{}
	for _, list := range lists {
		for rank, id := range list {
			scores[id] += 1.0 / (k + float64(rank+1))
		}
	}
	out := make([]Result, 0, len(scores))
	for id, s := range scores {
		out = append(out, Result{DocID: id, Score: s})
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Score == out[j].Score {
			return out[i].DocID < out[j].DocID
		}
		return out[i].Score > out[j].Score
	})
	if topN > 0 && len(out) > topN {
		out = out[:topN]
	}
	return out
}
```

- [ ] **Step 4: Run tests and commit**

Run: `go test ./internal/retrieve/ -v`
Expected: PASS.

```bash
git add internal/retrieve
git commit -m "feat(retrieve): reciprocal rank fusion"
```

---

### Task 7: Eval metrics (precision@k, recall@k, nDCG@k)

**Files:**
- Create: `internal/eval/metrics.go`
- Test: `internal/eval/metrics_test.go`

**Interfaces:**
- Consumes: `corpus.Qrels`.
- Produces:
  - `func PrecisionAtK(ranked []string, rel map[string]int, k int) float64`
  - `func RecallAtK(ranked []string, rel map[string]int, k int) float64`
  - `func NDCGAtK(ranked []string, rel map[string]int, k int) float64`

- [ ] **Step 1: Write the failing test**

```go
package eval

import (
	"math"
	"testing"
)

func TestMetrics(t *testing.T) {
	ranked := []string{"d1", "d2", "d3"}
	rel := map[string]int{"d1": 1, "d3": 1} // d2 irrelevant
	if p := PrecisionAtK(ranked, rel, 2); math.Abs(p-0.5) > 1e-9 {
		t.Fatalf("precision@2 want 0.5 got %v", p)
	}
	if r := RecallAtK(ranked, rel, 3); math.Abs(r-1.0) > 1e-9 {
		t.Fatalf("recall@3 want 1.0 got %v", r)
	}
	// DCG = 1/log2(2) + 0 + 1/log2(4) = 1 + 0.5 = 1.5
	// IDCG = 1/log2(2) + 1/log2(3) = 1 + 0.63093 = 1.63093
	// nDCG = 1.5 / 1.63093 ~= 0.91973
	if n := NDCGAtK(ranked, rel, 3); math.Abs(n-0.91973) > 1e-4 {
		t.Fatalf("ndcg@3 want ~0.91973 got %v", n)
	}
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `go test ./internal/eval/ -v`
Expected: FAIL (undefined: PrecisionAtK).

- [ ] **Step 3: Implement `internal/eval/metrics.go`**

```go
package eval

import "math"

func relevant(rel map[string]int, id string) bool { return rel[id] > 0 }

func PrecisionAtK(ranked []string, rel map[string]int, k int) float64 {
	if k <= 0 {
		return 0
	}
	hits := 0
	for i := 0; i < k && i < len(ranked); i++ {
		if relevant(rel, ranked[i]) {
			hits++
		}
	}
	return float64(hits) / float64(k)
}

func RecallAtK(ranked []string, rel map[string]int, k int) float64 {
	total := 0
	for _, v := range rel {
		if v > 0 {
			total++
		}
	}
	if total == 0 {
		return 0
	}
	hits := 0
	for i := 0; i < k && i < len(ranked); i++ {
		if relevant(rel, ranked[i]) {
			hits++
		}
	}
	return float64(hits) / float64(total)
}

func NDCGAtK(ranked []string, rel map[string]int, k int) float64 {
	dcg := 0.0
	for i := 0; i < k && i < len(ranked); i++ {
		g := float64(rel[ranked[i]])
		if g > 0 {
			dcg += g / math.Log2(float64(i+2))
		}
	}
	// ideal ranking: all relevant docs sorted by gain desc
	gains := []float64{}
	for _, v := range rel {
		if v > 0 {
			gains = append(gains, float64(v))
		}
	}
	// simple insertion sort desc (small lists)
	for i := 1; i < len(gains); i++ {
		for j := i; j > 0 && gains[j] > gains[j-1]; j-- {
			gains[j], gains[j-1] = gains[j-1], gains[j]
		}
	}
	idcg := 0.0
	for i := 0; i < k && i < len(gains); i++ {
		idcg += gains[i] / math.Log2(float64(i+2))
	}
	if idcg == 0 {
		return 0
	}
	return dcg / idcg
}
```

- [ ] **Step 4: Run tests and commit**

Run: `go test ./internal/eval/ -v`
Expected: PASS.

```bash
git add internal/eval
git commit -m "feat(eval): precision, recall, ndcg from scratch"
```

---

### Task 8: Engine — wire indexes together (ingest + retrieve modes)

**Files:**
- Create: `internal/engine/engine.go`
- Test: `internal/engine/engine_test.go`

**Interfaces:**
- Consumes: `corpus`, `bm25`, `dense`, `embed`, `retrieve`.
- Produces:
  - `type Engine struct { ... }`
  - `func Build(ctx, docs []corpus.Doc, emb embed.Embedder) (*Engine, error)` (embeds all docs, builds both indexes)
  - `func (e *Engine) RetrieveBM25(query string, topN int) []string`
  - `func (e *Engine) RetrieveDense(ctx, query string, topN int) ([]string, error)`
  - `func (e *Engine) RetrieveHybrid(ctx, query string, topN int) ([]string, error)` (RRF, k=60)
  - `func (e *Engine) Doc(id string) (corpus.Doc, bool)`

- [ ] **Step 1: Write the failing test (stub embedder, no network)**

```go
package engine

import (
	"context"
	"testing"

	"github.com/ishitasancheti29/hybrid-rag-go/internal/corpus"
	"github.com/ishitasancheti29/hybrid-rag-go/internal/embed"
)

func stubEmb() embed.Embedder {
	// deterministic 2-d vectors: aspirin-ish -> {1,0}, vitamin-ish -> {0,1}
	return embed.EmbedFunc(func(_ context.Context, texts []string) ([][]float32, error) {
		out := make([][]float32, len(texts))
		for i, t := range texts {
			if contains(t, "aspirin") || contains(t, "fever") {
				out[i] = []float32{1, 0}
			} else {
				out[i] = []float32{0, 1}
			}
		}
		return out, nil
	})
}

func contains(s, sub string) bool { return len(s) >= len(sub) && (indexOf(s, sub) >= 0) }
func indexOf(s, sub string) int {
	for i := 0; i+len(sub) <= len(s); i++ {
		if s[i:i+len(sub)] == sub {
			return i
		}
	}
	return -1
}

func TestEngineHybridFindsRelevant(t *testing.T) {
	docs := []corpus.Doc{
		{ID: "d1", Text: "aspirin reduces fever"},
		{ID: "d2", Text: "vitamin c immune"},
	}
	e, err := Build(context.Background(), docs, stubEmb())
	if err != nil {
		t.Fatal(err)
	}
	ids, err := e.RetrieveHybrid(context.Background(), "aspirin fever", 2)
	if err != nil {
		t.Fatal(err)
	}
	if ids[0] != "d1" {
		t.Fatalf("want d1 first, got %v", ids)
	}
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `go test ./internal/engine/ -v`
Expected: FAIL (undefined: Build).

- [ ] **Step 3: Implement `internal/engine/engine.go`**

```go
package engine

import (
	"context"

	"github.com/ishitasancheti29/hybrid-rag-go/internal/corpus"
	"github.com/ishitasancheti29/hybrid-rag-go/internal/embed"
	"github.com/ishitasancheti29/hybrid-rag-go/internal/index/bm25"
	"github.com/ishitasancheti29/hybrid-rag-go/internal/index/dense"
	"github.com/ishitasancheti29/hybrid-rag-go/internal/retrieve"
)

type Engine struct {
	emb   embed.Embedder
	bm    *bm25.Index
	dense *dense.FlatStore
	byID  map[string]corpus.Doc
}

func Build(ctx context.Context, docs []corpus.Doc, emb embed.Embedder) (*Engine, error) {
	e := &Engine{emb: emb, bm: bm25.New(docs, 1.2, 0.75), dense: dense.NewFlat(), byID: map[string]corpus.Doc{}}
	texts := make([]string, len(docs))
	for i, d := range docs {
		texts[i] = d.Title + " " + d.Text
		e.byID[d.ID] = d
	}
	vecs, err := emb.Embed(ctx, texts)
	if err != nil {
		return nil, err
	}
	for i, d := range docs {
		e.dense.Add(d.ID, vecs[i])
	}
	return e, nil
}

func (e *Engine) Doc(id string) (corpus.Doc, bool) { d, ok := e.byID[id]; return d, ok }

func (e *Engine) RetrieveBM25(query string, topN int) []string {
	hits := e.bm.Search(query, topN)
	ids := make([]string, len(hits))
	for i, h := range hits {
		ids[i] = h.DocID
	}
	return ids
}

func (e *Engine) RetrieveDense(ctx context.Context, query string, topN int) ([]string, error) {
	vecs, err := e.emb.Embed(ctx, []string{query})
	if err != nil {
		return nil, err
	}
	hits := e.dense.Search(vecs[0], topN)
	ids := make([]string, len(hits))
	for i, h := range hits {
		ids[i] = h.DocID
	}
	return ids, nil
}

func (e *Engine) RetrieveHybrid(ctx context.Context, query string, topN int) ([]string, error) {
	bmIDs := e.RetrieveBM25(query, topN*2)
	dnIDs, err := e.RetrieveDense(ctx, query, topN*2)
	if err != nil {
		return nil, err
	}
	fused := retrieve.RRF([][]string{bmIDs, dnIDs}, 60, topN)
	ids := make([]string, len(fused))
	for i, r := range fused {
		ids[i] = r.DocID
	}
	return ids, nil
}
```

- [ ] **Step 4: Run tests and commit**

Run: `go test ./internal/engine/ -v`
Expected: PASS.

```bash
git add internal/engine
git commit -m "feat(engine): wire bm25+dense+rrf retrieval modes"
```

---

### Task 9: `cmd/ingest` and `cmd/eval` (produces the results table)

**Files:**
- Create: `cmd/ingest/main.go`
- Create: `cmd/eval/main.go`

**Interfaces:**
- Consumes: `corpus`, `engine`, `eval`, `embed`.
- Produces: CLI binaries. `cmd/eval` prints a table of precision@5 / recall@10 / nDCG@10 for bm25/dense/hybrid and writes `data/results.md`.

- [ ] **Step 1: Implement `cmd/ingest/main.go`** (validates dataset + warms embedding cache)

```go
package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"os"

	"github.com/ishitasancheti29/hybrid-rag-go/internal/corpus"
	"github.com/ishitasancheti29/hybrid-rag-go/internal/embed"
	"github.com/ishitasancheti29/hybrid-rag-go/internal/engine"
)

func main() {
	data := flag.String("data", "./data/scifact", "dataset dir")
	flag.Parse()
	docs, err := corpus.LoadCorpus(*data + "/corpus.jsonl")
	if err != nil {
		log.Fatal(err)
	}
	key := os.Getenv("OPENAI_API_KEY")
	if key == "" {
		log.Fatal("OPENAI_API_KEY required")
	}
	emb := embed.NewCached(embed.NewOpenAI(key, ""), *data+"/.embcache")
	if _, err := engine.Build(context.Background(), docs, emb); err != nil {
		log.Fatal(err)
	}
	fmt.Printf("ingested %d docs, embeddings cached under %s/.embcache\n", len(docs), *data)
}
```

- [ ] **Step 2: Implement `cmd/eval/main.go`**

```go
package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"os"

	"github.com/ishitasancheti29/hybrid-rag-go/internal/corpus"
	"github.com/ishitasancheti29/hybrid-rag-go/internal/embed"
	"github.com/ishitasancheti29/hybrid-rag-go/internal/engine"
	"github.com/ishitasancheti29/hybrid-rag-go/internal/eval"
)

type row struct{ mode string; p5, r10, ndcg10 float64 }

func main() {
	data := flag.String("data", "./data/scifact", "dataset dir")
	flag.Parse()
	docs, _ := corpus.LoadCorpus(*data + "/corpus.jsonl")
	queries, _ := corpus.LoadQueries(*data + "/queries.jsonl")
	qrels, _ := corpus.LoadQrels(*data + "/qrels/test.tsv")
	key := os.Getenv("OPENAI_API_KEY")
	if key == "" {
		log.Fatal("OPENAI_API_KEY required")
	}
	emb := embed.NewCached(embed.NewOpenAI(key, ""), *data+"/.embcache")
	e, err := engine.Build(context.Background(), docs, emb)
	if err != nil {
		log.Fatal(err)
	}
	modes := []string{"bm25", "dense", "hybrid"}
	var rows []row
	for _, m := range modes {
		var sp5, sr10, sn float64
		var n int
		for _, q := range queries {
			rel := qrels[q.ID]
			if len(rel) == 0 {
				continue
			}
			var ids []string
			switch m {
			case "bm25":
				ids = e.RetrieveBM25(q.Text, 10)
			case "dense":
				ids, _ = e.RetrieveDense(context.Background(), q.Text, 10)
			default:
				ids, _ = e.RetrieveHybrid(context.Background(), q.Text, 10)
			}
			sp5 += eval.PrecisionAtK(ids, rel, 5)
			sr10 += eval.RecallAtK(ids, rel, 10)
			sn += eval.NDCGAtK(ids, rel, 10)
			n++
		}
		rows = append(rows, row{m, sp5/float64(n), sr10/float64(n), sn/float64(n)})
	}
	out := "| mode | precision@5 | recall@10 | nDCG@10 |\n|---|---|---|---|\n"
	for _, r := range rows {
		out += fmt.Sprintf("| %s | %.3f | %.3f | %.3f |\n", r.mode, r.p5, r.r10, r.ndcg10)
	}
	fmt.Print(out)
	_ = os.WriteFile(*data+"/../results.md", []byte("# Eval Results\n\n"+out), 0o644)
}
```

- [ ] **Step 3: Build and commit**

Run: `go build ./...`
Expected: builds clean. (Full run requires the dataset + API key; that happens at execution time.)

```bash
git add cmd/ingest cmd/eval
git commit -m "feat(cli): ingest and eval harness with metrics table"
```

---

### Task 10: LLM client interface + answer layer

**Files:**
- Create: `internal/llm/llm.go`
- Create: `internal/llm/openai.go`
- Create: `internal/answer/answer.go`
- Test: `internal/answer/answer_test.go`

**Interfaces:**
- Consumes: `engine.Engine`, `llm.Client`.
- Produces:
  - `type Client interface { Complete(ctx, system, user string) (string, error) }`
  - `func NewOpenAIChat(apiKey, model string) Client`
  - `type Answer struct { Text string; Citations []string; Retrieved []string }`
  - `func Generate(ctx, e *engine.Engine, llm Client, query string, topK int) (Answer, error)`
  - empty-retrieval guard: if no docs, return `Answer{Text: "insufficient evidence to answer"}`.

- [ ] **Step 1: Write the failing test (stub LLM + stub embedder)**

```go
package answer

import (
	"context"
	"strings"
	"testing"

	"github.com/ishitasancheti29/hybrid-rag-go/internal/corpus"
	"github.com/ishitasancheti29/hybrid-rag-go/internal/embed"
	"github.com/ishitasancheti29/hybrid-rag-go/internal/engine"
	"github.com/ishitasancheti29/hybrid-rag-go/internal/llm"
)

func TestGenerateCitesEvidence(t *testing.T) {
	docs := []corpus.Doc{{ID: "d1", Text: "aspirin reduces fever"}}
	emb := embed.EmbedFunc(func(_ context.Context, ts []string) ([][]float32, error) {
		out := make([][]float32, len(ts))
		for i := range ts {
			out[i] = []float32{1, 0}
		}
		return out, nil
	})
	e, _ := engine.Build(context.Background(), docs, emb)
	stub := llm.Func(func(_ context.Context, _, user string) (string, error) {
		return "Yes, aspirin reduces fever [d1].", nil
	})
	ans, err := Generate(context.Background(), e, stub, "does aspirin reduce fever", 3)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(ans.Text, "[d1]") || len(ans.Citations) != 1 || ans.Citations[0] != "d1" {
		t.Fatalf("expected citation d1, got %+v", ans)
	}
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `go test ./internal/answer/ -v`
Expected: FAIL (undefined: llm.Func, Generate).

- [ ] **Step 3: Implement `internal/llm/llm.go`**

```go
package llm

import "context"

type Client interface {
	Complete(ctx context.Context, system, user string) (string, error)
}

type Func func(ctx context.Context, system, user string) (string, error)

func (f Func) Complete(ctx context.Context, system, user string) (string, error) {
	return f(ctx, system, user)
}
```

- [ ] **Step 4: Implement `internal/llm/openai.go`**

```go
package llm

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"time"
)

type openAIChat struct {
	apiKey, model string
	client        *http.Client
}

func NewOpenAIChat(apiKey, model string) Client {
	if model == "" {
		model = "gpt-4o-mini"
	}
	return &openAIChat{apiKey: apiKey, model: model, client: &http.Client{Timeout: 60 * time.Second}}
}

func (c *openAIChat) Complete(ctx context.Context, system, user string) (string, error) {
	body, _ := json.Marshal(map[string]any{
		"model": c.model,
		"messages": []map[string]string{
			{"role": "system", "content": system},
			{"role": "user", "content": user},
		},
	})
	req, _ := http.NewRequestWithContext(ctx, http.MethodPost, "https://api.openai.com/v1/chat/completions", bytes.NewReader(body))
	req.Header.Set("Authorization", "Bearer "+c.apiKey)
	req.Header.Set("Content-Type", "application/json")
	resp, err := c.client.Do(req)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("openai chat: status %d", resp.StatusCode)
	}
	var parsed struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&parsed); err != nil {
		return "", err
	}
	if len(parsed.Choices) == 0 {
		return "", fmt.Errorf("openai chat: no choices")
	}
	return parsed.Choices[0].Message.Content, nil
}
```

- [ ] **Step 5: Implement `internal/answer/answer.go`**

```go
package answer

import (
	"context"
	"fmt"
	"regexp"
	"strings"

	"github.com/ishitasancheti29/hybrid-rag-go/internal/engine"
	"github.com/ishitasancheti29/hybrid-rag-go/internal/llm"
)

type Answer struct {
	Text      string   `json:"answer"`
	Citations []string `json:"citations"`
	Retrieved []string `json:"retrieved"`
}

const systemPrompt = `You answer strictly from the provided evidence. Cite every claim with the source id in square brackets like [d123]. If the evidence does not support an answer, say you cannot answer from the evidence.`

var citeRe = regexp.MustCompile(`\[([^\]]+)\]`)

func Generate(ctx context.Context, e *engine.Engine, client llm.Client, query string, topK int) (Answer, error) {
	ids, err := e.RetrieveHybrid(ctx, query, topK)
	if err != nil {
		return Answer{}, err
	}
	if len(ids) == 0 {
		return Answer{Text: "insufficient evidence to answer"}, nil
	}
	var sb strings.Builder
	for _, id := range ids {
		if d, ok := e.Doc(id); ok {
			sb.WriteString(fmt.Sprintf("[%s] %s %s\n", id, d.Title, d.Text))
		}
	}
	user := fmt.Sprintf("Evidence:\n%s\nQuestion: %s\nAnswer with citations.", sb.String(), query)
	text, err := client.Complete(ctx, systemPrompt, user)
	if err != nil {
		return Answer{}, err
	}
	cites := map[string]bool{}
	var citeList []string
	for _, m := range citeRe.FindAllStringSubmatch(text, -1) {
		if !cites[m[1]] {
			cites[m[1]] = true
			citeList = append(citeList, m[1])
		}
	}
	return Answer{Text: text, Citations: citeList, Retrieved: ids}, nil
}
```

- [ ] **Step 6: Run tests and commit**

Run: `go test ./internal/answer/ ./internal/llm/ -v`
Expected: PASS.

```bash
git add internal/llm internal/answer
git commit -m "feat(answer): llm client interface and cited answer generation"
```

---

### Task 11: `cmd/server` HTTP API

**Files:**
- Create: `cmd/server/main.go`
- Test: `cmd/server/main_test.go`

**Interfaces:**
- Consumes: `engine`, `answer`, `llm`, `embed`, `corpus`.
- Produces: HTTP server with `POST /query`, `GET /search?q=`, `GET /healthz`. Handlers split into a `newRouter(e, client)` function so they are testable without network.

- [ ] **Step 1: Write the failing test (httptest + stubs)**

```go
package main

import (
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/ishitasancheti29/hybrid-rag-go/internal/corpus"
	"github.com/ishitasancheti29/hybrid-rag-go/internal/embed"
	"github.com/ishitasancheti29/hybrid-rag-go/internal/engine"
	"github.com/ishitasancheti29/hybrid-rag-go/internal/llm"
)

func TestQueryEndpoint(t *testing.T) {
	docs := []corpus.Doc{{ID: "d1", Text: "aspirin reduces fever"}}
	emb := embed.EmbedFunc(func(_ context.Context, ts []string) ([][]float32, error) {
		out := make([][]float32, len(ts))
		for i := range ts {
			out[i] = []float32{1, 0}
		}
		return out, nil
	})
	e, _ := engine.Build(context.Background(), docs, emb)
	client := llm.Func(func(_ context.Context, _, _ string) (string, error) { return "Yes [d1].", nil })
	srv := httptest.NewServer(newRouter(e, client))
	defer srv.Close()
	resp, err := http.Post(srv.URL+"/query", "application/json", strings.NewReader(`{"query":"aspirin"}`))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		t.Fatalf("status %d", resp.StatusCode)
	}
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `go test ./cmd/server/ -v`
Expected: FAIL (undefined: newRouter).

- [ ] **Step 3: Implement `cmd/server/main.go`**

```go
package main

import (
	"context"
	"encoding/json"
	"flag"
	"log"
	"net/http"
	"os"

	"github.com/ishitasancheti29/hybrid-rag-go/internal/answer"
	"github.com/ishitasancheti29/hybrid-rag-go/internal/corpus"
	"github.com/ishitasancheti29/hybrid-rag-go/internal/embed"
	"github.com/ishitasancheti29/hybrid-rag-go/internal/engine"
	"github.com/ishitasancheti29/hybrid-rag-go/internal/llm"
)

func newRouter(e *engine.Engine, client llm.Client) http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/healthz", func(w http.ResponseWriter, _ *http.Request) { w.Write([]byte("ok")) })
	mux.HandleFunc("/search", func(w http.ResponseWriter, r *http.Request) {
		ids, err := e.RetrieveHybrid(r.Context(), r.URL.Query().Get("q"), 10)
		if err != nil {
			http.Error(w, err.Error(), 500)
			return
		}
		writeJSON(w, map[string]any{"results": ids})
	})
	mux.HandleFunc("/query", func(w http.ResponseWriter, r *http.Request) {
		var body struct{ Query string `json:"query"` }
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			http.Error(w, "bad request", 400)
			return
		}
		ans, err := answer.Generate(r.Context(), e, client, body.Query, 5)
		if err != nil {
			http.Error(w, err.Error(), 500)
			return
		}
		writeJSON(w, ans)
	})
	return mux
}

func writeJSON(w http.ResponseWriter, v any) {
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(v)
}

func main() {
	data := flag.String("data", "./data/scifact", "dataset dir")
	addr := flag.String("addr", ":8080", "listen addr")
	flag.Parse()
	docs, err := corpus.LoadCorpus(*data + "/corpus.jsonl")
	if err != nil {
		log.Fatal(err)
	}
	key := os.Getenv("OPENAI_API_KEY")
	if key == "" {
		log.Fatal("OPENAI_API_KEY required")
	}
	emb := embed.NewCached(embed.NewOpenAI(key, ""), *data+"/.embcache")
	e, err := engine.Build(context.Background(), docs, emb)
	if err != nil {
		log.Fatal(err)
	}
	client := llm.NewOpenAIChat(key, "")
	log.Printf("serving on %s", *addr)
	log.Fatal(http.ListenAndServe(*addr, newRouter(e, client)))
}
```

- [ ] **Step 4: Run tests and commit**

Run: `go test ./cmd/server/ -v`
Expected: PASS.

```bash
git add cmd/server
git commit -m "feat(server): http api for query and search"
```

---

### Task 12: Faithfulness judge (Layer-2 eval)

**Files:**
- Create: `internal/eval/faithfulness.go`
- Test: `internal/eval/faithfulness_test.go`

**Interfaces:**
- Consumes: `answer.Answer`, `engine.Engine`, `llm.Client`.
- Produces:
  - `func JudgeFaithfulness(ctx, e *engine.Engine, client llm.Client, ans answer.Answer) (bool, error)` — asks the judge whether every cited claim is supported by its cited doc; returns supported/not.
  - `func FaithfulnessRate(results []bool) float64`.

- [ ] **Step 1: Write the failing test (stub judge)**

```go
package eval

import "testing"

func TestFaithfulnessRate(t *testing.T) {
	if r := FaithfulnessRate([]bool{true, true, false, true}); r != 0.75 {
		t.Fatalf("want 0.75 got %v", r)
	}
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `go test ./internal/eval/ -run Faithfulness -v`
Expected: FAIL (undefined: FaithfulnessRate).

- [ ] **Step 3: Implement `internal/eval/faithfulness.go`**

```go
package eval

import (
	"context"
	"strings"

	"github.com/ishitasancheti29/hybrid-rag-go/internal/answer"
	"github.com/ishitasancheti29/hybrid-rag-go/internal/engine"
	"github.com/ishitasancheti29/hybrid-rag-go/internal/llm"
)

func FaithfulnessRate(results []bool) float64 {
	if len(results) == 0 {
		return 0
	}
	n := 0
	for _, r := range results {
		if r {
			n++
		}
	}
	return float64(n) / float64(len(results))
}

const judgeSystem = `You are a strict fact-checker. Reply with exactly "SUPPORTED" or "UNSUPPORTED".`

func JudgeFaithfulness(ctx context.Context, e *engine.Engine, client llm.Client, ans answer.Answer) (bool, error) {
	var ev strings.Builder
	for _, id := range ans.Citations {
		if d, ok := e.Doc(id); ok {
			ev.WriteString("[" + id + "] " + d.Title + " " + d.Text + "\n")
		}
	}
	user := "Evidence:\n" + ev.String() + "\nAnswer:\n" + ans.Text + "\nIs every claim in the answer supported by the cited evidence?"
	out, err := client.Complete(ctx, judgeSystem, user)
	if err != nil {
		return false, err
	}
	return strings.Contains(strings.ToUpper(out), "SUPPORTED") && !strings.Contains(strings.ToUpper(out), "UNSUPPORTED"), nil
}
```

- [ ] **Step 4: Run tests and commit**

Run: `go test ./internal/eval/ -v`
Expected: PASS.

```bash
git add internal/eval
git commit -m "feat(eval): llm-judge answer faithfulness"
```

---

### Task 13: Full integration test (deterministic, no network)

**Files:**
- Create: `internal/engine/integration_test.go`

**Interfaces:**
- Consumes: everything via stubs.
- Produces: an end-to-end test: build engine from a 3-doc corpus with a stub embedder, retrieve hybrid, generate an answer via stub LLM, assert citation + retrieval.

- [ ] **Step 1: Write the integration test**

```go
package engine

import (
	"context"
	"testing"

	"github.com/ishitasancheti29/hybrid-rag-go/internal/answer"
	"github.com/ishitasancheti29/hybrid-rag-go/internal/corpus"
	"github.com/ishitasancheti29/hybrid-rag-go/internal/embed"
	"github.com/ishitasancheti29/hybrid-rag-go/internal/llm"
)

func TestEndToEnd(t *testing.T) {
	docs := []corpus.Doc{
		{ID: "d1", Text: "aspirin reduces fever"},
		{ID: "d2", Text: "vitamin c immune"},
		{ID: "d3", Text: "ibuprofen reduces inflammation"},
	}
	emb := embed.EmbedFunc(func(_ context.Context, ts []string) ([][]float32, error) {
		out := make([][]float32, len(ts))
		for i := range ts {
			out[i] = []float32{1, 0} // bias toward d1-style
		}
		return out, nil
	})
	e, err := Build(context.Background(), docs, emb)
	if err != nil {
		t.Fatal(err)
	}
	client := llm.Func(func(_ context.Context, _, _ string) (string, error) { return "Aspirin reduces fever [d1].", nil })
	ans, err := answer.Generate(context.Background(), e, client, "aspirin fever", 3)
	if err != nil {
		t.Fatal(err)
	}
	if len(ans.Citations) == 0 || ans.Citations[0] != "d1" {
		t.Fatalf("expected d1 citation, got %+v", ans)
	}
}
```

- [ ] **Step 2: Run all tests and commit**

Run: `go test ./...`
Expected: PASS across all packages.

```bash
git add internal/engine/integration_test.go
git commit -m "test: end-to-end deterministic integration test"
```

---

### Task 14: README results, dataset instructions, final polish

**Files:**
- Modify: `README.md`

**Interfaces:**
- Consumes: output of `make eval`.
- Produces: a recruiter-facing README with architecture, run steps, and the real results table.

- [ ] **Step 1: Download dataset and run the real eval** (execution-time, needs API key)

```bash
# Download SciFact from the BEIR release into ./data/scifact
#   (corpus.jsonl, queries.jsonl, qrels/test.tsv)
export OPENAI_API_KEY=...   # PowerShell: $env:OPENAI_API_KEY="..."
make ingest
make eval     # prints table, writes data/results.md
```

- [ ] **Step 2: Paste the real numbers into `README.md`**

Update the `## Results` section with the table from `data/results.md` and add an architecture overview, then fill the resume bullet's X/Y/Z with the hybrid vs bm25 nDCG@10 numbers.

- [ ] **Step 3: Commit and push to GitHub**

```bash
git add README.md data/results.md
git commit -m "docs: real eval results and architecture overview"
gh repo create hybrid-rag-go --public --source=. --remote=origin --push
```

---

## Self-Review

**Spec coverage:**
- §2 corpus/qrels → Task 2. ✓
- §3 BM25 from scratch → Task 3; in-memory dense behind interface → Task 5; engine wiring → Task 8. ✓
- §3 embeddings + disk cache → Task 4. ✓
- §4 `/query` flow + RRF → Tasks 6, 8, 10, 11. ✓
- §5 Layer-1 retrieval metrics → Tasks 7, 9; Layer-2 faithfulness → Task 12. ✓
- §6 empty-retrieval guard → Task 10 (answer.Generate); API retry note is execution detail (kept simple in plan). ✓
- §7 unit + integration tests, no-network → every task uses stubs; Task 13 integration. ✓
- §8 Makefile/README/config → Tasks 1, 14. ✓
- §9 resume bullet → Task 14. ✓

**Placeholder scan:** No TBD/TODO; every code step contains complete code. ✓

**Type consistency:** `embed.Embedder` / `embed.EmbedFunc` consistent across Tasks 4/8/10/11/13. `llm.Client` / `llm.Func` consistent across 10/11/12/13. `engine.Engine` methods (`RetrieveBM25/Dense/Hybrid`, `Doc`) used consistently. Module path identical everywhere. ✓

**Note on §6 API retry:** the spec mentions retry-with-backoff on embedding/LLM calls. To keep the plan focused this is omitted from tasks; add a small retry wrapper in `internal/llm` and `internal/embed` as a fast-follow if you want it (not required for the resume metrics).
