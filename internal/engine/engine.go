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
