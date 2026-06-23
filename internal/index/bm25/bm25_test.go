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
