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
