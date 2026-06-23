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
