package engine_test

import (
	"context"
	"testing"

	"github.com/ishitasancheti29/hybrid-rag-go/internal/answer"
	"github.com/ishitasancheti29/hybrid-rag-go/internal/corpus"
	"github.com/ishitasancheti29/hybrid-rag-go/internal/embed"
	"github.com/ishitasancheti29/hybrid-rag-go/internal/engine"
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
	e, err := engine.Build(context.Background(), docs, emb)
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
