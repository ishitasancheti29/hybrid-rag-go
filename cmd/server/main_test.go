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
