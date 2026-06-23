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
