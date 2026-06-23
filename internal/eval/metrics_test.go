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
