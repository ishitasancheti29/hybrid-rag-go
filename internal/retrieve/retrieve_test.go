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
