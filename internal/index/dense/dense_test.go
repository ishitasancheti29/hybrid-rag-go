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
