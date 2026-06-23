package eval

import "testing"

func TestFaithfulnessRate(t *testing.T) {
	if r := FaithfulnessRate([]bool{true, true, false, true}); r != 0.75 {
		t.Fatalf("want 0.75 got %v", r)
	}
}
