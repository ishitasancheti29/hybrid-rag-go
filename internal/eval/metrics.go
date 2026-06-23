package eval

import "math"

func relevant(rel map[string]int, id string) bool { return rel[id] > 0 }

func PrecisionAtK(ranked []string, rel map[string]int, k int) float64 {
	if k <= 0 {
		return 0
	}
	hits := 0
	for i := 0; i < k && i < len(ranked); i++ {
		if relevant(rel, ranked[i]) {
			hits++
		}
	}
	return float64(hits) / float64(k)
}

func RecallAtK(ranked []string, rel map[string]int, k int) float64 {
	total := 0
	for _, v := range rel {
		if v > 0 {
			total++
		}
	}
	if total == 0 {
		return 0
	}
	hits := 0
	for i := 0; i < k && i < len(ranked); i++ {
		if relevant(rel, ranked[i]) {
			hits++
		}
	}
	return float64(hits) / float64(total)
}

func NDCGAtK(ranked []string, rel map[string]int, k int) float64 {
	dcg := 0.0
	for i := 0; i < k && i < len(ranked); i++ {
		g := float64(rel[ranked[i]])
		if g > 0 {
			dcg += g / math.Log2(float64(i+2))
		}
	}
	// ideal ranking: all relevant docs sorted by gain desc
	gains := []float64{}
	for _, v := range rel {
		if v > 0 {
			gains = append(gains, float64(v))
		}
	}
	// simple insertion sort desc (small lists)
	for i := 1; i < len(gains); i++ {
		for j := i; j > 0 && gains[j] > gains[j-1]; j-- {
			gains[j], gains[j-1] = gains[j-1], gains[j]
		}
	}
	idcg := 0.0
	for i := 0; i < k && i < len(gains); i++ {
		idcg += gains[i] / math.Log2(float64(i+2))
	}
	if idcg == 0 {
		return 0
	}
	return dcg / idcg
}
