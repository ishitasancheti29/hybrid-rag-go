package retrieve

import "sort"

type Result struct {
	DocID string
	Score float64
}

// RRF fuses ranked docID lists. score(d) = sum 1/(k + rank), rank is 1-based.
func RRF(lists [][]string, k float64, topN int) []Result {
	scores := map[string]float64{}
	for _, list := range lists {
		for rank, id := range list {
			scores[id] += 1.0 / (k + float64(rank+1))
		}
	}
	out := make([]Result, 0, len(scores))
	for id, s := range scores {
		out = append(out, Result{DocID: id, Score: s})
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Score == out[j].Score {
			return out[i].DocID < out[j].DocID
		}
		return out[i].Score > out[j].Score
	})
	if topN > 0 && len(out) > topN {
		out = out[:topN]
	}
	return out
}
