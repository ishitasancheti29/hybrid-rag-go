package dense

import (
	"math"
	"sort"
)

type Hit struct {
	DocID string
	Score float64
}

type VectorStore interface {
	Add(docID string, vec []float32)
	Search(query []float32, topN int) []Hit
}

type FlatStore struct {
	ids  []string
	vecs [][]float32
}

func NewFlat() *FlatStore { return &FlatStore{} }

func (s *FlatStore) Add(docID string, vec []float32) {
	s.ids = append(s.ids, docID)
	s.vecs = append(s.vecs, vec)
}

func (s *FlatStore) Search(query []float32, topN int) []Hit {
	hits := make([]Hit, 0, len(s.ids))
	for i, v := range s.vecs {
		hits = append(hits, Hit{DocID: s.ids[i], Score: cosine(query, v)})
	}
	sort.Slice(hits, func(i, j int) bool { return hits[i].Score > hits[j].Score })
	if topN > 0 && len(hits) > topN {
		hits = hits[:topN]
	}
	return hits
}

func cosine(a, b []float32) float64 {
	if len(a) != len(b) || len(a) == 0 {
		return 0
	}
	var dot, na, nb float64
	for i := range a {
		dot += float64(a[i]) * float64(b[i])
		na += float64(a[i]) * float64(a[i])
		nb += float64(b[i]) * float64(b[i])
	}
	if na == 0 || nb == 0 {
		return 0
	}
	return dot / (math.Sqrt(na) * math.Sqrt(nb))
}
