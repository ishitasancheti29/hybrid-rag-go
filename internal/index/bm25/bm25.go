package bm25

import (
	"math"
	"regexp"
	"sort"
	"strings"

	"github.com/ishitasancheti29/hybrid-rag-go/internal/corpus"
)

type Hit struct {
	DocID string
	Score float64
}

type Index struct {
	k1, b    float64
	docIDs   []string
	docLen   []int
	avgLen   float64
	postings map[string][]posting // term -> docs containing it
	docFreq  map[string]int        // term -> # docs containing it
	nDocs    int
}

type posting struct {
	docIdx int
	tf     int
}

var tokenRe = regexp.MustCompile(`[a-z0-9]+`)

func tokenize(s string) []string {
	return tokenRe.FindAllString(strings.ToLower(s), -1)
}

func New(docs []corpus.Doc, k1, b float64) *Index {
	ix := &Index{
		k1: k1, b: b,
		postings: map[string][]posting{},
		docFreq:  map[string]int{},
		nDocs:    len(docs),
	}
	totalLen := 0
	for i, d := range docs {
		toks := tokenize(d.Title + " " + d.Text)
		ix.docIDs = append(ix.docIDs, d.ID)
		ix.docLen = append(ix.docLen, len(toks))
		totalLen += len(toks)
		tf := map[string]int{}
		for _, t := range toks {
			tf[t]++
		}
		for term, c := range tf {
			ix.postings[term] = append(ix.postings[term], posting{docIdx: i, tf: c})
			ix.docFreq[term]++
		}
	}
	if len(docs) > 0 {
		ix.avgLen = float64(totalLen) / float64(len(docs))
	}
	return ix
}

func (ix *Index) idf(term string) float64 {
	n := float64(ix.docFreq[term])
	if n == 0 {
		return 0
	}
	return math.Log(1 + (float64(ix.nDocs)-n+0.5)/(n+0.5))
}

func (ix *Index) Search(query string, topN int) []Hit {
	scores := map[int]float64{}
	for _, term := range tokenize(query) {
		idf := ix.idf(term)
		if idf == 0 {
			continue
		}
		for _, p := range ix.postings[term] {
			dl := float64(ix.docLen[p.docIdx])
			tf := float64(p.tf)
			denom := tf + ix.k1*(1-ix.b+ix.b*dl/ix.avgLen)
			scores[p.docIdx] += idf * (tf * (ix.k1 + 1)) / denom
		}
	}
	hits := make([]Hit, 0, len(scores))
	for idx, s := range scores {
		hits = append(hits, Hit{DocID: ix.docIDs[idx], Score: s})
	}
	sort.Slice(hits, func(i, j int) bool { return hits[i].Score > hits[j].Score })
	if topN > 0 && len(hits) > topN {
		hits = hits[:topN]
	}
	return hits
}
