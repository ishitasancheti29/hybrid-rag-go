package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"os"

	"github.com/ishitasancheti29/hybrid-rag-go/internal/corpus"
	"github.com/ishitasancheti29/hybrid-rag-go/internal/embed"
	"github.com/ishitasancheti29/hybrid-rag-go/internal/engine"
	"github.com/ishitasancheti29/hybrid-rag-go/internal/eval"
)

type row struct {
	mode           string
	p5, r10, ndcg10 float64
}

func main() {
	data := flag.String("data", "./data/scifact", "dataset dir")
	flag.Parse()
	docs, _ := corpus.LoadCorpus(*data + "/corpus.jsonl")
	queries, _ := corpus.LoadQueries(*data + "/queries.jsonl")
	qrels, _ := corpus.LoadQrels(*data + "/qrels/test.tsv")
	key := os.Getenv("OPENAI_API_KEY")
	if key == "" {
		log.Fatal("OPENAI_API_KEY required")
	}
	emb := embed.NewCached(embed.NewOpenAI(key, ""), *data+"/.embcache")
	e, err := engine.Build(context.Background(), docs, emb)
	if err != nil {
		log.Fatal(err)
	}
	modes := []string{"bm25", "dense", "hybrid"}
	var rows []row
	for _, m := range modes {
		var sp5, sr10, sn float64
		var n int
		for _, q := range queries {
			rel := qrels[q.ID]
			if len(rel) == 0 {
				continue
			}
			var ids []string
			switch m {
			case "bm25":
				ids = e.RetrieveBM25(q.Text, 10)
			case "dense":
				ids, _ = e.RetrieveDense(context.Background(), q.Text, 10)
			default:
				ids, _ = e.RetrieveHybrid(context.Background(), q.Text, 10)
			}
			sp5 += eval.PrecisionAtK(ids, rel, 5)
			sr10 += eval.RecallAtK(ids, rel, 10)
			sn += eval.NDCGAtK(ids, rel, 10)
			n++
		}
		rows = append(rows, row{m, sp5 / float64(n), sr10 / float64(n), sn / float64(n)})
	}
	out := "| mode | precision@5 | recall@10 | nDCG@10 |\n|---|---|---|---|\n"
	for _, r := range rows {
		out += fmt.Sprintf("| %s | %.3f | %.3f | %.3f |\n", r.mode, r.p5, r.r10, r.ndcg10)
	}
	fmt.Print(out)
	_ = os.WriteFile(*data+"/../results.md", []byte("# Eval Results\n\n"+out), 0o644)
}
