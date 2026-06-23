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
)

func main() {
	data := flag.String("data", "./data/scifact", "dataset dir")
	flag.Parse()
	docs, err := corpus.LoadCorpus(*data + "/corpus.jsonl")
	if err != nil {
		log.Fatal(err)
	}
	key := os.Getenv("OPENAI_API_KEY")
	if key == "" {
		log.Fatal("OPENAI_API_KEY required")
	}
	emb := embed.NewCached(embed.NewOpenAI(key, ""), *data+"/.embcache")
	if _, err := engine.Build(context.Background(), docs, emb); err != nil {
		log.Fatal(err)
	}
	fmt.Printf("ingested %d docs, embeddings cached under %s/.embcache\n", len(docs), *data)
}
