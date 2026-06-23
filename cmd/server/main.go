package main

import (
	"context"
	"encoding/json"
	"flag"
	"log"
	"net/http"
	"os"

	"github.com/ishitasancheti29/hybrid-rag-go/internal/answer"
	"github.com/ishitasancheti29/hybrid-rag-go/internal/corpus"
	"github.com/ishitasancheti29/hybrid-rag-go/internal/embed"
	"github.com/ishitasancheti29/hybrid-rag-go/internal/engine"
	"github.com/ishitasancheti29/hybrid-rag-go/internal/llm"
)

func newRouter(e *engine.Engine, client llm.Client) http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/healthz", func(w http.ResponseWriter, _ *http.Request) { w.Write([]byte("ok")) })
	mux.HandleFunc("/search", func(w http.ResponseWriter, r *http.Request) {
		ids, err := e.RetrieveHybrid(r.Context(), r.URL.Query().Get("q"), 10)
		if err != nil {
			http.Error(w, err.Error(), 500)
			return
		}
		writeJSON(w, map[string]any{"results": ids})
	})
	mux.HandleFunc("/query", func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			Query string `json:"query"`
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			http.Error(w, "bad request", 400)
			return
		}
		ans, err := answer.Generate(r.Context(), e, client, body.Query, 5)
		if err != nil {
			http.Error(w, err.Error(), 500)
			return
		}
		writeJSON(w, ans)
	})
	return mux
}

func writeJSON(w http.ResponseWriter, v any) {
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(v)
}

func main() {
	data := flag.String("data", "./data/scifact", "dataset dir")
	addr := flag.String("addr", ":8080", "listen addr")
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
	e, err := engine.Build(context.Background(), docs, emb)
	if err != nil {
		log.Fatal(err)
	}
	client := llm.NewOpenAIChat(key, "")
	log.Printf("serving on %s", *addr)
	log.Fatal(http.ListenAndServe(*addr, newRouter(e, client)))
}
