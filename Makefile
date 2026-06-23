.PHONY: test ingest eval serve
test:
	go test ./...
ingest:
	go run ./cmd/ingest --data ./data/scifact
eval:
	go run ./cmd/eval --data ./data/scifact
serve:
	go run ./cmd/server --data ./data/scifact
