package corpus

import "testing"

func TestLoadCorpus(t *testing.T) {
	docs, err := LoadCorpus("testdata/corpus.jsonl")
	if err != nil {
		t.Fatal(err)
	}
	if len(docs) != 2 {
		t.Fatalf("want 2 docs, got %d", len(docs))
	}
	if docs[0].ID != "d1" || docs[0].Title != "Aspirin" {
		t.Fatalf("bad doc[0]: %+v", docs[0])
	}
}

func TestLoadQrels(t *testing.T) {
	q, err := LoadQrels("testdata/qrels.tsv")
	if err != nil {
		t.Fatal(err)
	}
	if q["q1"]["d1"] != 1 {
		t.Fatalf("want rel 1, got %d", q["q1"]["d1"])
	}
}
