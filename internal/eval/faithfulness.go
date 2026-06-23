package eval

import (
	"context"
	"strings"

	"github.com/ishitasancheti29/hybrid-rag-go/internal/answer"
	"github.com/ishitasancheti29/hybrid-rag-go/internal/engine"
	"github.com/ishitasancheti29/hybrid-rag-go/internal/llm"
)

func FaithfulnessRate(results []bool) float64 {
	if len(results) == 0 {
		return 0
	}
	n := 0
	for _, r := range results {
		if r {
			n++
		}
	}
	return float64(n) / float64(len(results))
}

const judgeSystem = `You are a strict fact-checker. Reply with exactly "SUPPORTED" or "UNSUPPORTED".`

func JudgeFaithfulness(ctx context.Context, e *engine.Engine, client llm.Client, ans answer.Answer) (bool, error) {
	var ev strings.Builder
	for _, id := range ans.Citations {
		if d, ok := e.Doc(id); ok {
			ev.WriteString("[" + id + "] " + d.Title + " " + d.Text + "\n")
		}
	}
	user := "Evidence:\n" + ev.String() + "\nAnswer:\n" + ans.Text + "\nIs every claim in the answer supported by the cited evidence?"
	out, err := client.Complete(ctx, judgeSystem, user)
	if err != nil {
		return false, err
	}
	return strings.Contains(strings.ToUpper(out), "SUPPORTED") && !strings.Contains(strings.ToUpper(out), "UNSUPPORTED"), nil
}
