package answer

import (
	"context"
	"fmt"
	"regexp"
	"strings"

	"github.com/ishitasancheti29/hybrid-rag-go/internal/engine"
	"github.com/ishitasancheti29/hybrid-rag-go/internal/llm"
)

type Answer struct {
	Text      string   `json:"answer"`
	Citations []string `json:"citations"`
	Retrieved []string `json:"retrieved"`
}

const systemPrompt = `You answer strictly from the provided evidence. Cite every claim with the source id in square brackets like [d123]. If the evidence does not support an answer, say you cannot answer from the evidence.`

var citeRe = regexp.MustCompile(`\[([^\]]+)\]`)

func Generate(ctx context.Context, e *engine.Engine, client llm.Client, query string, topK int) (Answer, error) {
	ids, err := e.RetrieveHybrid(ctx, query, topK)
	if err != nil {
		return Answer{}, err
	}
	if len(ids) == 0 {
		return Answer{Text: "insufficient evidence to answer"}, nil
	}
	var sb strings.Builder
	for _, id := range ids {
		if d, ok := e.Doc(id); ok {
			sb.WriteString(fmt.Sprintf("[%s] %s %s\n", id, d.Title, d.Text))
		}
	}
	user := fmt.Sprintf("Evidence:\n%s\nQuestion: %s\nAnswer with citations.", sb.String(), query)
	text, err := client.Complete(ctx, systemPrompt, user)
	if err != nil {
		return Answer{}, err
	}
	cites := map[string]bool{}
	var citeList []string
	for _, m := range citeRe.FindAllStringSubmatch(text, -1) {
		if !cites[m[1]] {
			cites[m[1]] = true
			citeList = append(citeList, m[1])
		}
	}
	return Answer{Text: text, Citations: citeList, Retrieved: ids}, nil
}
