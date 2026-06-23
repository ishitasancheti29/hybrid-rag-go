package llm

import "context"

type Client interface {
	Complete(ctx context.Context, system, user string) (string, error)
}

type Func func(ctx context.Context, system, user string) (string, error)

func (f Func) Complete(ctx context.Context, system, user string) (string, error) {
	return f(ctx, system, user)
}
