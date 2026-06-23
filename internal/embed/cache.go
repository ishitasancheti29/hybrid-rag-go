package embed

import (
	"context"
	"crypto/sha256"
	"encoding/gob"
	"encoding/hex"
	"os"
	"path/filepath"
)

type Cached struct {
	inner Embedder
	dir   string
}

func NewCached(inner Embedder, dir string) *Cached {
	_ = os.MkdirAll(dir, 0o755)
	return &Cached{inner: inner, dir: dir}
}

func (c *Cached) keyPath(text string) string {
	sum := sha256.Sum256([]byte(text))
	return filepath.Join(c.dir, hex.EncodeToString(sum[:])+".gob")
}

func (c *Cached) Embed(ctx context.Context, texts []string) ([][]float32, error) {
	out := make([][]float32, len(texts))
	var missTexts []string
	var missIdx []int
	for i, t := range texts {
		if v, ok := c.read(t); ok {
			out[i] = v
		} else {
			missTexts = append(missTexts, t)
			missIdx = append(missIdx, i)
		}
	}
	if len(missTexts) > 0 {
		vecs, err := c.inner.Embed(ctx, missTexts)
		if err != nil {
			return nil, err
		}
		for j, v := range vecs {
			out[missIdx[j]] = v
			c.write(missTexts[j], v)
		}
	}
	return out, nil
}

func (c *Cached) read(text string) ([]float32, bool) {
	f, err := os.Open(c.keyPath(text))
	if err != nil {
		return nil, false
	}
	defer f.Close()
	var v []float32
	if err := gob.NewDecoder(f).Decode(&v); err != nil {
		return nil, false
	}
	return v, true
}

func (c *Cached) write(text string, v []float32) {
	f, err := os.Create(c.keyPath(text))
	if err != nil {
		return
	}
	defer f.Close()
	_ = gob.NewEncoder(f).Encode(v)
}
