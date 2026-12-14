//
// Copyright (C) 2026 Holger de Carne
//
// This software may be modified and distributed under the terms
// of the MIT license. See the LICENSE file for details.

package ollama

import (
	"context"
	"fmt"

	"github.com/ollama/ollama/api"
	"github.com/tdrn-org/go-llm"
	"github.com/tdrn-org/go-llm/internal/embedding"
)

func (p *Provider) NewTextEmbedder(model string, dimension int) llm.TextEmbedder {
	return &TextEmbedder{provider: p, model: model, dimension: dimension}
}

type TextEmbedder struct {
	provider  *Provider
	model     string
	dimension int
}

func (e *TextEmbedder) Provider() llm.Provider {
	return e.provider
}

func (e *TextEmbedder) ModelID() llm.ModelID {
	return llm.ModelID{ProviderName: e.provider.name, ID: e.model}
}

func (e *TextEmbedder) Embed(ctx context.Context, texts []string) (*llm.EmbedResponse, error) {
	if len(texts) == 0 {
		return &llm.EmbedResponse{Embeddings: [][]float32{}, ModelID: e.ModelID()}, nil
	}
	req := &api.EmbedRequest{
		Model:      e.model,
		Input:      texts,
		Dimensions: e.dimension,
	}
	rsp, err := e.provider.client.Embed(ctx, req)
	if err != nil {
		return nil, fmt.Errorf("failed to create embedding via Ollama provider (cause: %w)", err)
	}
	embeddings := rsp.Embeddings
	dimension, err := embedding.Dimension(embeddings, len(texts))
	if err != nil {
		return nil, fmt.Errorf("invalid Ollama embedding response: %w", err)
	}
	modelID := e.ModelID()
	if model := rsp.Model; model != "" {
		modelID.ID = model
	}
	return &llm.EmbedResponse{Embeddings: embeddings, Dimension: dimension, ModelID: modelID}, nil
}
