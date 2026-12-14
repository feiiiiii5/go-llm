//
// Copyright (C) 2026 Holger de Carne
//
// This software may be modified and distributed under the terms
// of the MIT license. See the LICENSE file for details.

package openai

import (
	"context"
	"fmt"

	"github.com/sashabaranov/go-openai"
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
	return llm.ModelID{ProviderName: ProviderNameOpenAI, ID: e.model}
}

func (e *TextEmbedder) Embed(ctx context.Context, texts []string) (*llm.EmbedResponse, error) {
	if len(texts) == 0 {
		return &llm.EmbedResponse{Embeddings: [][]float32{}, ModelID: e.ModelID()}, nil
	}
	rsp, err := e.provider.client.CreateEmbeddings(ctx, openai.EmbeddingRequest{
		Input:      texts,
		Model:      openai.EmbeddingModel(e.model),
		Dimensions: e.dimension,
	})
	if err != nil {
		return nil, fmt.Errorf("failed to create embedding via OpenAI provider (cause: %w)", err)
	}
	if len(rsp.Data) != len(texts) {
		return nil, fmt.Errorf("OpenAI returned %d embeddings for %d inputs", len(rsp.Data), len(texts))
	}
	embeddings := make([][]float32, len(texts))
	seen := make([]bool, len(texts))
	for _, item := range rsp.Data {
		if item.Index < 0 || item.Index >= len(texts) || seen[item.Index] {
			return nil, fmt.Errorf("OpenAI returned an invalid or duplicate embedding index %d", item.Index)
		}
		seen[item.Index] = true
		embeddings[item.Index] = item.Embedding
	}
	dimension, err := embedding.Dimension(embeddings, len(texts))
	if err != nil {
		return nil, fmt.Errorf("invalid OpenAI embedding response: %w", err)
	}
	modelID := e.ModelID()
	if model := string(rsp.Model); model != "" {
		modelID.ID = model
	}
	return &llm.EmbedResponse{Embeddings: embeddings, Dimension: dimension, ModelID: modelID}, nil
}
