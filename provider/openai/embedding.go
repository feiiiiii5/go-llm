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
	rsp, err := e.provider.client.CreateEmbeddings(ctx, openai.EmbeddingRequest{
		Input:      texts,
		Model:      openai.EmbeddingModel(e.model),
		Dimensions: e.dimension,
	})
	if err != nil {
		return nil, fmt.Errorf("failed to create embedding via OpenAI provider (cause: %w)", err)
	}
	embeddings := make([][]float32, 0, len(rsp.Data))
	for _, embedding := range rsp.Data {
		embeddings = append(embeddings, embedding.Embedding)
	}
	response := &llm.EmbedResponse{
		Embeddings: embeddings,
		ModelID:    llm.ModelID{ProviderName: ProviderNameOpenAI, ID: string(rsp.Model)},
	}
	return response, nil
}
