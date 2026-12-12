//
// Copyright (C) 2026 Holger de Carne
//
// This software may be modified and distributed under the terms
// of the MIT license. See the LICENSE file for details.

package google

import (
	"context"
	"fmt"

	"github.com/tdrn-org/go-llm"
	"google.golang.org/genai"
)

func (p *Provider) NewTextEmbedder(model string, dimension int) llm.TextEmbedder {
	return &TextEmbedder{provider: p, model: model, dimension: int32(dimension)}
}

type TextEmbedder struct {
	provider  *Provider
	model     string
	dimension int32
}

func (e *TextEmbedder) Provider() llm.Provider {
	return e.provider
}

func (e *TextEmbedder) ModelID() llm.ModelID {
	return llm.ModelID{ProviderName: ProviderNameGoogle, ID: e.model}
}

func (e *TextEmbedder) Embed(ctx context.Context, texts []string) (*llm.EmbedResponse, error) {
	contents := make([]*genai.Content, 0, len(texts))
	for _, text := range texts {
		contents = append(contents, genai.NewContentFromText(text, genai.RoleUser))
	}
	var outputDimensionality *int32
	if e.dimension > 0 {
		outputDimensionality = &e.dimension
	}
	rsp, err := e.provider.client.Models.EmbedContent(ctx, e.model, contents, &genai.EmbedContentConfig{
		TaskType:             "",
		OutputDimensionality: outputDimensionality,
	})
	if err != nil {
		return nil, fmt.Errorf("failed to create embedding via Google GenAI provider (cause: %w)", err)
	}
	embeddings := make([][]float32, 0, len(rsp.Embeddings))
	for _, embedding := range rsp.Embeddings {
		embeddings = append(embeddings, embedding.Values)
	}
	response := &llm.EmbedResponse{
		Embeddings: embeddings,
		ModelID:    llm.ModelID{ProviderName: ProviderNameGoogle, ID: e.model},
	}
	return response, nil
}
