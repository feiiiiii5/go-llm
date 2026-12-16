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
)

// See [llm.Provider.NewTextEmbedder]
func (p *Provider) NewTextEmbedder(model string, dimension int) llm.TextEmbedder {
	return &textEmbedder{provider: p, model: model, dimension: dimension}
}

type textEmbedder struct {
	provider  *Provider
	model     string
	dimension int
}

// See [llm.TextEmbedder.Provider]
func (te *textEmbedder) Provider() llm.Provider {
	return te.provider
}

// See [llm.TextEmbedder.ModelID]
func (te *textEmbedder) ModelID() llm.ModelID {
	return te.provider.newModelID(te.model)
}

// See [llm.TextEmbedder.Embed]
func (te *textEmbedder) Embed(ctx context.Context, texts []string, _ llm.EmbedPurpose) (*llm.EmbedResponse, error) {
	if len(texts) == 0 {
		return llm.EmptyEmbedResponse(te.provider.newModelID(te.model)), nil
	}
	req := &api.EmbedRequest{
		Model:      te.model,
		Input:      texts,
		Dimensions: te.dimension,
	}
	rsp, err := te.provider.client.Embed(ctx, req)
	if err != nil {
		return nil, fmt.Errorf("failed to create embedding via Ollama provider (cause: %w)", err)
	}
	if len(texts) != len(rsp.Embeddings) {
		return nil, llm.ErrEmbeddingCountMismatch
	}
	response := &llm.EmbedResponse{
		Embeddings: rsp.Embeddings,
		ModelID:    te.provider.newModelID(rsp.Model),
	}
	return response, nil
}
