//
// Copyright (C) 2026 Holger de Carne
//
// This software may be modified and distributed under the terms
// of the MIT license. See the LICENSE file for details.

package llm

import (
	"context"
)

// EmbedResponse defines the result of an embed call.
type EmbedResponse struct {
	// Embeddings contains the LLM generated embeddings.
	Embeddings [][]float32
	// ModelID contains the identifier of the model used
	// to generated the embeddings.
	ModelID ModelID
}

// EmptyEmbedResponse creates an empty [EmbedResponse] for the given model id.
func EmptyEmbedResponse(modelID ModelID) *EmbedResponse {
	return &EmbedResponse{Embeddings: [][]float32{}, ModelID: modelID}
}

// TextEmbedder defines the interface for a text embedding generator.
type TextEmbedder interface {
	// Provider gets the [Provider] of this instance.
	Provider() Provider
	// ModelID gets the model id used for this instance.
	ModelID() ModelID
	// Embed generates the embeddings for the given input.
	Embed(ctx context.Context, texts []string) (*EmbedResponse, error)
}
