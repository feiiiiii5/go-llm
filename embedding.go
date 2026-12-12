//
// Copyright (C) 2026 Holger de Carne
//
// This software may be modified and distributed under the terms
// of the MIT license. See the LICENSE file for details.

package llm

import (
	"context"
)

type EmbedResponse struct {
	Embeddings [][]float32
	ModelID    ModelID
}

type TextEmbedder interface {
	Provider() Provider
	ModelID() ModelID
	Embed(ctx context.Context, texts []string) (*EmbedResponse, error)
}
