//
// Copyright (C) 2026 Holger de Carne
//
// This software may be modified and distributed under the terms
// of the MIT license. See the LICENSE file for details.

package ollama

import (
	"context"
	"fmt"

	"github.com/tdrn-org/go-llm"
)

func (p *Provider) ProviderName() llm.ProviderName {
	return p.name
}

func (p *Provider) ListModels(ctx context.Context) (llm.ModelInfos, error) {
	response, err := p.client.List(ctx)
	if err != nil {
		return nil, fmt.Errorf("failed to list Ollama provider models (cause: %w)", err)
	}
	models := make(llm.ModelInfos, 0, len(response.Models))
	for _, model := range response.Models {
		models = append(models, llm.ModelInfo{
			ProviderName: p.name,
			ID:           model.Model,
			Name:         model.Name,
		})
	}
	models.Sort()
	return models, nil
}
