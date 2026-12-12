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
)

func (p *Provider) ProviderName() llm.ProviderName {
	return ProviderNameGoogle
}

func (p *Provider) ListModels(ctx context.Context) (llm.ModelInfos, error) {
	allModels := p.client.Models.All(ctx)
	models := make(llm.ModelInfos, 0)
	for model, err := range allModels {
		if err != nil {
			return nil, fmt.Errorf("failed to list Google GenAI provider models (cause: %w)", err)
		}
		models = append(models, llm.ModelInfo{
			ProviderName: ProviderNameGoogle,
			ID:           model.Name,
			Name:         model.DisplayName,
		})
	}
	models.Sort()
	return models, nil
}
