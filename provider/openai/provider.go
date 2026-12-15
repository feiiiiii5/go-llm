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

// See [llm.Provider.ProviderName]
func (p *Provider) ProviderName() llm.ProviderName {
	return ProviderNameOpenAI
}

// See [llm.Provider.ListModels]
func (p *Provider) ListModels(ctx context.Context) (llm.ModelInfos, error) {
	modelsList, err := p.client.ListModels(ctx)
	if err != nil {
		return nil, fmt.Errorf("failed to list OpenAI provider models (cause: %w)", err)
	}
	models := make(llm.ModelInfos, 0, len(modelsList.Models))
	for _, model := range modelsList.Models {
		models = append(models, modelToModelInfo(model))
	}
	models.Sort()
	return models, nil
}

func modelToModelInfo(model openai.Model) llm.ModelInfo {
	return llm.ModelInfo{
		ModelID: newModelID(model.ID),
		Name:    model.ID,
	}
}
