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
	apimodel "github.com/ollama/ollama/types/model"
	"github.com/tdrn-org/go-llm"
)

// See [llm.Provider.ProviderName]
func (p *Provider) ProviderName() llm.ProviderName {
	return p.name
}

// See [llm.Provider.ListModels]
func (p *Provider) ListModels(ctx context.Context) (llm.ModelInfos, error) {
	response, err := p.client.List(ctx)
	if err != nil {
		return nil, fmt.Errorf("failed to list Ollama provider models (cause: %w)", err)
	}
	models := make(llm.ModelInfos, 0, len(response.Models))
	for _, model := range response.Models {
		models = append(models, p.listModelResponseToModelInfo(model))
	}
	models.Sort()
	return models, nil
}

func (p *Provider) listModelResponseToModelInfo(model api.ListModelResponse) llm.ModelInfo {
	var capabilities llm.ModelCapabilities
	for _, capability := range model.Capabilities {
		switch capability {
		case apimodel.CapabilityVision:
			capabilities.Set(llm.ModelCapabilityVision)
		case apimodel.CapabilityEmbedding:
			capabilities.Set(llm.ModelCapabilityEmbed)
		}
	}
	return llm.ModelInfo{
		ModelID:      p.newModelID(model.Model),
		Name:         model.Name,
		Capabilities: capabilities,
	}
}
