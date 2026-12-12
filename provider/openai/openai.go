//
// Copyright (C) 2026 Holger de Carne
//
// This software may be modified and distributed under the terms
// of the MIT license. See the LICENSE file for details.

package openai

import (
	"log/slog"
	"net/url"

	"github.com/sashabaranov/go-openai"
	"github.com/tdrn-org/go-llm"
)

const ProviderNameOpenAI llm.ProviderName = "openai"

type Provider struct {
	client *openai.Client
	logger *slog.Logger
}

func NewProvider(baseURL *url.URL, apiKey string) (*Provider, error) {
	logger := slog.With(slog.String("provider", ProviderNameOpenAI.String()), slog.String("baseURL", baseURL.String()))
	clientConfig := openai.DefaultConfig(apiKey)
	clientConfig.BaseURL = baseURL.String()
	p := &Provider{
		client: openai.NewClientWithConfig(clientConfig),
		logger: logger,
	}
	return p, nil
}
