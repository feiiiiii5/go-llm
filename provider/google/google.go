//
// Copyright (C) 2026 Holger de Carne
//
// This software may be modified and distributed under the terms
// of the MIT license. See the LICENSE file for details.

package google

import (
	"context"
	"fmt"
	"log/slog"

	"github.com/tdrn-org/go-llm"
	"google.golang.org/genai"
)

const ProviderNameGoogle llm.ProviderName = "google"

type Provider struct {
	client *genai.Client
	logger *slog.Logger
}

func NewProvider(ctx context.Context, apiKey string) (*Provider, error) {
	logger := slog.With(slog.String("provider", ProviderNameGoogle.String()))
	clientConfig := &genai.ClientConfig{
		APIKey:  apiKey,
		Backend: genai.BackendGeminiAPI,
	}
	client, err := genai.NewClient(ctx, clientConfig)
	if err != nil {
		return nil, fmt.Errorf("failed to create Google GenAI client (cause: %w)", err)
	}
	p := &Provider{
		client: client,
		logger: logger,
	}
	return p, nil
}
