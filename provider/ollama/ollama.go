//
// Copyright (C) 2026 Holger de Carne
//
// This software may be modified and distributed under the terms
// of the MIT license. See the LICENSE file for details.

package ollama

import (
	"errors"
	"log/slog"
	"net/http"
	"net/url"

	"github.com/ollama/ollama/api"
	"github.com/tdrn-org/go-llm"
)

var ErrMissingAPIKey error = errors.New("missing API key")

// DefaultCloudURL defines the default base URL for Ollama Cloud access.
var DefaultCloudURL *url.URL = func() *url.URL {
	defaultCloudURL, err := url.Parse("https://ollama.com")
	if err != nil {
		panic(err)
	}
	return defaultCloudURL
}()

// DefaultServerURL defines the default base URL for Ollama Server access.
var DefaultServerURL *url.URL = func() *url.URL {
	defaultServerURL, err := url.Parse("http://localhost:11434")
	if err != nil {
		panic(err)
	}
	return defaultServerURL
}()

const (
	ProviderNameOllamaServer llm.ProviderName = "ollama-server"
	ProviderNameOllamaCloud  llm.ProviderName = "ollama-cloud"
)

type Provider struct {
	name   llm.ProviderName
	client *api.Client
	logger *slog.Logger
}

func NewServerProvider(baseURL *url.URL, apiKey string) (*Provider, error) {
	return newProvider(ProviderNameOllamaServer, baseURL, apiKey), nil
}

func NewCloudProvider(baseURL *url.URL, apiKey string) (*Provider, error) {
	if apiKey == "" {
		return nil, ErrMissingAPIKey
	}
	return newProvider(ProviderNameOllamaCloud, baseURL, apiKey), nil
}

func newProvider(name llm.ProviderName, baseURL *url.URL, apiKey string) *Provider {
	logger := slog.With(slog.String("provider", name.String()), slog.String("baseURL", baseURL.String()))
	httpClient := &http.Client{}
	if apiKey != "" {
		httpClient.Transport = &authorizationTransport{
			apiKey: apiKey,
			base:   http.DefaultTransport,
		}
	}
	p := &Provider{
		name:   name,
		client: api.NewClient(baseURL, httpClient),
		logger: logger,
	}
	return p
}
