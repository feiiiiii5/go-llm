//
// Copyright (C) 2026 Holger de Carne
//
// This software may be modified and distributed under the terms
// of the MIT license. See the LICENSE file for details.

package llm

import (
	"context"
	"fmt"
	"slices"
	"strings"
)

type ProviderName string

func (name ProviderName) String() string {
	return string(name)
}

type Provider interface {
	ProviderName() ProviderName
	ListModels(ctx context.Context) (ModelInfos, error)
	NewTextEmbedder(model string, dimension int) TextEmbedder
}

type ModelID struct {
	ProviderName ProviderName
	ID           string
}

func CompareModelIDs(a, b ModelID) int {
	comparision := strings.Compare(a.ProviderName.String(), b.ProviderName.String())
	if comparision != 0 {
		return comparision
	}
	return strings.Compare(a.ID, b.ID)
}

type ModelInfo struct {
	ModelID
	Name string
}

func (model *ModelInfo) String() string {
	return fmt.Sprintf("%s:%s (%s)", model.ProviderName, model.ID, model.Name)
}

type ModelInfos []ModelInfo

func (models ModelInfos) Sort() {
	slices.SortFunc(models, func(a, b ModelInfo) int {
		return CompareModelIDs(a.ModelID, b.ModelID)
	})
}
