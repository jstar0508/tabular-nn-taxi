from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn

def default_embedding_size(num_categories: int) -> int:
    return min(50, max(4, (num_categories + 1) // 2))

class TabularRegressor(nn.Module):
    def __init__(
        self,
        cardinalities: List[int],
        n_num_features: int,
        hidden_dims: Tuple[int, int] = (256, 128),
        dropout: float = 0.2,
    ):
        super().__init__()

        self.embeddings = nn.ModuleList(
            [
                nn.Embedding(cardinality, default_embedding_size(cardinality))
                for cardinality in cardinalities
            ]
        )

        total_emb_dim = sum(default_embedding_size(c) for c in cardinalities)
        input_dim = total_emb_dim + n_num_features

        self.num_bn = nn.BatchNorm1d(n_num_features)

        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dims[0]),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dims[0]),
            nn.Dropout(dropout),

            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dims[1]),
            nn.Dropout(dropout),

            nn.Linear(hidden_dims[1], 1),
        )

    def forward(self, x_cat: torch.Tensor, x_num: torch.Tensor) -> torch.Tensor:
        emb_list = [emb_layer(x_cat[:, i]) for i, emb_layer in enumerate(self.embeddings)]
        x_cat_emb = torch.cat(emb_list, dim=1)
        x_num = self.num_bn(x_num)
        x = torch.cat([x_cat_emb, x_num], dim=1)
        return self.mlp(x)
