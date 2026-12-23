"""Small graph-temporal forecasting models implemented with plain PyTorch."""
from __future__ import annotations

import torch
from torch import nn


class GraphTemporalForecaster(nn.Module):
    """Shared per-node GRU, optionally augmented with one-hop graph context.

    Input: [batch, lookback, nodes] standardized demand values.
    Output: [batch, nodes] standardized next-step predictions.

    This deliberately small baseline is not a reproduction of SG-Net. It is a
    transparent research baseline that is simple enough to audit and extend.
    """
    def __init__(self, hidden_size: int = 32, use_graph: bool = True, dropout: float = 0.0):
        super().__init__()
        self.use_graph = bool(use_graph)
        input_size = 2 if self.use_graph else 1
        self.gru = nn.GRU(input_size=input_size, hidden_size=hidden_size, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(hidden_size, hidden_size // 2 or 1), nn.ReLU(), nn.Linear(hidden_size // 2 or 1, 1))

    def forward(self, x: torch.Tensor, adjacency: torch.Tensor | None = None) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected x shape [batch, lookback, nodes], got {tuple(x.shape)}")
        batch, lookback, nodes = x.shape
        own = x.unsqueeze(-1)
        if self.use_graph:
            if adjacency is None:
                raise ValueError("Graph model requires adjacency [nodes,nodes].")
            if adjacency.shape != (nodes, nodes):
                raise ValueError(f"Adjacency has shape {tuple(adjacency.shape)}, expected {(nodes, nodes)}")
            neighbor = torch.einsum("nm,blm->bln", adjacency, x).unsqueeze(-1)
            features = torch.cat([own, neighbor], dim=-1)  # [B,L,N,2]
        else:
            features = own  # [B,L,N,1]
        # Treat each node as an independent sequence processed by shared GRU weights.
        features = features.permute(0, 2, 1, 3).reshape(batch * nodes, lookback, features.shape[-1])
        sequence, _ = self.gru(features)
        final = self.dropout(sequence[:, -1, :])
        forecast = self.head(final).reshape(batch, nodes)
        return forecast


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
