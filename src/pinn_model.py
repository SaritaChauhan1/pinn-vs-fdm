"""Smooth Physics-Informed Neural Network (PINN) architecture."""

from typing import Sequence

import torch
import torch.nn as nn


class PINN(nn.Module):
    """Fully-connected MLP with Tanh activations and [-1, 1] input normalization.

    Args:
        in_dim: Input coordinate dimension (2 for 1D+time, 3 for 2D+time).
        out_dim: Output field dimension (1 for scalar temperature u).
        hidden_layers: Widths of each hidden layer.
        lb: Lower bounds for each input coordinate.
        ub: Upper bounds for each input coordinate.
    """

    def __init__(
        self,
        in_dim: int = 2,
        out_dim: int = 1,
        hidden_layers: Sequence[int] = (64, 64, 64, 64),
        lb: Sequence[float] = (0.0, 0.0),
        ub: Sequence[float] = (1.0, 1.0),
    ) -> None:
        super().__init__()
        if len(lb) != in_dim or len(ub) != in_dim:
            raise ValueError("lb and ub must have length equal to in_dim.")

        self.register_buffer("lb", torch.tensor(lb, dtype=torch.float32))
        self.register_buffer("ub", torch.tensor(ub, dtype=torch.float32))

        layers = []
        prev_dim = in_dim
        for width in hidden_layers:
            layers.append(nn.Linear(prev_dim, width))
            layers.append(nn.Tanh())
            prev_dim = width
        layers.append(nn.Linear(prev_dim, out_dim))

        self.net = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self) -> None:
        """Apply Xavier uniform initialization suited for Tanh networks."""
        for module in self.net:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        """Normalize coordinates to [-1, 1] and evaluate u(coords)."""
        lb = self.lb.to(dtype=coords.dtype, device=coords.device)
        ub = self.ub.to(dtype=coords.dtype, device=coords.device)
        scaled = 2.0 * (coords - lb) / (ub - lb) - 1.0
        return self.net(scaled)