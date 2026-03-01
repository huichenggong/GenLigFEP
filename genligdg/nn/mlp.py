"""
genligdg.nn.mlp
================
Lightweight MLP with configurable depth, activation, and normalisation.
"""

from __future__ import annotations

import torch.nn as nn
from torch import Tensor


class MLP(nn.Module):
    """Multi-layer perceptron with LayerNorm and SiLU activation.

    Parameters
    ----------
    in_dim, out_dim : int
        Input and output dimensions.
    hidden_dim : int
        Hidden layer width (default = max(in_dim, out_dim)).
    n_layers : int
        Total number of linear layers (≥ 1).
    activation : str
        'silu' (default) | 'relu' | 'gelu'.
    norm : bool
        If True, applies LayerNorm after each hidden layer.
    residual : bool
        If True and in_dim == out_dim, adds a skip connection.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dim: int | None = None,
        n_layers: int = 2,
        activation: str = "silu",
        norm: bool = True,
        residual: bool = False,
    ) -> None:
        super().__init__()
        raise NotImplementedError

    def forward(self, x: Tensor) -> Tensor:
        raise NotImplementedError
