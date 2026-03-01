"""
genligdg.nn.equivariant
========================
SE(3)-equivariant building blocks.

GaussianRBF
-----------
  Encodes pairwise distances d into a fixed-length feature vector using
  Gaussian radial basis functions:
    φ_k(d) = exp( -(d - μ_k)² / (2σ²) )
  Centres μ_k are equally spaced in [d_min, d_max].

GatedEquivBlock   (Schütt et al., 2021 / PaiNN)
---------------
  Combines invariant scalar h ∈ R^d and equivariant vector V ∈ R^(d×3):
    s, v_gate = split( Linear(h) )          # two d-dim halves
    f = s ⊙ ||v_gate||                      # invariant scalar output

EquivMPLayer
------------
  One layer of equivariant message passing:
    m_ij  = MLP([h_i, h_j, ||x_i-x_j||, RBF(d_ij), edge_feat])
    Δh_i  = Σ_j α_ij · m_ij                               [attention-weighted]
    Δx_i  = Σ_j (x_i - x_j) · MLP_x(m_ij)                [equivariant]
  where α_ij are softmax attention weights over the k-NN neighbourhood.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
from torch import Tensor


class GaussianRBF(nn.Module):
    """Gaussian radial basis function distance embedding.

    Parameters
    ----------
    n_centers : int
        Number of RBF centres (feature dimension).
    d_min, d_max : float
        Range of pairwise distances in Ångströms.
    trainable : bool
        If True, centres and widths are learnable parameters.
    """

    def __init__(
        self,
        n_centers: int = 20,
        d_min: float = 0.0,
        d_max: float = 12.0,
        trainable: bool = False,
    ) -> None:
        super().__init__()
        raise NotImplementedError

    def forward(self, d: Tensor) -> Tensor:
        """Map distances (...,) → RBF features (..., n_centers)."""
        raise NotImplementedError


class GatedEquivBlock(nn.Module):
    """Gated equivariant block converting (h, V) → invariant feature f."""

    def __init__(self, d_inv: int) -> None:
        super().__init__()
        raise NotImplementedError

    def forward(self, h: Tensor, V: Tensor) -> Tensor:
        """
        Parameters
        ----------
        h : (..., d_inv)   invariant scalar features
        V : (..., 3)       equivariant vector features (one 3-vector per node)

        Returns
        -------
        f : (..., d_inv)   invariant output
        """
        raise NotImplementedError


class EquivMPLayer(nn.Module):
    """Equivariant message-passing layer (EGNN-style with attention).

    Parameters
    ----------
    d_inv : int
        Node feature dimension.
    d_edge : int
        Edge feature dimension (RBF + connection type).
    n_heads : int
        Number of attention heads.
    update_coords : bool
        Whether this layer updates coordinates (False for protein atoms in
        a fixed-pocket setting).
    """

    def __init__(
        self,
        d_inv: int,
        d_edge: int,
        n_heads: int = 32,
        update_coords: bool = True,
    ) -> None:
        super().__init__()
        raise NotImplementedError

    def forward(
        self,
        h: Tensor,           # (N, d_inv)
        x: Tensor,           # (N, 3)
        edge_index: Tensor,  # (2, E)
        edge_feat: Tensor,   # (E, d_edge)
        coord_mask: Tensor | None = None,  # (N,) bool; if False, skip coord update
    ) -> tuple[Tensor, Tensor]:
        """Return updated (h, x)."""
        raise NotImplementedError
