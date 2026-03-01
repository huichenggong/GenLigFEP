"""
genligdg.model.pocket_encoder
==============================
SE(3)-equivariant pocket encoder (4-layer, following FLOWR.ROOT §3.2).

Architecture per layer
-----------------------
  1. Equivariant self-attention
       - Invariant (scalar) message:  m_ij = MLP([h_i, h_j, ||x_i-x_j||, rbf(d_ij)])
       - Equivariant (vector) update: Δx_i = Σ_j (x_i - x_j) · MLP(m_ij)
  2. Equivariant feed-forward block
       - h_i  ← LayerNorm(h_i + MLP(h_i))
       - x_i  ← x_i + linear(h_i) ⊗ x_i    (gated equivariant update)

Output per pocket atom
-----------------------
  h_inv  : (N_p, d_enc_inv)    invariant scalar features  (d_enc_inv = 256)
  h_equi : (N_p, 3)            equivariant vector features (one 3-vector per atom)

These are consumed by LigandDecoder cross-attention layers.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor


class PocketEncoderLayer(nn.Module):
    """Single equivariant self-attention layer for the pocket encoder.

    Parameters
    ----------
    d_inv : int
        Invariant (scalar) feature dimension.
    n_heads : int
        Number of attention heads.
    rbf_centers : int
        Number of Gaussian RBF centres for distance embedding.
    max_radius : float
        Cutoff radius for neighbourhood construction.
    """

    def __init__(
        self,
        d_inv: int = 256,
        n_heads: int = 32,
        rbf_centers: int = 20,
        max_radius: float = 12.0,
    ) -> None:
        super().__init__()
        raise NotImplementedError

    def forward(
        self,
        h: Tensor,      # (N_p, d_inv)
        x: Tensor,      # (N_p, 3)
        edge_index: Tensor,  # (2, E_p)
        edge_feat: Tensor,   # (E_p, F_e)
    ) -> tuple[Tensor, Tensor]:
        """Return updated (h, x)."""
        raise NotImplementedError


class PocketEncoder(nn.Module):
    """4-layer SE(3)-equivariant encoder for the protein binding pocket.

    Parameters
    ----------
    in_feat : int
        Input node feature dimension (from PocketData.node_feat).
    d_inv : int
        Hidden invariant feature dimension (default 256).
    n_layers : int
        Number of equivariant self-attention layers (default 4).
    n_heads : int
        Attention heads per layer.
    rbf_centers : int
        RBF centres for distance embedding.
    max_radius : float
        Neighbourhood cutoff in Ångströms.
    """

    def __init__(
        self,
        in_feat: int,
        d_inv: int = 256,
        n_layers: int = 4,
        n_heads: int = 32,
        rbf_centers: int = 20,
        max_radius: float = 12.0,
    ) -> None:
        super().__init__()
        raise NotImplementedError

    def forward(
        self,
        node_feat: Tensor,   # (B, N_p, in_feat)  or (N_p, in_feat) unbatched
        coords: Tensor,      # (B, N_p, 3)
        mask: Tensor,        # (B, N_p)  bool, True = valid
    ) -> tuple[Tensor, Tensor]:
        """Encode the pocket.

        Returns
        -------
        h_inv  : (B, N_p, d_inv)  invariant features
        h_equi : (B, N_p, 3)      equivariant vector features
        """
        raise NotImplementedError
