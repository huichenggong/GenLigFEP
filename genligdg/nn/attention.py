"""
genligdg.nn.attention
======================
Equivariant self- and cross-attention modules.

EquivSelfAttention
------------------
  Multi-head attention where keys/queries/values include both invariant scalar
  features h and equivariant geometric features derived from pairwise vectors.
  Geometric pairwise features (FLOWR.ROOT §3.3):
    D = Q_geo - K_geo      (difference tensor, R^(N_q × N_k × 3 × d))
    S = ||D||₂             (distance feature, R^(N_q × N_k × d))
    C = Q_geo × K_geo      (cross-product, R^(N_q × N_k × 3 × d))
  S and C are stacked into the pairwise message before softmax.

EquivCrossAttention
-------------------
  Ligand-to-pocket cross-attention.  Queries come from ligand atoms,
  keys and values from pocket atoms.  Same geometric pairwise features.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class EquivSelfAttention(nn.Module):
    """Equivariant multi-head self-attention.

    Parameters
    ----------
    d_inv : int
        Node feature dimension.
    n_heads : int
        Number of attention heads (d_inv must be divisible by n_heads).
    use_geo_features : bool
        If True, includes S and C pairwise geometric features.
    """

    def __init__(
        self,
        d_inv: int,
        n_heads: int = 32,
        use_geo_features: bool = True,
    ) -> None:
        super().__init__()
        raise NotImplementedError

    def forward(
        self,
        h: Tensor,      # (B, N, d_inv)  or  (N, d_inv) unbatched
        x: Tensor,      # (B, N, 3)
        mask: Tensor,   # (B, N) bool, True = valid
    ) -> tuple[Tensor, Tensor]:
        """Return updated (h, x)."""
        raise NotImplementedError


class EquivCrossAttention(nn.Module):
    """Equivariant cross-attention from ligand atoms (queries) to pocket (keys/values).

    Parameters
    ----------
    d_q : int   Query (ligand) feature dimension.
    d_k : int   Key/value (pocket) feature dimension.
    n_heads : int
    """

    def __init__(self, d_q: int, d_k: int, n_heads: int = 32) -> None:
        super().__init__()
        raise NotImplementedError

    def forward(
        self,
        h_q: Tensor,         # (B, N_l, d_q)   ligand query features
        x_q: Tensor,         # (B, N_l, 3)
        h_k: Tensor,         # (B, N_p, d_k)   pocket key features
        x_k: Tensor,         # (B, N_p, 3)
        h_equi_k: Tensor,    # (B, N_p, 3)     pocket equivariant features
        key_mask: Tensor,    # (B, N_p) bool
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return (h_q_updated, x_q_updated, attn_weights).

        attn_weights : (B, N_l, N_p)  used as interaction features in AffinityHead.
        """
        raise NotImplementedError
