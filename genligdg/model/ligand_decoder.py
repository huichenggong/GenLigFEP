"""
genligdg.model.ligand_decoder
==============================
SE(3)-equivariant ligand decoder with cross-attention to pocket (12-layer,
following FLOWR.ROOT §3.2).

Each layer contains:
  1. Ligand equivariant self-attention
       - Attends over current ligand atom states {h_i, x_i}
       - Updates both scalar (h) and coordinate (x) representations
  2. Pocket cross-attention
       - Each ligand atom queries pocket atoms:
           context = CrossAttn(q=h_lig_i, k=h_inv_pocket, v=h_equi_pocket)
       - Pairwise geometric features (FLOWR.ROOT §3.3):
           D = Q[:,:,1,:] - K[:,1,:,:]   (difference tensor)
           S = ||D||₂                    (distance features)
           C = Q[:,:,1,:] × K[:,1,:,:]   (cross-product features)
         S and C are stacked into the pairwise message tensor.
  3. Equivariant feed-forward block

Additional geometric features in message passing (FLOWR.ROOT §3.3)
-------------------------------------------------------------------
Residual coordinate updates with Gaussian RBF expansion applied to
layer-wise latent message-passing outputs.

Output
------
The final hidden states are passed to the three output heads:
  StructureHead, AffinityHead, ConfidenceHead.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor


class LigandSelfAttentionLayer(nn.Module):
    """Equivariant self-attention over ligand atoms.

    Parameters
    ----------
    d_inv : int
        Invariant feature dimension.
    n_heads : int
        Number of attention heads.
    """

    def __init__(self, d_inv: int = 384, n_heads: int = 32) -> None:
        super().__init__()
        raise NotImplementedError

    def forward(
        self,
        h: Tensor,          # (B, N_l, d_inv)
        x: Tensor,          # (B, N_l, 3)
        edge_index: Tensor, # (2, E_l)  bond graph
        mask: Tensor,       # (B, N_l) bool
    ) -> tuple[Tensor, Tensor]:
        raise NotImplementedError


class PocketCrossAttentionLayer(nn.Module):
    """Cross-attention from ligand atoms to pocket atom features.

    Integrates pairwise geometric features S and C (FLOWR.ROOT §3.3):
      - S = ||D||₂          (inter-atomic distance features)
      - C = Q × K           (cross-product orientation features)

    Parameters
    ----------
    d_inv_lig : int
        Ligand invariant feature dimension.
    d_inv_pocket : int
        Pocket invariant feature dimension (from PocketEncoder).
    n_heads : int
        Number of cross-attention heads.
    """

    def __init__(
        self,
        d_inv_lig: int = 384,
        d_inv_pocket: int = 256,
        n_heads: int = 32,
    ) -> None:
        super().__init__()
        raise NotImplementedError

    def forward(
        self,
        h_lig: Tensor,      # (B, N_l, d_inv_lig)   ligand scalar features
        x_lig: Tensor,      # (B, N_l, 3)            ligand coordinates
        h_pocket: Tensor,   # (B, N_p, d_inv_pocket) pocket scalar features
        x_pocket: Tensor,   # (B, N_p, 3)            pocket coordinates
        h_equi_pocket: Tensor,  # (B, N_p, 3)        pocket equivariant features
        pocket_mask: Tensor,    # (B, N_p) bool
    ) -> tuple[Tensor, Tensor]:
        """Return updated (h_lig, x_lig)."""
        raise NotImplementedError


class LigandDecoderLayer(nn.Module):
    """One full decoder layer: self-attention → cross-attention → feed-forward."""

    def __init__(
        self,
        d_inv_lig: int = 384,
        d_inv_pocket: int = 256,
        n_heads: int = 32,
    ) -> None:
        super().__init__()
        raise NotImplementedError

    def forward(
        self,
        h_lig: Tensor,
        x_lig: Tensor,
        edge_index_lig: Tensor,
        lig_mask: Tensor,
        h_pocket: Tensor,
        x_pocket: Tensor,
        h_equi_pocket: Tensor,
        pocket_mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        raise NotImplementedError


class LigandDecoder(nn.Module):
    """12-layer SE(3)-equivariant ligand decoder.

    Parameters
    ----------
    in_feat : int
        Combined embedding size of atom type + charge + hybridisation tokens.
    d_inv : int
        Invariant hidden feature dimension (default 384).
    d_inv_pocket : int
        Pocket encoder output dimension (default 256).
    n_layers : int
        Number of decoder layers (default 12).
    n_heads : int
        Attention heads.
    """

    def __init__(
        self,
        in_feat: int,
        d_inv: int = 384,
        d_inv_pocket: int = 256,
        n_layers: int = 12,
        n_heads: int = 32,
    ) -> None:
        super().__init__()
        raise NotImplementedError

    def forward(
        self,
        lig_coords: Tensor,     # (B, N_l, 3)   noisy ligand coordinates x_t
        lig_type: Tensor,       # (B, N_l)       noisy atom-type indices
        lig_charge: Tensor,     # (B, N_l)       noisy charge bin indices
        lig_hybrid: Tensor,     # (B, N_l)       noisy hybridisation indices
        lig_bond_index: Tensor, # (2, E_l)       bond adjacency (fixed topology)
        lig_mask: Tensor,       # (B, N_l) bool
        h_pocket: Tensor,       # (B, N_p, d_inv_pocket)
        x_pocket: Tensor,       # (B, N_p, 3)
        h_equi_pocket: Tensor,  # (B, N_p, 3)
        pocket_mask: Tensor,    # (B, N_p) bool
        t: Tensor,              # (B,)  flow time in [0, 1]
    ) -> tuple[Tensor, Tensor]:
        """Denoise the ligand.

        Returns
        -------
        h_out : (B, N_l, d_inv)   final hidden states (passed to output heads)
        x_out : (B, N_l, 3)       predicted clean coordinates x̂₀
        """
        raise NotImplementedError
