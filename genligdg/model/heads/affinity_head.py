"""
genligdg.model.heads.affinity_head
=====================================
Multi-endpoint binding affinity prediction head (FLOWR.ROOT §3.4).

Architecture
------------
Three gated-equivariant pooling streams → concatenation → MLP → 4 outputs:

  1. Ligand pooling
       f_lig_i  = GatedEquiv(h_lig_i, x_lig_i)      per atom
       z_lig    = MLP_lig([mean(f_lig)/C, sum(f_lig)/|L|])

  2. Pocket pooling
       f_pock_j = GatedEquiv(h_pock_j, x_pock_j)    per atom
       z_pock   = MLP_pock(mean(f_pock))

  3. Interaction pooling (masked edge aggregation)
       z_int    = MLP_int( Σ_{i,j} e_ij·m_i·m_j / Σ m_i·m_j )
       where e_ij are cross-attention scores from the last decoder layer.

  z = concat(z_lig, z_pock, z_int)
  y = ReLU(MLP_affinity(z))   →  (B, 4)  [pIC50, pKi, pKd, pEC50]

Loss
----
  L_affinity = Huber( y_pred, y_true )   averaged over non-NaN endpoints.

Notes
-----
  - Trained jointly with StructureHead; StopGrad is NOT applied by default
    (unlike FlowDock).  The user may optionally enable StopGrad on x_pred
    passed into the affinity head via `detach_coords=True`.
  - C = 100 is used as the ligand normalisation constant (FLOWR.ROOT).
  - Conversion to ΔG:  ΔG = -RT ln(10) · pX  at T=298 K.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

AFFINITY_ENDPOINTS = ["pIC50", "pKi", "pKd", "pEC50"]
NUM_ENDPOINTS = len(AFFINITY_ENDPOINTS)
_LIGAND_NORM_CONST = 100.0   # C in FLOWR.ROOT


class GatedEquivBlock(nn.Module):
    """Gated equivariant block (Schütt et al., 2021).

    Combines invariant scalar h and equivariant vector x into a single
    invariant feature suitable for pooling.

    Parameters
    ----------
    d_inv : int   Invariant feature dimension.
    """

    def __init__(self, d_inv: int) -> None:
        super().__init__()
        raise NotImplementedError

    def forward(self, h: Tensor, x: Tensor) -> Tensor:
        """Return invariant feature f of shape (..., d_inv)."""
        raise NotImplementedError


class AffinityHead(nn.Module):
    """Joint binding-affinity prediction head.

    Parameters
    ----------
    d_inv_lig : int
        Decoder hidden dimension.
    d_inv_pocket : int
        Pocket encoder hidden dimension.
    d_int : int
        Dimensionality of the interaction edge features.
    detach_coords : bool
        If True, applies StopGrad on predicted coordinates before
        passing to the affinity head (FlowDock-style).
    """

    def __init__(
        self,
        d_inv_lig: int = 384,
        d_inv_pocket: int = 256,
        d_int: int = 128,
        detach_coords: bool = False,
    ) -> None:
        super().__init__()
        raise NotImplementedError

    def forward(
        self,
        h_lig: Tensor,       # (B, N_l, d_inv_lig)
        x_lig: Tensor,       # (B, N_l, 3)
        lig_mask: Tensor,    # (B, N_l)
        h_pocket: Tensor,    # (B, N_p, d_inv_pocket)
        x_pocket: Tensor,    # (B, N_p, 3)
        pocket_mask: Tensor, # (B, N_p)
        cross_attn_weights: Tensor | None = None,  # (B, N_l, N_p) optional
    ) -> Tensor:
        """Return predicted affinities of shape (B, 4) [pIC50, pKi, pKd, pEC50].

        Missing endpoints should be masked with NaN during loss computation.
        """
        raise NotImplementedError

    def to_delta_g(self, pK: Tensor, T: float = 298.0) -> Tensor:
        """Convert predicted pK tensor (B, 4) to ΔG in kcal/mol (B, 4)."""
        R = 1.987e-3  # kcal/(mol·K)
        return -R * T * 2.302585 * pK
