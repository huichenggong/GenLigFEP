"""
genligdg.model.heads.confidence_head
=======================================
Per-atom structural confidence head, predicting pLDDT scores
(FLOWR.ROOT §3.4, inspired by AlphaFold).

pLDDT definition
----------------
For ligand atom i:
  LDDT_i = (1/|τ|) Σ_{c∈τ} [ fraction of pocket atoms j (within 12 Å)
                               for which |d_ij - d̂_ij| < c ]
  τ = {0.5, 1, 2, 4}  Å

Training
--------
  - pLDDT values are binned into k=50 equally-spaced bins over [0, 1].
  - The head outputs logits (B, N_l, 50) and is trained with cross-entropy.
  - At inference, the expected pLDDT is computed as the dot product of
    softmax probabilities with bin centres.

Usage during inference
----------------------
  - High per-atom pLDDT → the predicted pose is reliable for that atom.
  - Global pLDDT (mean over atoms) is used to rank-order generated poses
    for virtual screening (no ground-truth structure needed).
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

NUM_PLDDT_BINS = 50


class ConfidenceHead(nn.Module):
    """Per-atom pLDDT prediction head.

    Parameters
    ----------
    d_inv : int
        Decoder hidden feature dimension.
    n_bins : int
        Number of pLDDT classification bins (default 50).
    """

    def __init__(self, d_inv: int = 384, n_bins: int = NUM_PLDDT_BINS) -> None:
        super().__init__()
        raise NotImplementedError

    def forward(self, h: Tensor, mask: Tensor) -> Tensor:
        """Return pLDDT logits of shape (B, N_l, n_bins).

        Parameters
        ----------
        h : (B, N_l, d_inv)
        mask : (B, N_l) bool  True = valid atom
        """
        raise NotImplementedError

    def expected_plddt(self, logits: Tensor) -> Tensor:
        """Convert logits (B, N_l, n_bins) → expected pLDDT (B, N_l) ∈ [0, 1]."""
        raise NotImplementedError

    @staticmethod
    def compute_lddt_targets(
        x_pred: Tensor,    # (B, N_l, 3)  predicted ligand coords
        x_true: Tensor,    # (B, N_l, 3)  ground-truth ligand coords
        x_pocket: Tensor,  # (B, N_p, 3)  pocket coords
        pocket_mask: Tensor,  # (B, N_p) bool
        thresholds: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0),
        neighbourhood_radius: float = 12.0,
    ) -> Tensor:
        """Compute per-atom LDDT values for training target generation.

        Returns
        -------
        lddt : (B, N_l)  float in [0, 1]
        """
        raise NotImplementedError
