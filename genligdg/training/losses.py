"""
genligdg.training.losses
=========================
All loss functions and the unified `compute_loss` entry point.

Loss terms and weights (FLOWR.ROOT defaults)
--------------------------------------------
  L_coords  = MSE(x̂₀, x₁)                            weight λ_x   = 1.0
  L_type    = CE(type_logits, type_true)               weight λ_T   = 1.0
  L_charge  = CE(charge_logits, charge_true)           weight λ_Q   = 1.0
  L_hybrid  = CE(hybrid_logits, hybrid_true)           weight λ_H   = 1.0
  L_bond    = CE(bond_logits, bond_true)               weight λ_B   = 1.0
  L_affinity= Huber(y_pred, y_true) over non-NaN      weight λ_aff = 0.1
  L_plddt   = CE(plddt_logits, plddt_bin_true)        weight λ_pld = 0.1

  L_total = λ_x·L_coords + λ_T·L_type + λ_Q·L_charge
          + λ_H·L_hybrid + λ_B·L_bond
          + λ_aff·L_affinity + λ_pld·L_plddt
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor


@dataclass
class LossWeights:
    coords: float = 1.0
    atom_type: float = 1.0
    charge: float = 1.0
    hybridisation: float = 1.0
    bond: float = 1.0
    affinity: float = 0.1
    plddt: float = 0.1


def coords_loss(x_pred: Tensor, x_true: Tensor, mask: Tensor) -> Tensor:
    """MSE loss on predicted vs. true atom coordinates, masked."""
    raise NotImplementedError


def discrete_ce_loss(logits: Tensor, targets: Tensor, mask: Tensor) -> Tensor:
    """Cross-entropy loss for a discrete flow feature, masked."""
    raise NotImplementedError


def affinity_loss(y_pred: Tensor, y_true: Tensor) -> Tensor:
    """Huber loss on binding affinity, ignoring NaN entries.

    Parameters
    ----------
    y_pred : (B, 4)   predicted [pIC50, pKi, pKd, pEC50]
    y_true : (B, 4)   ground-truth; NaN where unknown
    """
    raise NotImplementedError


def plddt_loss(logits: Tensor, lddt_targets: Tensor, mask: Tensor) -> Tensor:
    """Cross-entropy loss on 50-bin pLDDT classification.

    Parameters
    ----------
    logits      : (B, N_l, 50)
    lddt_targets: (B, N_l)  float in [0, 1]  → binned internally
    mask        : (B, N_l) bool
    """
    raise NotImplementedError


def compute_loss(
    predictions: dict[str, Tensor],
    batch: dict[str, Tensor],
    weights: LossWeights | None = None,
) -> dict[str, Tensor]:
    """Compute all losses and return a dict.

    Parameters
    ----------
    predictions : output of GenLigDG.forward(...)
    batch       : collated batch dict from data.datasets.collate_fn
    weights     : optional per-term loss weights

    Returns
    -------
    dict with keys:
      'loss'         : (,)  total scalar loss
      'loss_coords'  : (,)
      'loss_type'    : (,)
      'loss_charge'  : (,)
      'loss_hybrid'  : (,)
      'loss_bond'    : (,)
      'loss_affinity': (,)
      'loss_plddt'   : (,)  (0 if confidence head not run)
    """
    raise NotImplementedError
