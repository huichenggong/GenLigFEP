"""
genligdg.model.heads.structure_head
=====================================
Predicts the clean ligand structure from decoder hidden states.

Outputs
-------
  x_pred      : (B, N_l, 3)    predicted clean atom coordinates x̂₀
                                (continuous flow matching target)
  type_logits : (B, N_l, V_T)  atom-type logits       (discrete FM)
  charge_logits:(B, N_l, V_Q)  charge-bin logits       (discrete FM)
  hybrid_logits:(B, N_l, V_H)  hybridisation logits    (discrete FM)
  bond_logits : (E_l, V_B)     bond-order logits       (discrete FM)

Losses (computed in training.losses)
--------------------------------------
  L_coords = MSE(x_pred, x_true)           [continuous FM]
  L_type   = CE(type_logits, type_true)    [discrete FM]
  L_charge = CE(charge_logits, charge_true)
  L_hybrid = CE(hybrid_logits, hybrid_true)
  L_bond   = CE(bond_logits, bond_true)
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

from genligdg.data.ligand import NUM_ATOM_TYPES, NUM_CHARGE_BINS, NUM_HYBRIDISATION, NUM_BOND_TYPES


class StructureHead(nn.Module):
    """Linear / MLP projection from decoder hidden states to structure predictions.

    Parameters
    ----------
    d_inv : int
        Decoder hidden feature dimension.
    """

    def __init__(self, d_inv: int = 384) -> None:
        super().__init__()
        # Coordinate head: scalar → (3,) shift via equivariant gating
        # Atom-type, charge, hybridisation: independent linear projections
        # Bond-order: edge MLP operating on concatenated endpoint features
        raise NotImplementedError

    def forward(
        self,
        h: Tensor,           # (B, N_l, d_inv)   decoder hidden states
        x: Tensor,           # (B, N_l, 3)        decoder equivariant coords
        bond_index: Tensor,  # (2, E_l)           bond graph
        mask: Tensor,        # (B, N_l) bool
    ) -> dict[str, Tensor]:
        """Return a dict with keys:
          'x_pred', 'type_logits', 'charge_logits', 'hybrid_logits', 'bond_logits'
        """
        raise NotImplementedError
