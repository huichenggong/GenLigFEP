"""
genligdg.model.genligdg_model
==============================
Top-level GenLigDG model: assembles PocketEncoder, LigandDecoder,
and the three output heads into a single nn.Module.

Forward pass (training)
-----------------------
  Given a batch of protein-ligand complexes and flow time t ∈ [0,1]:

  1. Encode pocket:
       h_pocket, h_equi_pocket = PocketEncoder(pocket_coords, pocket_feat)

  2. Perturb ligand to time t (via continuous + discrete flow schedules):
       x_t   = (1-t)·x₀_prior + t·x₁_true   [coordinates]
       T_t, Q_t, H_t, B_t  ← discrete flow corruption               [categorical]

  3. Decode:
       h_lig, x_lig = LigandDecoder(x_t, T_t, Q_t, H_t, B_t,
                                    h_pocket, h_equi_pocket, t)

  4. Head predictions:
       structure  = StructureHead(h_lig, x_lig, ...)
       affinity   = AffinityHead(h_lig, x_lig, h_pocket, ...)
       confidence = ConfidenceHead(h_lig, ...)  [only at t=1 / eval]

  5. Losses computed in training.losses.compute_loss(...)

Forward pass (inference / generation)
--------------------------------------
  Integrate ODE from t=0 to t=1 using `flow.sampling.euler_solve` or
  `flow.sampling.smc_sample` (importance-sampling guided by affinity).

  See inference.generator.generate() for the full generation pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
from torch import Tensor

from genligdg.model.pocket_encoder import PocketEncoder
from genligdg.model.ligand_decoder import LigandDecoder
from genligdg.model.heads import StructureHead, AffinityHead, ConfidenceHead


@dataclass
class GenLigDGConfig:
    """Hyper-parameters for GenLigDG (matches FLOWR.ROOT defaults)."""

    # Pocket encoder
    pocket_in_feat: int = 44        # NUM_ELEMENTS + NUM_AA_TYPES + 3
    d_enc_inv: int = 256
    n_enc_layers: int = 4
    enc_heads: int = 32

    # Ligand decoder
    lig_in_feat: int = 64           # embedding dim for type+charge+hybrid tokens
    d_dec_inv: int = 384
    n_dec_layers: int = 12
    dec_heads: int = 32

    # Affinity head
    detach_coords_affinity: bool = False  # StopGrad on coords before affinity head

    # Training
    t_min: float = 1e-4            # minimum flow time (avoids t=0 singularity)


class GenLigDG(nn.Module):
    """Joint ligand generator and binding-ΔG predictor.

    Parameters
    ----------
    config : GenLigDGConfig
        Model hyper-parameters.
    """

    def __init__(self, config: GenLigDGConfig | None = None) -> None:
        super().__init__()
        cfg = config or GenLigDGConfig()
        self.cfg = cfg

        self.pocket_encoder = PocketEncoder(
            in_feat=cfg.pocket_in_feat,
            d_inv=cfg.d_enc_inv,
            n_layers=cfg.n_enc_layers,
            n_heads=cfg.enc_heads,
        )
        self.ligand_decoder = LigandDecoder(
            in_feat=cfg.lig_in_feat,
            d_inv=cfg.d_dec_inv,
            d_inv_pocket=cfg.d_enc_inv,
            n_layers=cfg.n_dec_layers,
            n_heads=cfg.dec_heads,
        )
        self.structure_head = StructureHead(d_inv=cfg.d_dec_inv)
        self.affinity_head = AffinityHead(
            d_inv_lig=cfg.d_dec_inv,
            d_inv_pocket=cfg.d_enc_inv,
            detach_coords=cfg.detach_coords_affinity,
        )
        self.confidence_head = ConfidenceHead(d_inv=cfg.d_dec_inv)

    def encode_pocket(
        self,
        pocket_feat: Tensor,   # (B, N_p, F_p)
        pocket_coords: Tensor, # (B, N_p, 3)
        pocket_mask: Tensor,   # (B, N_p) bool
    ) -> tuple[Tensor, Tensor]:
        """Encode the protein pocket.  Useful for caching during generation."""
        return self.pocket_encoder(pocket_feat, pocket_coords, pocket_mask)

    def forward(
        self,
        # --- pocket (fixed during generation) ---
        pocket_feat: Tensor,
        pocket_coords: Tensor,
        pocket_mask: Tensor,
        # --- noisy ligand at time t ---
        lig_coords_t: Tensor,
        lig_type_t: Tensor,
        lig_charge_t: Tensor,
        lig_hybrid_t: Tensor,
        lig_bond_index: Tensor,
        lig_mask: Tensor,
        # --- flow time ---
        t: Tensor,
        # --- whether to run affinity / confidence heads ---
        predict_affinity: bool = True,
        predict_confidence: bool = False,
    ) -> dict[str, Tensor]:
        """Full forward pass.

        Returns a dict containing:
          'x_pred'          : (B, N_l, 3)   predicted clean coords
          'type_logits'     : (B, N_l, V_T)
          'charge_logits'   : (B, N_l, V_Q)
          'hybrid_logits'   : (B, N_l, V_H)
          'bond_logits'     : (E_l, V_B)
          'affinity'        : (B, 4)        [if predict_affinity]
          'plddt_logits'    : (B, N_l, 50)  [if predict_confidence]
        """
        # 1. Encode pocket
        h_pocket, h_equi_pocket = self.pocket_encoder(
            pocket_feat, pocket_coords, pocket_mask
        )

        # 2. Decode noisy ligand
        h_lig, x_lig = self.ligand_decoder(
            lig_coords_t, lig_type_t, lig_charge_t, lig_hybrid_t,
            lig_bond_index, lig_mask,
            h_pocket, pocket_coords, h_equi_pocket, pocket_mask,
            t,
        )

        # 3. Structure head
        out = self.structure_head(h_lig, x_lig, lig_bond_index, lig_mask)

        # 4. Optional heads
        if predict_affinity:
            out["affinity"] = self.affinity_head(
                h_lig, x_lig, lig_mask,
                h_pocket, pocket_coords, pocket_mask,
            )
        if predict_confidence:
            out["plddt_logits"] = self.confidence_head(h_lig, lig_mask)

        return out
