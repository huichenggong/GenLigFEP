"""
genligdg.flow.continuous
=========================
Continuous flow matching for atom coordinates (Tong et al., 2024).

Linear interpolant (straight-line path):
  x_t = (1-t)·x₀ + t·x₁,   t ∈ [0, 1]

The conditional vector field is:
  u_t(x_t | x₀, x₁) = x₁ - x₀   (constant along the path)

Training loss:
  L_coords = MSE( v_θ(x_t, t) - (x₁ - x₀) )
           = MSE( x̂₀_pred, x₁ )   [when the network predicts x₁ directly]

Prior x₀ options:
  - Harmonic / Laplacian prior (FlowDock): preserves bond topology.
  - Isotropic Gaussian N(μ_pocket, σ²I): centred on pocket CoM.

CoM-shifting (TargetDiff):
  Pocket CoM is shifted to zero before training and inference to achieve
  translation invariance of the likelihood.
"""

from __future__ import annotations

import torch
from torch import Tensor


class ContinuousFlow:
    """Utility class for the continuous (coordinate) flow matching schedule.

    Parameters
    ----------
    sigma_min : float
        Minimum noise level added to true coordinates during training
        (prevents delta-function collapse, FlowDock uses 1e-4).
    prior : str
        'harmonic' (bond-graph Laplacian prior) | 'gaussian' (isotropic).
    """

    def __init__(self, sigma_min: float = 1e-4, prior: str = "harmonic") -> None:
        raise NotImplementedError

    def interpolate(
        self,
        x0: Tensor,   # (B, N_l, 3)  prior sample
        x1: Tensor,   # (B, N_l, 3)  true (holo) coordinates
        t: Tensor,    # (B,)          flow time ∈ [0, 1]
    ) -> Tensor:
        """Return x_t = (1-t)·x₀ + t·x₁."""
        raise NotImplementedError

    def vector_field_target(self, x0: Tensor, x1: Tensor) -> Tensor:
        """Return the conditional vector field u = x₁ - x₀  (B, N_l, 3)."""
        return x1 - x0

    def sample_prior(
        self,
        bond_adj: Tensor | None,  # (N_l, N_l) for harmonic prior
        n_atoms: int,
        pocket_com: Tensor,       # (3,) centre-of-mass to anchor prior
        device: torch.device,
    ) -> Tensor:
        """Sample initial ligand coordinates x₀ from the chosen prior."""
        raise NotImplementedError

    def loss(
        self,
        v_pred: Tensor,  # (B, N_l, 3)  predicted vector field or x̂₁
        x0: Tensor,
        x1: Tensor,
        mask: Tensor,    # (B, N_l) bool
    ) -> Tensor:
        """MSE loss averaged over valid (unmasked) atoms."""
        raise NotImplementedError
