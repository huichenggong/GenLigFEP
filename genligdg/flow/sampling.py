"""
genligdg.flow.sampling
=======================
ODE integration and inference-time scaling for ligand generation.

euler_solve
-----------
  Standard Euler ODE solver integrating the learned vector field from t=0 to t=1.
  At each step: x_{t+Δt} = x_t + Δt · v_θ(x_t, t)
  Optionally applies the Variance-Diminishing (VD) clamping from FlowDock:
    x_{n+1} = clamp( (1-s)/(1-t)·η ) · x_n
             + clamp( (1-(1-s)/(1-t)·η) ) · v_θ(x_n, t)

smc_sample  (Sequential Monte Carlo with importance sampling)
----------
  Implements inference-time scaling following FLOWR.ROOT §3.5.
  B particles are maintained; at each step importance weights are:
    w_i = exp( λ·r(y_i; τ, P) ) / Σ exp( λ·r(y_j; τ, P) )
  where r is a reward function (e.g. predicted affinity from AffinityHead).
  Particles are resampled with these weights during the first 50% of the
  trajectory (steering duration), then evolved freely to t=1.
"""

from __future__ import annotations

from typing import Callable

import torch
from torch import Tensor


@torch.no_grad()
def euler_solve(
    model,                   # GenLigDG instance (or any callable with matching signature)
    pocket_feat: Tensor,     # (1, N_p, F_p)  — single complex
    pocket_coords: Tensor,   # (1, N_p, 3)
    pocket_mask: Tensor,     # (1, N_p)
    n_atoms: int,
    bond_adj: Tensor,        # (N_l, N_l)  bond adjacency for harmonic prior
    bond_index: Tensor,      # (2, E_l)
    n_steps: int = 40,
    variance_diminishing: bool = True,
    eta: float = 1.0,
    device: torch.device | None = None,
) -> dict[str, Tensor]:
    """Generate a single ligand pose via Euler integration.

    Returns
    -------
    dict with keys:
      'x_gen'    : (N_l, 3)   final atom coordinates
      'type_gen' : (N_l,)     int64 atom types
      'charge_gen':(N_l,)     int64 charge bins
      'hybrid_gen':(N_l,)     int64 hybridisation states
      'bond_gen' : (E_l,)     int64 bond orders
      'affinity' : (4,)       predicted [pIC50, pKi, pKd, pEC50]
      'plddt'    : (N_l,)     per-atom pLDDT confidence
    """
    raise NotImplementedError


@torch.no_grad()
def smc_sample(
    model,
    pocket_feat: Tensor,
    pocket_coords: Tensor,
    pocket_mask: Tensor,
    n_atoms: int,
    bond_adj: Tensor,
    bond_index: Tensor,
    n_particles: int = 16,
    n_steps: int = 40,
    reward_fn: Callable[[Tensor], Tensor] | None = None,
    reward_lambda: float = 1.0,
    steering_fraction: float = 0.5,
    device: torch.device | None = None,
) -> list[dict[str, Tensor]]:
    """Generate ligand poses using Sequential Monte Carlo importance sampling.

    Parameters
    ----------
    n_particles : int
        Number of parallel particles (ligand candidates).
    reward_fn : callable
        Maps predicted affinities (B, 4) → scalar reward (B,).
        Defaults to mean pIC50 if None.
    reward_lambda : float
        Temperature-like weight on the reward (higher → more exploitation).
    steering_fraction : float
        Fraction of the flow trajectory during which SMC resampling is active.
        After t = steering_fraction, particles evolve freely.

    Returns
    -------
    List of `n_particles` result dicts (same structure as euler_solve output),
    sorted by descending reward.
    """
    raise NotImplementedError
