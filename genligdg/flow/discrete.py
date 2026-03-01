"""
genligdg.flow.discrete
=======================
Discrete flow matching for categorical ligand features
(Campbell et al., 2024 — "A Unified Framework for Discrete Diffusion").

Applies to:
  - Atom types        (V_T = 10 categories)
  - Partial charges   (V_Q = 10 bins)
  - Hybridisation     (V_H = 6 categories)
  - Bond orders       (V_B = 5 categories)

Corruption schedule (absorbing / masking variant)
-------------------------------------------------
  At time t, each categorical token c is independently replaced by a
  MASK token with probability t (linear schedule):
    q(c_t | c₀, t) = (1-t)·δ(c_t, c₀) + t·δ(c_t, MASK)

  The reverse process learns to predict c₀ from c_t via cross-entropy.

  Alternative: uniform corruption (TargetDiff style):
    q(c_t | c_{t-1}) = (1-β_t)·δ(c_t, c_{t-1}) + β_t/V

  Both variants are supported via the `corruption` parameter.

Training loss
--------------
  L_discrete = CE( logits_pred, c₀_true )   [only over non-MASK tokens
                                              or over all tokens, depending
                                              on the corruption variant]
"""

from __future__ import annotations

import torch
from torch import Tensor


MASK_TOKEN_ID = -1   # sentinel value for the MASK absorbing state


class DiscreteFlow:
    """Discrete flow matching for a single categorical feature.

    Parameters
    ----------
    vocab_size : int
        Number of real categories (excluding MASK).
    corruption : str
        'absorbing' (masking-based, default) | 'uniform'.
    """

    def __init__(self, vocab_size: int, corruption: str = "absorbing") -> None:
        raise NotImplementedError

    def corrupt(
        self,
        c0: Tensor,   # (B, N) int64, true token indices ∈ [0, V-1]
        t: Tensor,    # (B,)   flow time ∈ [0, 1]
    ) -> Tensor:
        """Return corrupted tokens c_t of shape (B, N)."""
        raise NotImplementedError

    def loss(
        self,
        logits: Tensor,   # (B, N, V)  predicted logits
        c0: Tensor,       # (B, N)     true token indices
        mask: Tensor,     # (B, N) bool, True = valid atom/bond
    ) -> Tensor:
        """Cross-entropy loss averaged over valid positions."""
        raise NotImplementedError

    def sample_prior(self, shape: tuple[int, ...], device: torch.device) -> Tensor:
        """Sample fully-masked (or uniform) tokens for initialising generation."""
        raise NotImplementedError
