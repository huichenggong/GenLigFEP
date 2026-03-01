"""
genligdg.flow
=============
Flow matching framework for continuous coordinates and discrete features.

  continuous  : Linear interpolant / OT flow matching for atom coordinates.
  discrete    : Discrete flow matching (Campbell et al., 2024) for categorical
                features (atom types, charges, hybridisation, bond orders).
  sampling    : ODE solvers and SMC inference-time scaling.
"""

from genligdg.flow.continuous import ContinuousFlow
from genligdg.flow.discrete import DiscreteFlow
from genligdg.flow.sampling import euler_solve, smc_sample

__all__ = ["ContinuousFlow", "DiscreteFlow", "euler_solve", "smc_sample"]
