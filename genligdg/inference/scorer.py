"""
genligdg.inference.scorer
==========================
Standalone scoring of existing protein-ligand poses.

score_pose()
------------
  Given a protein PDB and a ligand SDF (with 3D coordinates), runs the
  AffinityHead and ConfidenceHead on the provided pose at t=1
  (i.e. without any generation / ODE integration).

  Useful for:
    - Re-scoring docked poses from third-party docking programs.
    - Ranking a library of congeneric compounds.
    - Estimating ΔG for FEP end-state validation.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor

from genligdg.model.genligdg_model import GenLigDG


def score_pose(
    model: GenLigDG,
    protein_pdb: str | Path,
    ligand_sdf: str | Path,
    pocket_cutoff: float = 7.0,
    device: str = "cuda",
) -> dict[str, float]:
    """Score a single protein-ligand pose.

    Parameters
    ----------
    model : GenLigDG
        Trained model (with AffinityHead and ConfidenceHead).
    protein_pdb : path
        Protein structure.
    ligand_sdf : path
        Ligand pose in SDF format (must contain 3D coordinates).
    pocket_cutoff : float
        Pocket extraction radius in Å.
    device : str

    Returns
    -------
    dict with keys:
      'pIC50', 'pKi', 'pKd', 'pEC50'  : float (NaN if not predicted)
      'dG_kcal_mol'                    : float (mean ΔG over available endpoints)
      'mean_pLDDT'                     : float ∈ [0, 1]
      'per_atom_pLDDT'                 : list[float]
    """
    raise NotImplementedError


def score_batch(
    model: GenLigDG,
    protein_pdb: str | Path,
    ligand_sdfs: list[str | Path],
    pocket_cutoff: float = 7.0,
    batch_size: int = 32,
    device: str = "cuda",
) -> list[dict[str, float]]:
    """Score a list of ligand poses against the same protein pocket.

    Returns a list of score dicts (same schema as score_pose), one per ligand.
    Processes in batches for GPU efficiency.
    """
    raise NotImplementedError
