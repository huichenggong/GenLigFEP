"""
genligdg.data.ligand
====================
Ligand graph construction and featurisation from SMILES or SDF.

Ligand representation (following FLOWR.ROOT):
  l = (X, T, Q, H, B)
    X : (N_l, 3)  heavy-atom coordinates  [continuous, flow-matched]
    T : (N_l,)    atom type index          [discrete, flow-matched]
    Q : (N_l,)    partial charge bin       [discrete, flow-matched]
    H : (N_l,)    hybridisation state      [discrete, flow-matched]
    B : (E_l,)    bond order index         [discrete, flow-matched]

Atom-type vocabulary
---------------------
  C, N, O, S, P, F, Cl, Br, I, other  (10 types, same as pocket)

Partial-charge bins (Gasteiger, 10 bins covering [-1, +1])

Hybridisation states: SP, SP2, SP3, SP3D, SP3D2, other  (6 states)

Bond-order vocabulary: single, double, triple, aromatic, other  (5 types)

Harmonic prior (FlowDock)
--------------------------
Initial conformations are sampled from:
  ρ₀(x₀) ∝ exp(-½ x₀ᵀ L x₀)
where L = D - A is the bond-graph Laplacian.  This keeps bonded atoms
physically close before the flow transports them to the bound pose.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor


ATOM_TYPES = ["C", "N", "O", "S", "P", "F", "Cl", "Br", "I", "other"]
NUM_ATOM_TYPES = len(ATOM_TYPES)

HYBRIDISATION_STATES = ["SP", "SP2", "SP3", "SP3D", "SP3D2", "other"]
NUM_HYBRIDISATION = len(HYBRIDISATION_STATES)

BOND_TYPES = ["single", "double", "triple", "aromatic", "other"]
NUM_BOND_TYPES = len(BOND_TYPES)

NUM_CHARGE_BINS = 10  # covers Gasteiger partial charges in [-1, +1]


@dataclass
class LigandGraph:
    """Featurised ligand graph ready for the LigandDecoder."""

    coords: Tensor       # (N_l, 3)   heavy-atom coordinates
    atom_type: Tensor    # (N_l,)     int64 atom-type index
    charge: Tensor       # (N_l,)     int64 partial-charge bin index
    hybridisation: Tensor  # (N_l,)  int64 hybridisation-state index
    edge_index: Tensor   # (2, E_l)   bond graph (both directions)
    bond_type: Tensor    # (E_l,)     int64 bond-order index
    smiles: str          # canonical SMILES (for reference)


def ligand_from_smiles(smiles: str, add_hs: bool = False) -> LigandGraph:
    """Build a LigandGraph from a SMILES string using RDKit.

    Coordinates are generated with ETKDG + MMFF94 minimisation.

    Parameters
    ----------
    smiles:
        Canonical or kekulised SMILES string.
    add_hs:
        If True, explicit hydrogens are retained.  The model uses
        heavy atoms only by default.

    Returns
    -------
    LigandGraph
    """
    raise NotImplementedError


def ligand_from_sdf(sdf_path: str | Path) -> LigandGraph:
    """Build a LigandGraph from a single-molecule SDF file.

    Uses the 3D coordinates already present in the file (e.g. crystal pose).
    """
    raise NotImplementedError


def sample_harmonic_prior(bond_adj: Tensor, n_samples: int = 1) -> Tensor:
    """Sample initial ligand coordinates from the harmonic / Laplacian prior.

    p(x₀) ∝ exp(-½ x₀ᵀ L x₀),   L = degree_matrix - bond_adj

    Parameters
    ----------
    bond_adj : (N_l, N_l) float tensor
        Symmetric bond adjacency matrix (1 where bonded, 0 elsewhere).
    n_samples : int
        Number of independent coordinate samples.

    Returns
    -------
    coords : (n_samples, N_l, 3) float tensor
    """
    raise NotImplementedError


def featurise_atom(mol_atom) -> tuple[int, int, int]:
    """Return (atom_type_idx, charge_bin_idx, hybridisation_idx) for an RDKit atom."""
    raise NotImplementedError


def featurise_bond(mol_bond) -> int:
    """Return bond_type_idx for an RDKit bond."""
    raise NotImplementedError
