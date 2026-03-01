"""
genligdg.data.protein
=====================
Protein pocket extraction and heavy-atom featurisation.

Pocket definition (following FLOWR.ROOT):
  - All heavy atoms of residues whose Cα lies within `cutoff` Å of any
    reference ligand heavy atom.
  - Minimum 10, maximum 800 pocket atoms.

Node features per pocket atom
------------------------------
  - One-hot element type  (C, N, O, S, P, F, Cl, Br, I, other)
  - One-hot amino-acid type  (20 standard + UNK)
  - Is backbone atom  (bool)
  - Partial charge  (Gasteiger, normalised)
  - B-factor (crystallographic temperature factor, normalised)

Edge features (built on-the-fly in the pocket encoder)
--------------------------------------------------------
  - Pairwise Euclidean distance  → 20-centre Gaussian RBF (0–12 Å)
  - Sequential residue separation  (clamped to ±32)
  - Bond-type one-hot: covalent | hydrogen-bond-donor/acceptor | vdW
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import Tensor


POCKET_CUTOFF_ANGSTROM: float = 7.0
MIN_POCKET_ATOMS: int = 10
MAX_POCKET_ATOMS: int = 800

ELEMENT_LIST = ["C", "N", "O", "S", "P", "F", "Cl", "Br", "I", "other"]
NUM_ELEMENTS = len(ELEMENT_LIST)
NUM_AA_TYPES = 21  # 20 standard + UNK


@dataclass
class PocketData:
    """Featurised protein pocket ready for the PocketEncoder."""

    coords: Tensor          # (N_p, 3)  heavy-atom Cartesian coordinates
    node_feat: Tensor       # (N_p, F_p) concatenated node features
    edge_index: Tensor      # (2, E_p)  kNN graph indices (built dynamically)
    edge_feat: Tensor       # (E_p, F_e) edge features
    residue_idx: Tensor     # (N_p,)    residue index for each atom
    atom_mask: Tensor       # (N_p,)    bool mask (False = padding)


def extract_pocket(
    pdb_path: str | Path,
    ligand_coords: np.ndarray,
    cutoff: float = POCKET_CUTOFF_ANGSTROM,
) -> PocketData:
    """Parse a PDB file and return featurised pocket atoms near the ligand.

    Parameters
    ----------
    pdb_path:
        Path to the protein PDB / mmCIF file.
    ligand_coords:
        (N_l, 3) array of reference ligand heavy-atom coordinates used to
        define the pocket sphere.
    cutoff:
        Distance threshold in Ångströms.

    Returns
    -------
    PocketData
        Featurised pocket ready for model input.
    """
    raise NotImplementedError


def featurise_pocket_atom(
    element: str,
    aa_type: str,
    is_backbone: bool,
    partial_charge: float,
    b_factor: float,
) -> np.ndarray:
    """Return a fixed-length feature vector for a single pocket atom.

    Feature layout (length = NUM_ELEMENTS + NUM_AA_TYPES + 3):
      [element_onehot | aa_onehot | is_backbone | partial_charge | b_factor]
    """
    raise NotImplementedError


def build_pocket_knn_graph(
    coords: Tensor,
    k: int = 32,
    max_dist: float = 12.0,
) -> tuple[Tensor, Tensor]:
    """Build a k-nearest-neighbour graph over pocket atoms.

    Returns
    -------
    edge_index : (2, E)
    edge_feat  : (E, F_e)  RBF distance + sequential separation
    """
    raise NotImplementedError
