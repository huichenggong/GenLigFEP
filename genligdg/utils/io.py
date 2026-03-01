"""
genligdg.utils.io
==================
PDB / mmCIF parsing and SDF writing wrappers.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def read_pdb(path: str | Path) -> dict:
    """Parse a PDB or mmCIF file and return a dict of atom-level arrays.

    Returns
    -------
    dict with keys:
      'coords'      : (N, 3) float32  heavy-atom coordinates
      'elements'    : (N,)   str      element symbols
      'residue_name': (N,)   str      three-letter residue codes
      'chain_id'    : (N,)   str
      'residue_idx' : (N,)   int      residue sequence numbers
      'b_factor'    : (N,)   float32  crystallographic B-factors
      'is_backbone' : (N,)   bool     True for N, CA, C, O atoms
    """
    raise NotImplementedError


def write_sdf(mols: list, path: str | Path, properties: list[str] | None = None) -> None:
    """Write a list of RDKit Mol objects to a multi-molecule SDF file.

    Parameters
    ----------
    mols       : list of RDKit Mol
    path       : output .sdf path
    properties : if given, only these Mol properties are written to the SD tags
    """
    raise NotImplementedError
