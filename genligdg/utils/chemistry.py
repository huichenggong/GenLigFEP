"""
genligdg.utils.chemistry
=========================
RDKit / OpenBabel helpers for post-processing generated molecules.
"""

from __future__ import annotations

from pathlib import Path


def sanitise_mol(mol, remove_hs: bool = True):
    """Sanitise an RDKit Mol object (kekulise, assign stereo, etc.).

    Returns None if sanitisation fails.
    """
    raise NotImplementedError


def tanimoto_dedup(mols: list, threshold: float = 0.4) -> list:
    """Remove near-duplicate molecules by Morgan fingerprint Tanimoto similarity.

    Parameters
    ----------
    mols : list of RDKit Mol
    threshold : float
        Molecules with Tanimoto ≥ threshold to any already-kept molecule
        are discarded.

    Returns
    -------
    Deduplicated list.
    """
    raise NotImplementedError


def infer_bonds_from_coords(
    atom_symbols: list[str],
    coords,  # (N, 3) numpy array
    method: str = "openbabel",
):
    """Infer bonds from 3D atom coordinates.

    Parameters
    ----------
    atom_symbols : list of element strings
    coords       : (N, 3) array of Cartesian coordinates
    method       : 'openbabel' | 'rdkit_dative'

    Returns
    -------
    RDKit Mol with inferred bonds.
    """
    raise NotImplementedError


def mol_to_sdf(mol, path: str | Path) -> None:
    """Write an RDKit Mol to an SDF file."""
    raise NotImplementedError


def sdf_to_mol(path: str | Path, sanitise: bool = True):
    """Read the first molecule from an SDF file into an RDKit Mol."""
    raise NotImplementedError
