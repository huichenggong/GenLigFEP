"""
genligdg.data
=============
Data loading, featurisation, and dataset classes.

Sub-modules
-----------
protein     : Pocket extraction and heavy-atom featurisation from PDB/mmCIF.
ligand      : Ligand graph construction from SMILES / SDF with RDKit.
complex     : Paired protein-ligand complex objects and affinity annotations.
datasets    : PyTorch Dataset / DataLoader wrappers for PDBBind, CrossDocked2020,
              Binding MOAD, SPINDR, HiQBind, and project-specific collections.
"""

from genligdg.data.complex import ProteinLigandComplex
from genligdg.data.datasets import PDBBindDataset, CrossDockedDataset

__all__ = [
    "ProteinLigandComplex",
    "PDBBindDataset",
    "CrossDockedDataset",
]
