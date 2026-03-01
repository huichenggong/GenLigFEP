"""
genligdg.data.datasets
======================
PyTorch Dataset and DataLoader wrappers.

Supported datasets
------------------
PDBBindDataset       : PDBBind v2020  (~19k complexes, experimental ΔG).
CrossDockedDataset   : CrossDocked2020  (~22M docked poses, no affinity).
BindingMOADDataset   : Binding MOAD  (~41k complexes, mixed affinity types).
SPINDRDataset        : SPINDR  (~35k high-quality co-crystal + pIC50).
HiQBindDataset       : HiQBind  (~31k curated complexes).

Each dataset returns a ProteinLigandComplex collatable by `collate_fn`.

Collation strategy
------------------
Variable-size graphs are zero-padded to the largest pocket/ligand in the
batch, with boolean `atom_mask` tensors indicating valid atoms.  This avoids
the overhead of PyG heterogeneous batching when all graphs in a batch are
similarly sized (protein pockets are typically 100–800 atoms; ligands 10–60).

Usage
-----
    from genligdg.data.datasets import PDBBindDataset, collate_fn
    from torch.utils.data import DataLoader

    ds = PDBBindDataset(root="/data/PDBBind2020", split="train")
    dl = DataLoader(ds, batch_size=16, collate_fn=collate_fn, num_workers=4)
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import torch
from torch import Tensor
from torch.utils.data import Dataset

from genligdg.data.complex import ProteinLigandComplex


class PDBBindDataset(Dataset):
    """PDBBind v2020 refined set with experimental binding affinities.

    Parameters
    ----------
    root : Path
        Root directory containing the PDBBind folder structure.
    split : {'train', 'val', 'test'}
        Data split.  Uses the standard time-split (test = 2019 entries).
    pocket_cutoff : float
        Ångström radius used to define the binding pocket.
    transform : callable, optional
        Applied to each ProteinLigandComplex after loading.
    """

    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        pocket_cutoff: float = 7.0,
        transform: Callable | None = None,
    ) -> None:
        raise NotImplementedError

    def __len__(self) -> int:
        raise NotImplementedError

    def __getitem__(self, idx: int) -> ProteinLigandComplex:
        raise NotImplementedError


class CrossDockedDataset(Dataset):
    """CrossDocked2020 docked poses (no experimental affinity labels).

    Used for pre-training the generative model on structure alone.
    Affinity labels are left as NaN / None.

    Parameters
    ----------
    root : Path
        Root directory of the pre-processed CrossDocked2020 dataset.
    split : {'train', 'val'}
    pocket_cutoff : float
    transform : callable, optional
    """

    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        pocket_cutoff: float = 7.0,
        transform: Callable | None = None,
    ) -> None:
        raise NotImplementedError

    def __len__(self) -> int:
        raise NotImplementedError

    def __getitem__(self, idx: int) -> ProteinLigandComplex:
        raise NotImplementedError


class BindingMOADDataset(Dataset):
    """Binding MOAD dataset with mixed affinity annotations."""

    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        pocket_cutoff: float = 7.0,
        transform: Callable | None = None,
    ) -> None:
        raise NotImplementedError

    def __len__(self) -> int:
        raise NotImplementedError

    def __getitem__(self, idx: int) -> ProteinLigandComplex:
        raise NotImplementedError


def collate_fn(batch: list[ProteinLigandComplex]) -> dict[str, Tensor]:
    """Collate a list of ProteinLigandComplex objects into padded batch tensors.

    Returns a dict with keys:
      pocket_coords  : (B, N_p_max, 3)
      pocket_feat    : (B, N_p_max, F_p)
      pocket_mask    : (B, N_p_max)         bool, True = valid atom
      ligand_coords  : (B, N_l_max, 3)
      ligand_type    : (B, N_l_max)         int64
      ligand_charge  : (B, N_l_max)         int64
      ligand_hybrid  : (B, N_l_max)         int64
      ligand_mask    : (B, N_l_max)         bool
      bond_index     : list[Tensor]         ragged; one (2, E) per sample
      bond_type      : list[Tensor]         ragged; one (E,) per sample
      affinity       : (B, 4)              float, NaN where unknown
    """
    raise NotImplementedError
