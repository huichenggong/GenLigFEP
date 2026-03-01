"""
genligdg.data.complex
=====================
Paired protein-ligand complex with optional affinity annotations.

Affinity endpoints supported (following FLOWR.ROOT multi-task head):
  - pIC50  (functional potency, most common)
  - pKi    (thermodynamic inhibition constant)
  - pKd    (dissociation constant)
  - pEC50  (agonist potency)

All values stored in log10 units (pX = -log10[X/M]).
Conversion to ΔG:
  ΔG [kcal/mol] = -RT ln(10) · pX ≈ -1.364 · pX  at 298 K
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import Tensor

from genligdg.data.protein import PocketData
from genligdg.data.ligand import LigandGraph


@dataclass
class AffinityLabel:
    """Optional experimental affinity measurements for a complex."""

    pIC50: float | None = None
    pKi: float | None = None
    pKd: float | None = None
    pEC50: float | None = None

    def to_tensor(self) -> Tensor:
        """Return a (4,) float tensor with NaN for missing endpoints."""
        return torch.tensor(
            [
                self.pIC50 if self.pIC50 is not None else float("nan"),
                self.pKi   if self.pKi   is not None else float("nan"),
                self.pKd   if self.pKd   is not None else float("nan"),
                self.pEC50 if self.pEC50 is not None else float("nan"),
            ]
        )

    def delta_g(self, T: float = 298.0) -> Tensor:
        """Convert pX values to ΔG [kcal/mol]:  ΔG = -RT ln(10) · pX."""
        R = 1.987e-3  # kcal/(mol·K)
        return -R * T * 2.302585 * self.to_tensor()


@dataclass
class ProteinLigandComplex:
    """A featurised protein-ligand complex ready for model input.

    Attributes
    ----------
    pocket : PocketData
        Featurised binding-pocket heavy atoms (coordinates + features).
    ligand : LigandGraph
        Featurised ligand heavy-atom graph (coordinates + discrete features).
    affinity : AffinityLabel
        Experimental affinity annotations (all fields may be None).
    pdb_id : str
        Source PDB identifier (for provenance).
    """

    pocket: PocketData
    ligand: LigandGraph
    affinity: AffinityLabel = field(default_factory=AffinityLabel)
    pdb_id: str = ""

    @classmethod
    def from_files(
        cls,
        protein_pdb: str | Path,
        ligand_sdf: str | Path,
        affinity: AffinityLabel | None = None,
        pocket_cutoff: float = 7.0,
    ) -> "ProteinLigandComplex":
        """Construct a complex from a PDB protein file and SDF ligand file.

        Steps:
          1. Parse ligand coordinates from SDF.
          2. Extract and featurise pocket atoms within `pocket_cutoff` Å.
          3. Featurise ligand graph from SDF 3D coordinates.
          4. Pack into ProteinLigandComplex.
        """
        raise NotImplementedError

    def centre_of_mass_shift(self) -> None:
        """Shift pocket CoM to the origin (SE(3)-invariance, TargetDiff).

        Modifies pocket.coords and ligand.coords in place.
        """
        raise NotImplementedError
