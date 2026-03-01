"""
genligdg.inference.generator
==============================
End-to-end ligand generation pipeline.

generate()
----------
  Given a protein PDB file (and optionally a reference pocket centre or
  fragment anchor), generates `n_samples` ligand molecules using either
  standard Euler integration or SMC importance sampling.

  Steps:
    1. Extract and featurise the binding pocket.
    2. Sample the number of ligand atoms from the empirical prior
       conditioned on pocket size (TargetDiff §3.3).
    3. Initialise ligand coordinates from the harmonic prior.
    4. Initialise discrete features from the absorbing-state prior.
    5. Integrate the ODE (Euler or SMC) to t=1.
    6. Post-process: convert atom indices back to element symbols,
       infer bonds from predicted bond_logits, sanitise with RDKit,
       remove duplicates (Tanimoto deduplication).
    7. Return a list of RDKit Mol objects with affinity annotations.

Supported generation modes
---------------------------
  'de_novo'       : Sample from noise; no structural constraints.
  'fragment'      : Fix fragment atom coordinates; grow remainder.
  'pharmacophore' : Enforce interaction constraints at t=0.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from torch import Tensor

from genligdg.model.genligdg_model import GenLigDG


GenerationMode = Literal["de_novo", "fragment", "pharmacophore"]


def generate(
    model: GenLigDG,
    protein_pdb: str | Path,
    n_samples: int = 100,
    mode: GenerationMode = "de_novo",
    n_steps: int = 40,
    use_smc: bool = False,
    n_particles: int = 16,
    reward_lambda: float = 1.0,
    pocket_cutoff: float = 7.0,
    # Fragment / pharmacophore mode
    fragment_sdf: str | Path | None = None,
    pharmacophore_constraints: list[dict] | None = None,
    device: str = "cuda",
    seed: int | None = None,
) -> list:
    """Generate ligands in the protein pocket.

    Parameters
    ----------
    model : GenLigDG
        Trained model.
    protein_pdb : path
        Input protein structure (PDB or mmCIF).
    n_samples : int
        Number of ligand molecules to generate.
    mode : GenerationMode
        Generation mode.
    n_steps : int
        ODE integration steps.
    use_smc : bool
        If True, use SMC importance sampling guided by predicted affinity.
    n_particles : int
        SMC particle count (only used when use_smc=True).
    reward_lambda : float
        SMC reward temperature.
    pocket_cutoff : float
        Å radius for pocket extraction.
    fragment_sdf : path, optional
        SDF file of the fragment anchor (fragment mode only).
    pharmacophore_constraints : list of dicts, optional
        Pharmacophore constraint specifications (pharmacophore mode).
    device : str
        Torch device string.
    seed : int, optional
        Random seed for reproducibility.

    Returns
    -------
    List of RDKit Mol objects, each annotated with:
      mol.GetProp('affinity_pIC50')
      mol.GetProp('affinity_pKi')
      mol.GetProp('affinity_pKd')
      mol.GetProp('affinity_pEC50')
      mol.GetProp('affinity_dG_kcal_mol')  (mean ΔG from non-NaN endpoints)
      mol.GetProp('mean_pLDDT')
    """
    raise NotImplementedError
