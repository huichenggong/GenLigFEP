# GenLigFEP

**SE(3)-equivariant flow matching for joint 3D ligand generation and binding free-energy (ΔG) prediction**

GenLigFEP is a unified generative framework that simultaneously designs novel drug-like molecules for a target protein binding pocket and predicts their binding affinity. It combines continuous and discrete flow matching with SE(3)-equivariant graph neural networks, drawing on the methods of [FLOWR.ROOT](#references), [FlowDock](#references), and [TargetDiff](#references).

---

## Overview

Given a protein structure (PDB/mmCIF), GenLigFEP:

1. **Generates** 3D ligand coordinates, atom types, partial charges, hybridisation states, and bond orders via ODE-based flow matching
2. **Predicts** multi-endpoint binding affinity: pIC50, pKi, pKd, pEC50 → ΔG (kcal/mol)
3. **Scores** per-atom structural confidence (pLDDT-style) as a quality metric
4. Optionally applies **Sequential Monte Carlo (SMC)** at inference time to steer generation toward high-affinity molecules

```
Protein Pocket (PDB) + optional seed ligand (SMILES/SDF)
            │
   ┌────────▼────────┐
   │  PocketEncoder  │  4-layer SE(3) self-attention
   └────────┬────────┘
            │  h_inv (256-d), h_equi (3-d) per pocket atom
   ┌────────▼────────┐
   │  LigandDecoder  │  12-layer SE(3) self + cross-attention
   └──┬──────┬───────┘
      │      │
  ┌───▼──┐ ┌─▼──────────┐ ┌─────────────────┐
  │Struct│ │  Affinity  │ │   Confidence    │
  │ Head │ │    Head    │ │      Head       │
  │coords│ │pIC50/pKi/  │ │ per-atom pLDDT  │
  │ +atom│ │  pKd/pEC50 │ │                 │
  └──────┘ └────────────┘ └─────────────────┘
```

---

## Features

- **SE(3)-equivariant architecture** — rotation/translation invariant predictions via equivariant message passing and geometric attention
- **Joint generation + affinity** — single forward pass yields 3D structure and multi-endpoint binding affinity
- **Flow matching** — continuous linear interpolant for coordinates, absorbing-state discrete flow for categorical atom properties
- **Harmonic prior** — bond-graph Laplacian prior keeps generated atoms physically sensible from the start
- **SMC inference-time scaling** — importance-weighted particle resampling steered by predicted affinity rewards
- **Three generation modes** — de novo, fragment-growing, pharmacophore-constrained
- **Multi-dataset training** — PDBBind, CrossDocked2020, BindingMOAD, SPINDR, HiQBind
- **3-stage training pipeline** — large-scale pre-training → affinity fine-tuning → LoRA project adaptation

---

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/GenLigFEP.git
cd GenLigFEP

# 2. Create and activate a conda/mamba environment
mamba create -n genligfep python=3.13
mamba activate genligfep

# 3. Install PyTorch (adjust CUDA version as needed)
pip install torch=2.8 --index-url https://download.pytorch.org/whl/cu129

# 4. Install the package and all dependencies
pip install -e ".[dev]"
```

**Requirements**: Python ≥ 3.10, PyTorch ≥ 2.8, CUDA recommended.

| Package | Min version |
|---|---|
| torch | 2.8 |
| torch-geometric | 2.5 |
| e3nn | 0.6 |
| rdkit | 2025.9 |
| biopython | 1.83 |
| numpy | 1.26 |
| scipy | 1.12 |
| tqdm | 4.66 |
| pyyaml | 6.0 |

---

## References

1. **FLOWR.ROOT** — Primary architecture: pocket encoder, ligand decoder, SMC inference-time scaling, pLDDT confidence head, 3-stage training
2. **FlowDock** — Harmonic prior for ligand coordinates, variance-diminishing ODE solver
3. **TargetDiff** — CoM-shifting for SE(3) invariance, atom-number prior, discrete corruption schedule

---

