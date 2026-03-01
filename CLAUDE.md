# genligdg — Claude Code Instructions

## Project
flow matching model for joint 3D ligand generation
and binding ΔG prediction. Python package rooted at `genligdg/`.

## Package layout
- `genligdg/data/`      — data loading, featurisation, dataset classes
- `genligdg/model/`     — PocketEncoder, LigandDecoder, output heads
- `genligdg/nn/`        — reusable equivariant primitives (RBF, attention, MLP)
- `genligdg/flow/`      — continuous + discrete flow matching, ODE samplers
- `genligdg/training/`  — losses, Trainer (3-stage pipeline)
- `genligdg/inference/` — generate() and score_pose() pipelines
- `genligdg/utils/`     — geometry, chemistry (RDKit), PDB/SDF I/O

## Key design decisions
- All stubs use `raise NotImplementedError` — implement in place, do not rename.
- Atom representation: (X, T, Q, H, B) — coords, type, charge, hybridisation, bond order.
- Pocket cutoff: 7 Å, min 10 / max 800 heavy atoms.
- Affinity head outputs 4 endpoints: pIC50, pKi, pKd, pEC50 (NaN where unknown).
- ΔG conversion: ΔG [kcal/mol] = −RT ln(10) · pX  at T = 298 K.
- Flow time t ∈ [0, 1]; t_min = 1e-4 to avoid t = 0 singularity.

## Environment & dependencies
- Python ≥ 3.10, PyTorch ≥ 2.2, torch-geometric, e3nn, RDKit.
- Install: `pip install -e ".[dev]"` from the `147-GenLigFEP/` directory.

## Code style
- Type-annotate all function signatures.
- No docstrings needed unless the logic is non-obvious.
- Prefer dataclasses for configuration objects.
- Do not add logging, argparse, or CLI entry points unless asked.

## Reference papers (in GenLigFEP/paper_pdf/)
- FLOWR.ROOT — primary architecture reference (pocket encoder + ligand decoder,
  3-stage training, SMC inference scaling, pLDDT confidence head).
- FlowDock — harmonic prior, VD-ODE solver, ESMFold protein prior.
- TargetDiff — CoM-shifting for SE(3) invariance, atom-number prior.
