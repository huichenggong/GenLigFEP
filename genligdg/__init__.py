"""
genligdg
========
SE(3)-equivariant flow matching model for joint 3D ligand generation
and binding free-energy (ΔG) prediction inside a protein pocket.

Architecture overview (inspired by FLOWR.ROOT, FlowDock, TargetDiff):

    Protein pocket
        │
        ▼
    PocketEncoder          (4-layer SE(3)-equivariant self-attention)
        │  {h_inv, h_equi} per pocket atom
        ▼
    LigandDecoder          (12-layer SE(3)-equivariant self-attention
        │                   + cross-attention to pocket features)
        ▼
    ┌───┴──────────┬───────────────┐
    ▼              ▼               ▼
StructureHead  AffinityHead  ConfidenceHead
(coords +      (pIC50/pKi/   (per-atom pLDDT)
 bond orders)   pKd/pEC50)

Flow matching:
  - Continuous  : atom coordinates  (MSE loss)
  - Discrete    : atom types, charges, hybridisation, bond orders  (CE loss)
  - Affinity    : Huber loss on log-potency endpoints
  - Confidence  : CE on 50-bin pLDDT classification
"""

from genligdg.model.genligdg_model import GenLigDG

__all__ = ["GenLigDG"]
__version__ = "0.1.0"
