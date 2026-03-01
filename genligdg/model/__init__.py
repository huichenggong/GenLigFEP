"""
genligdg.model
==============
Core model components.

  PocketEncoder   : SE(3)-equivariant self-attention over pocket atoms.
  LigandDecoder   : SE(3)-equivariant self-attention + cross-attention to pocket.
  heads/          : StructureHead, AffinityHead, ConfidenceHead.
  GenLigDG        : Top-level model combining all components.
"""

from genligdg.model.pocket_encoder import PocketEncoder
from genligdg.model.ligand_decoder import LigandDecoder
from genligdg.model.genligdg_model import GenLigDG

__all__ = ["PocketEncoder", "LigandDecoder", "GenLigDG"]
