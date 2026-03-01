"""
genligdg.model.heads
====================
Three output heads operating on LigandDecoder hidden states.

  StructureHead   : Predicts coordinates + discrete chemical features.
  AffinityHead    : Predicts multi-endpoint binding ΔG (pIC50/pKi/pKd/pEC50).
  ConfidenceHead  : Predicts per-atom pLDDT confidence (50-bin classification).
"""

from genligdg.model.heads.structure_head import StructureHead
from genligdg.model.heads.affinity_head import AffinityHead
from genligdg.model.heads.confidence_head import ConfidenceHead

__all__ = ["StructureHead", "AffinityHead", "ConfidenceHead"]
