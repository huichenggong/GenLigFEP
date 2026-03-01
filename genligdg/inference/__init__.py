"""
genligdg.inference
==================
High-level generation and scoring pipelines.

  generator  : Ligand generation given a protein pocket.
  scorer     : Standalone affinity / confidence scoring of existing poses.
"""

from genligdg.inference.generator import generate
from genligdg.inference.scorer import score_pose

__all__ = ["generate", "score_pose"]
