"""
genligdg.nn
===========
Reusable SE(3)-equivariant neural network primitives.

  equivariant  : Equivariant message-passing, gated blocks, GBF embeddings.
  attention    : Equivariant self-attention and cross-attention modules.
  mlp          : MLP with LayerNorm, SiLU, and optional residual connections.
"""

from genligdg.nn.equivariant import GaussianRBF, GatedEquivBlock, EquivMPLayer
from genligdg.nn.attention import EquivSelfAttention, EquivCrossAttention
from genligdg.nn.mlp import MLP

__all__ = [
    "GaussianRBF", "GatedEquivBlock", "EquivMPLayer",
    "EquivSelfAttention", "EquivCrossAttention",
    "MLP",
]
