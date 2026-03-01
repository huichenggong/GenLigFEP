"""
genligdg.training
=================
Training loop, losses, and callbacks.
"""

from genligdg.training.losses import compute_loss
from genligdg.training.trainer import Trainer

__all__ = ["compute_loss", "Trainer"]
