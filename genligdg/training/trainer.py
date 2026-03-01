"""
genligdg.training.trainer
==========================
Training loop supporting multi-stage training (FLOWR.ROOT §3.5):

  Stage 1  — Large-scale pre-training on CrossDocked2020 / Binding MOAD
             (structure only; affinity head frozen).
  Stage 2  — High-fidelity fine-tuning on PDBBind / SPINDR / HiQBind
             (all heads active; full affinity supervision).
  Stage 3  — Project-specific LoRA fine-tuning on in-house data
             (~10 M trainable parameters; backbone frozen except LoRA).

Usage
-----
    from genligdg.model import GenLigDG
    from genligdg.training import Trainer
    from genligdg.data.datasets import PDBBindDataset, collate_fn
    from torch.utils.data import DataLoader

    model = GenLigDG()
    train_ds = PDBBindDataset(root="/data/PDBBind2020", split="train")
    val_ds   = PDBBindDataset(root="/data/PDBBind2020", split="val")
    train_dl = DataLoader(train_ds, batch_size=16, collate_fn=collate_fn)
    val_dl   = DataLoader(val_ds,   batch_size=16, collate_fn=collate_fn)

    trainer = Trainer(model, train_dl, val_dl, stage=2)
    trainer.fit(n_epochs=100)
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import torch
from torch import Tensor
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from genligdg.model.genligdg_model import GenLigDG
from genligdg.training.losses import LossWeights, compute_loss


TrainingStage = Literal[1, 2, 3]


class Trainer:
    """Manages the training loop for GenLigDG.

    Parameters
    ----------
    model : GenLigDG
    train_loader, val_loader : DataLoader
    stage : {1, 2, 3}
        Controls which parameters are trained and which losses are active.
    lr : float
        Initial learning rate.
    weight_decay : float
    loss_weights : LossWeights
    checkpoint_dir : Path
        Directory for saving checkpoints.
    use_wandb : bool
        If True, logs metrics to Weights & Biases.
    device : str | torch.device
    """

    def __init__(
        self,
        model: GenLigDG,
        train_loader: DataLoader,
        val_loader: DataLoader,
        stage: TrainingStage = 2,
        lr: float = 1e-4,
        weight_decay: float = 1e-2,
        loss_weights: LossWeights | None = None,
        checkpoint_dir: str | Path = "checkpoints",
        use_wandb: bool = False,
        device: str | torch.device = "cuda",
    ) -> None:
        raise NotImplementedError

    def fit(self, n_epochs: int) -> None:
        """Run training for `n_epochs` epochs."""
        raise NotImplementedError

    def _train_epoch(self) -> dict[str, float]:
        """One training epoch.  Returns dict of mean loss values."""
        raise NotImplementedError

    @torch.no_grad()
    def _val_epoch(self) -> dict[str, float]:
        """One validation epoch."""
        raise NotImplementedError

    def save_checkpoint(self, path: str | Path) -> None:
        """Save model weights and optimizer state."""
        raise NotImplementedError

    @classmethod
    def load_checkpoint(cls, path: str | Path, model: GenLigDG, **kwargs) -> "Trainer":
        """Restore a Trainer from a saved checkpoint."""
        raise NotImplementedError
