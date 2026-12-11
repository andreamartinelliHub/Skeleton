"""Model: a deep NN with 3 linear layers. Lightning calls its hooks (Template Method)."""

import lightning as L
import torch
from torch import nn

from __PACKAGE__.registry import MODELS


@MODELS.register("mlp")
class MLP(L.LightningModule):
    """window points → hidden → hidden → horizon points."""

    def __init__(self, window: int, horizon: int, hidden: int = 64, dropout: float = 0.0, lr: float = 1e-3):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.Sequential(
            nn.Linear(window, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, horizon),
        )
        self.loss = nn.MSELoss()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def training_step(self, batch, _):
        x, y = batch
        loss = self.loss(self(x), y)
        self.log("train_loss", loss, prog_bar=True)
        return loss

    def validation_step(self, batch, _):
        x, y = batch
        self.log("val_loss", self.loss(self(x), y), prog_bar=True)

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.hparams.lr)
