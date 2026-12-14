"""Facade for training: data, model and trainer from the config, one call."""

import lightning as L
import torch
from lightning.pytorch.loggers import CSVLogger
from omegaconf import DictConfig

from __PACKAGE__.data import SeriesDataModule, series_from
from __PACKAGE__.registry import MODELS
from __PACKAGE__.track import step


def persistence_mse(dm: SeriesDataModule) -> float:
    """Naive baseline: tomorrow equals today. The model is useful only if it does better."""
    errs = [((y - x[..., -1:]) ** 2).mean() for x, y in dm.val_dataloader()]
    return float(torch.stack(errs).mean())


def train(cfg: DictConfig, max_epochs: int | None = None, quiet: bool = False) -> dict[str, float]:
    log = cfg.track.log
    L.seed_everything(cfg.seed, workers=True, verbose=False)
    with step("data", log=log, kind=cfg.data.kind):
        series = series_from(cfg)
        dm = SeriesDataModule(series, cfg.data.window, cfg.data.horizon, cfg.data.batch_size, cfg.data.val_fraction)
    with step("model", log=log, model=cfg.model.name):
        model = MODELS.build(cfg.model.name, window=cfg.data.window, horizon=cfg.data.horizon,
                             hidden=cfg.model.hidden, dropout=cfg.model.dropout, lr=cfg.model.lr)
    trainer = L.Trainer(max_epochs=max_epochs or cfg.trainer.max_epochs, accelerator=cfg.trainer.accelerator,
                        logger=CSVLogger(cfg.trainer.log_dir, name=cfg.data.kind), enable_checkpointing=False,
                        enable_progress_bar=not quiet, enable_model_summary=not quiet, deterministic=True)
    with step("fit", log=log, writes=[cfg.trainer.log_dir]):
        trainer.fit(model, datamodule=dm)
    result = {"val_mse": float(trainer.callback_metrics["val_loss"]), "persistence_mse": persistence_mse(dm)}
    if not quiet:
        better = result["val_mse"] < result["persistence_mse"]
        print(f"\n{cfg.data.kind}: val MSE {result['val_mse']:.4f} vs persistence {result['persistence_mse']:.4f}"
              f" → {'better' if better else 'not better'} than the naive baseline")
    return result
