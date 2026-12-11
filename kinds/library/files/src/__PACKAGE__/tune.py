"""Facade for the hyperparameter search: Optuna tries configs, each trial is a short training."""

import optuna
from omegaconf import DictConfig, OmegaConf

from __PACKAGE__.track import step
from __PACKAGE__.train import train


def tune(cfg: DictConfig) -> dict:
    def objective(trial: optuna.Trial) -> float:
        c = OmegaConf.merge(cfg, {"model": {
            "hidden": trial.suggest_int("hidden", 16, 128, log=True),
            "lr": trial.suggest_float("lr", 1e-4, 1e-2, log=True),
            "dropout": trial.suggest_float("dropout", 0.0, 0.3),
        }})
        with step("trial", log=cfg.track.log, number=trial.number):
            return train(c, max_epochs=cfg.tune.max_epochs, quiet=True)["val_mse"]

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=cfg.seed))
    study.optimize(objective, n_trials=cfg.tune.n_trials, timeout=cfg.tune.timeout)
    print(f"\nbest val MSE {study.best_value:.4f} with {study.best_params}")
    print("use it: python -m __PACKAGE__ " + " ".join(f"model.{k}={v:.4g}" if isinstance(v, float) else f"model.{k}={v}"
                                                 for k, v in study.best_params.items()))
    return study.best_params
