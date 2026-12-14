"""Command line, through Hydra: `python -m __PACKAGE__ [mode=train|tune] [key=value ...]`."""

import hydra
from omegaconf import DictConfig

from __PACKAGE__.track import step


@hydra.main(config_path="conf", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    with step(f"run:{cfg.mode}", log=cfg.track.log):
        if cfg.mode == "train":
            from __PACKAGE__.train import train
            train(cfg)
        elif cfg.mode == "tune":
            from __PACKAGE__.tune import tune
            tune(cfg)
        else:
            raise ValueError(f"mode must be train or tune, not '{cfg.mode}'")


if __name__ == "__main__":
    main()
