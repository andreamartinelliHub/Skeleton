"""Data: a synthetic series (or a file), cut into windows, split in time, served by a DataModule."""

from pathlib import Path

import lightning as L
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from __PACKAGE__.registry import GENERATORS


# ---- Strategy: each generator maps x in [-1, 1] to a clean series ------------------------
@GENERATORS.register("linear")
def linear(x: np.ndarray) -> np.ndarray:
    return x


@GENERATORS.register("sine")
def sine(x: np.ndarray) -> np.ndarray:
    return np.sin(8 * np.pi * x)


@GENERATORS.register("cosine")
def cosine(x: np.ndarray) -> np.ndarray:
    return np.cos(8 * np.pi * x)


@GENERATORS.register("cube")
def cube(x: np.ndarray) -> np.ndarray:
    return x ** 3


@GENERATORS.register("mix")
def mix(x: np.ndarray) -> np.ndarray:
    return (linear(x) + sine(x) + cosine(x) + cube(x)) / 4


def synthetic(kind: str, length: int, noise: float, seed: int) -> np.ndarray:
    """A series of `length` points: the clean generator plus Gaussian noise of std `noise`."""
    x = np.linspace(-1, 1, length)
    rng = np.random.default_rng(seed)
    return (GENERATORS.get(kind)(x) + rng.normal(0, noise, length)).astype(np.float32)


def read_series(path: str | Path, column: str) -> np.ndarray:
    """Simplified reading: one numeric column from a .csv or .parquet file."""
    path = Path(path)
    readers = {".csv": pd.read_csv, ".parquet": pd.read_parquet}
    if path.suffix not in readers:
        raise ValueError(f"{path.name}: only .csv and .parquet are read")
    return readers[path.suffix](path)[column].to_numpy(dtype=np.float32)


class WindowDataset(Dataset):
    """Item i: the `window` points from i (input) and the `horizon` points after them (target)."""

    def __init__(self, series: np.ndarray, window: int, horizon: int):
        self.s = torch.from_numpy(series)
        self.window, self.horizon = window, horizon

    def __len__(self) -> int:
        return len(self.s) - self.window - self.horizon + 1

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        w = i + self.window
        return self.s[i:w], self.s[w:w + self.horizon]


class SeriesDataModule(L.LightningDataModule):
    """Train on the first part of the series, validate on the last: never on points from the future."""

    def __init__(self, series: np.ndarray, window: int, horizon: int, batch_size: int, val_fraction: float):
        super().__init__()
        cut = int(len(series) * (1 - val_fraction))
        self.train_set = WindowDataset(series[:cut], window, horizon)
        self.val_set = WindowDataset(series[cut - window:], window, horizon)   # val windows may look back into train
        self.batch_size = batch_size

    def train_dataloader(self) -> DataLoader:
        return DataLoader(self.train_set, batch_size=self.batch_size, shuffle=True)

    def val_dataloader(self) -> DataLoader:
        return DataLoader(self.val_set, batch_size=self.batch_size)


def series_from(cfg) -> np.ndarray:
    """The series the config asks for: synthetic by default, a file when data.source is a path."""
    if cfg.data.source == "synthetic":
        return synthetic(cfg.data.kind, cfg.data.length, cfg.data.noise, cfg.seed)
    return read_series(cfg.data.source, cfg.data.column)
