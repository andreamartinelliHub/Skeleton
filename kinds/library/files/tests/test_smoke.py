"""Fast checks: each piece works on its own, in a few seconds."""

import numpy as np
import pytest
import torch

from __PACKAGE__.data import SeriesDataModule, WindowDataset, synthetic
from __PACKAGE__.registry import GENERATORS, MODELS, Registry


@pytest.mark.parametrize("kind", ["linear", "sine", "cosine", "cube", "mix"])
def test_series_shape(kind):
    s = synthetic(kind, length=100, noise=0.0, seed=0)
    assert s.shape == (100,) and s.dtype == np.float32


def test_windows():
    ds = WindowDataset(np.arange(10, dtype=np.float32), window=3, horizon=2)
    x, y = ds[0]
    assert len(ds) == 6 and x.tolist() == [0, 1, 2] and y.tolist() == [3, 4]


def test_split_in_time():
    dm = SeriesDataModule(np.arange(100, dtype=np.float32), window=5, horizon=1, batch_size=8, val_fraction=0.2)
    assert len(dm.train_set) == 75 and len(dm.val_set) == 20     # 80 train points, 20 validation targets


def test_model_output():
    m = MODELS.build("mlp", window=8, horizon=2, hidden=4)
    assert m(torch.zeros(3, 8)).shape == (3, 2)


def test_registry_errors():
    r = Registry("thing")
    r.register("a")(lambda: 1)
    with pytest.raises(KeyError):
        r.register("a")(lambda: 2)
    with pytest.raises(KeyError):
        r.get("b")
    assert GENERATORS.names() == ["cosine", "cube", "linear", "mix", "sine"]
