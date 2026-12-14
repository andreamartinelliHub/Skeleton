"""Step 01: everything notebook 01_file_formats calls. One function per question."""

import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from common import ACCENT, DATA, LOG, MUTED, SOFT, fact, save
from formats import FORMATS, measure, table
from track import step


def origins() -> pd.DataFrame:
    """Q1: why each format was born, and where it is used today."""
    t = pd.DataFrame(FORMATS).T.rename_axis("format")
    t.columns = ["nato nel", "perché è nato", "si legge a mano", "pro", "contro", "usi oggi"]
    return t.sort_values("nato nel")


def measures(rows: int = 50_000, repeat: int = 3) -> pd.DataFrame:
    """Q2-Q4: measure every format once, then reuse the cache in data/."""
    cache = DATA / f"measures_{rows}.parquet"
    with step("measures", log=LOG, rows=rows, cached=cache.exists()):
        if not cache.exists():
            with tempfile.TemporaryDirectory() as d:
                measure(table(rows), Path(d), repeat).to_parquet(cache)
        m = pd.read_parquet(cache)
    fact("rows", f"{rows:,}".replace(",", "."))
    fact("smallest", m.size_mb.idxmin())
    fact("largest", m.size_mb.idxmax())
    fact("ratio_largest_smallest", round(m.size_mb.max() / m.size_mb.min(), 1))
    return m


def plot_sizes(m: pd.DataFrame) -> None:
    """Q2: how much the same table weighs in each format."""
    s = m.size_mb.sort_values()
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.barh(s.index, s.values, color=ACCENT)
    for y, v in enumerate(s.values):
        ax.text(v, y, f" {v:.1f} MB", va="center", fontsize=8, color=MUTED)
    ax.set(title="La stessa tabella, in formati diversi", xlabel="MB su disco")
    save(fig, "01_sizes")


def plot_zip(m: pd.DataFrame) -> None:
    """Q3: how much zip saves: a lot on text, little on formats that are already compressed."""
    s = m.sort_values("zip_saving")
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.barh(s.index, s.zip_saving * 100, color=SOFT)
    for y, v in enumerate(s.zip_saving * 100):
        ax.text(v, y, f" {v:.0f} %", va="center", fontsize=8, color=MUTED)
    ax.set(title="Quanto spazio risparmia lo zip", xlabel="% di spazio risparmiato", xlim=(0, 100))
    save(fig, "01_zip")
    fact("zip_best", s.zip_saving.idxmax())
    fact("zip_best_pct", round(s.zip_saving.max() * 100))
    fact("zip_parquet_pct", round(m.loc["parquet", "zip_saving"] * 100))


def plot_speed(m: pd.DataFrame) -> None:
    """Q4: write and read time, in RAM and on disk."""
    cols = ["write_ram_s", "write_disk_s", "read_ram_s", "read_disk_s"]
    labels = ["scrittura in RAM", "scrittura su disco", "lettura da RAM", "lettura da disco"]
    s = m.sort_values("write_disk_s")[cols] * 1000
    fig, ax = plt.subplots(figsize=(7, 3.4))
    w = 0.2
    for i, (c, lab) in enumerate(zip(cols, labels)):
        ax.barh([y + (i - 1.5) * w for y in range(len(s))], s[c], height=w, label=lab,
                color=[ACCENT, SOFT, "#1a7f37", "#aceebb"][i])
    ax.set_yticks(range(len(s)), s.index)
    ax.set(title="Quanto costa scrivere e leggere", xlabel="millisecondi (scala logaritmica)", xscale="log")
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    save(fig, "01_speed")
    fact("fastest_write", s.write_disk_s.idxmin())
    fact("slowest_write", s.write_disk_s.idxmax())
    fact("ram_vs_disk_csv", round(m.loc["csv", "write_disk_s"] / m.loc["csv", "write_ram_s"], 1))
