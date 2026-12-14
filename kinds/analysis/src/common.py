"""Shared by every notebook: folders, figure saving, numbers for the report, style."""

import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]      # the project folder: src/ holds the code
DATA, OUT = ROOT / "data", ROOT / "out"
FIG = OUT / "fig"
LOG = OUT / "steps.jsonl"
for d in (DATA, FIG):
    d.mkdir(parents=True, exist_ok=True)

INK, MUTED, ACCENT, SOFT = "#1f2328", "#6e7781", "#0969da", "#9ec5fe"
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e5e7eb", "axes.axisbelow": True,
                     "axes.titlelocation": "left", "axes.titleweight": "bold", "font.size": 10})


def save(fig, name: str) -> None:
    """Keep a figure for the report: out/fig/<name>.png."""
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")


def fact(key: str, value) -> None:
    """Keep a number for the report: out/facts.json. The text never copies numbers by hand."""
    p = OUT / "facts.json"
    facts = json.loads(p.read_text()) if p.exists() else {}
    facts[key] = value
    p.write_text(json.dumps(facts, indent=1, ensure_ascii=False))
