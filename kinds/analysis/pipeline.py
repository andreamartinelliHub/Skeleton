"""The pipeline: notebooks in order, each one timed. `uv run python pipeline.py [names...]`."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from common import LOG, OUT  # noqa: E402
from track import step       # noqa: E402

STEPS = ["01_file_formats"]   # add new notebooks here, in reading order


def main(names: list[str]) -> None:
    for nb in names or STEPS:
        with step(nb, log=LOG, writes=[OUT]):
            subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute",
                            "--inplace", f"{nb}.ipynb"], cwd=ROOT / "notebooks", check=True)
        print(f"✓ {nb}")


if __name__ == "__main__":
    main(sys.argv[1:])
