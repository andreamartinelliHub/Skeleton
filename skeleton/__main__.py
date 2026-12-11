"""Lets `python skeleton kind=... name=...` work from the Skeleton folder, without installing."""

import sys
from pathlib import Path

if __package__ in (None, ""):                       # run as `python skeleton`: make the package importable
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from skeleton.cli import main

if __name__ == "__main__":
    sys.exit(main())
