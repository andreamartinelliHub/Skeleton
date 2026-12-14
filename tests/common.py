"""Shared by the tests: paths, a quiet generator, a git identity for the commits of the test projects."""

import contextlib
import io
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from skeleton.generate import KINDS, Options, generate, is_text  # noqa: E402

SLOW = os.environ.get("SKELETON_SLOW") == "1"          # also the toy examples that need uv and minutes

# The first commit of a test project must not depend on the git identity of the machine.
for key, value in {"GIT_AUTHOR_NAME": "Skeleton test", "GIT_AUTHOR_EMAIL": "test@example.invalid",
                   "GIT_COMMITTER_NAME": "Skeleton test", "GIT_COMMITTER_EMAIL": "test@example.invalid"}.items():
    os.environ.setdefault(key, value)


def make(kind: str, name: str, dest, **kw) -> Path:
    """Generate a project without printing the steps."""
    with contextlib.redirect_stdout(io.StringIO()):
        return generate(Options(kind=kind, name=name, dest=str(dest) if dest else None, **kw))


def files(folder: Path) -> list[Path]:
    """Every file of a folder, .git excluded."""
    return [f for f in folder.rglob("*") if f.is_file() and ".git" not in f.relative_to(folder).parts]


def text_files(folder: Path) -> list[Path]:
    return [f for f in files(folder) if is_text(f)]


__all__ = ["ROOT", "KINDS", "SLOW", "make", "files", "text_files"]
