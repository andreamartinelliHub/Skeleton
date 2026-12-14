"""Creates a new project from a kind, and optionally its GitHub repository.

A kind (kinds/<kind>/) is already the project to generate, with tokens in place of the names.
Pipeline of one generation, each step timed:
  1. copy the kind, replacing the tokens (__NAME__, __PACKAGE__, ...) in paths and text;
     what the kind's .gitignore excludes is not copied; X.template.toml becomes X.toml
  2. DOC: any file of the model (template/DOC) that the kind's DOC/ lacks
  3. write .skeleton.json (which kind, which Skeleton version)
  4. git init on main and first commit
  5. (gh=private|public) create the GitHub repository and push
"""

from __future__ import annotations

import json
import keyword
import re
import shutil
import subprocess
import time
from fnmatch import fnmatch
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from skeleton import __version__

PKG = Path(__file__).resolve().parent
DATA = PKG / "_data" if (PKG / "_data").is_dir() else PKG.parent      # installed wheel, or the repository
TEMPLATE = DATA / "template" / "DOC"                                  # the model of DOC: structure and guide, no content
KINDS_DIR = DATA / "kinds"
DEFAULT_DEST = DATA.parent if DATA == PKG.parent else None              # next to Skeleton; from a wheel: the current folder
KINDS = sorted(p.name for p in KINDS_DIR.iterdir() if (p / "README.md").is_file())   # a kind is a project with its README

TEXT_SUFFIXES = {".md", ".py", ".toml", ".yaml", ".yml", ".txt", ".html", ".css", ".js", ".json", ".ipynb", ".cfg", ".ini"}
TEXT_NAMES = {".gitignore", ".python-version", ".env.example"}
SKIP = {"__pycache__", ".venv", ".ipynb_checkpoints", ".pytest_cache", "lightning_logs", "outputs", "multirun"}
COMMIT = "[ADD]: Scheletro del progetto generato con Skeleton (kind={kind})"


@dataclass
class Options:
    kind: str
    name: str
    gh: str | None = None
    dest: str | None = None                                             # None: DEFAULT_DEST
    dry: bool = False


@contextmanager
def step(label: str):
    """Print the step with its time: every operation of the pipeline is measured on its own."""
    t0 = time.perf_counter()
    yield
    print(f"  ✓ {label} ({time.perf_counter() - t0:.2f} s)")


def package_name(name: str) -> str:
    """'dsipts-3' -> 'dsipts_3': the Python import name of the project."""
    pkg = re.sub(r"[^0-9a-z_]", "_", name.lower())
    if not pkg.isidentifier() or keyword.iskeyword(pkg):
        raise SystemExit(f"'{name}' cannot become a Python package name")
    return pkg


def render(text: str, tokens: dict[str, str]) -> str:
    for k, v in tokens.items():
        text = text.replace(k, v)
    return text


def is_text(p: Path) -> bool:
    return p.suffix in TEXT_SUFFIXES or p.name in TEXT_NAMES


def gitignored(folder: Path) -> list[str]:
    """The patterns of folder/.gitignore: what git would not keep, the generator does not copy."""
    f = folder / ".gitignore"
    lines = f.read_text(encoding="utf-8").splitlines() if f.is_file() else []
    return [ln.strip().rstrip("/") for ln in lines if ln.strip() and not ln.lstrip().startswith("#")]


def real_name(rel: str) -> str:
    """pyproject.template.toml → pyproject.toml. In a kind the file has another name, so an IDE does not import the kind as a project."""
    p = Path(rel)
    return str(p.with_name(p.name.replace(".template.", ".", 1))) if ".template." in p.name else rel


def copy_tree(src: Path, dst: Path, tokens: dict[str, str], keep: bool = False, ignore: list[str] = ()) -> int:
    """Copy src into dst, replacing tokens in paths and in text files. Returns the bytes written.

    keep=True leaves the files already in dst as they are: only the missing ones are added.
    ignore: patterns matched against every part of the path, as in a .gitignore.
    """
    written = 0
    for f in sorted(src.rglob("*")):
        rel = f.relative_to(src)
        if f.is_dir() or SKIP & set(rel.parts) or any(fnmatch(part, pat) for part in rel.parts for pat in ignore):
            continue
        out = dst / real_name(render(str(rel), tokens))
        if keep and out.exists():
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        if is_text(f):
            out.write_text(render(f.read_text(encoding="utf-8"), tokens), encoding="utf-8")
            out.chmod(f.stat().st_mode)
        else:
            shutil.copy2(f, out)
        written += out.stat().st_size
    return written


def git_author() -> str:
    """The name git signs commits with: it goes in the authors of the generated DOC."""
    r = subprocess.run(["git", "config", "--get", "user.name"], capture_output=True, text=True)
    return r.stdout.strip() or "<autori>"


def run(cmd: list[str], cwd: Path) -> None:
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"command failed: {' '.join(cmd)}\n{r.stderr.strip()}")


def skeleton_commit() -> str:
    r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=DATA, capture_output=True, text=True)
    return r.stdout.strip() or "unknown"


def generate(o: Options) -> Path:
    if o.kind not in KINDS:
        raise SystemExit(f"kind must be one of: {', '.join(KINDS)}")
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", o.name):
        raise SystemExit("name: letters, digits, '-' and '_', starting with a letter")
    if o.gh not in (None, "private", "public"):
        raise SystemExit("gh must be private or public (omit it to stay local)")
    base = Path(o.dest).expanduser() if o.dest else DEFAULT_DEST or Path.cwd()
    target = base.resolve() / o.name
    if target.exists():
        raise SystemExit(f"{target} already exists")
    if o.gh and not shutil.which("gh"):
        raise SystemExit("gh= needs the GitHub CLI (gh), logged in")

    tokens = {"__NAME__": o.name, "__PACKAGE__": package_name(o.name), "__KIND__": o.kind,
              "__DATE__": date.today().isoformat(), "__SKELETON_VERSION__": __version__, "__AUTHOR__": git_author()}
    kind = KINDS_DIR / o.kind
    print(f"skeleton {__version__}: kind={o.kind} name={o.name} → {target}" + (" (dry run)" if o.dry else ""))
    if o.dry:
        print(f"  would copy {kind} (DOC/ completed from the model), commit on main"
              + (f", create the {o.gh} GitHub repository '{o.name}' and push" if o.gh else ", local only"))
        return target

    t0 = time.perf_counter()
    with step(f"kind '{o.kind}'"):
        size = copy_tree(kind, target, tokens, ignore=gitignored(kind))
    with step("DOC completed from the model"):
        own = kind / "DOC"                                     # the documentation of the toy example
        from_kind = sorted(str(p.relative_to(own)) for p in own.rglob("*.md")) if own.is_dir() else []
        size += copy_tree(TEMPLATE, target / "DOC", tokens | {"<Nome del progetto>": o.name}, keep=True)
    with step(".skeleton.json"):
        meta = {"kind": o.kind, "skeleton_version": __version__, "skeleton_commit": skeleton_commit(),
                "created": tokens["__DATE__"], "doc_from_kind": from_kind}
        (target / ".skeleton.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    with step("git init on main and first commit"):
        run(["git", "init", "-q", "-b", "main"], target)
        run(["git", "add", "-A"], target)
        run(["git", "commit", "-q", "-m", COMMIT.format(kind=o.kind)], target)
    if o.gh:
        with step(f"GitHub repository ({o.gh}) and push"):
            run(["gh", "repo", "create", o.name, f"--{o.gh}", "--source", ".", "--remote", "origin", "--push"], target)

    print(f"done in {time.perf_counter() - t0:.2f} s, {size / 1e3:.0f} kB written\n")
    print(f"next: cd {target} and read README.md (or open README.html and example.html)")
    return target
