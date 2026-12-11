"""Creates a new project: kind files + DOC + first commit, and optionally the GitHub repository.

Pipeline of one generation, each step timed:
  1. copy the kind's files, replacing the tokens (__NAME__, __PACKAGE__, ...) in paths and text
  2. copy DOC, filling its marked sections with the kind's snippets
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
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from skeleton import __version__

PKG = Path(__file__).resolve().parent
DATA = PKG / "_data" if (PKG / "_data").is_dir() else PKG.parent      # installed wheel, or the repository
DOC = DATA / "DOC"
KINDS_DIR = DATA / "kinds"
KINDS = sorted(p.name for p in KINDS_DIR.iterdir() if (p / "files").is_dir())

TEXT_SUFFIXES = {".md", ".py", ".toml", ".yaml", ".yml", ".txt", ".html", ".css", ".js", ".json", ".ipynb", ".cfg", ".ini"}
TEXT_NAMES = {".gitignore", ".python-version", ".env.example"}
SKIP = {"__pycache__", ".venv", ".ipynb_checkpoints", ".pytest_cache", "lightning_logs", "outputs", "multirun"}
MARKER = re.compile(r"<!-- skeleton:(\w+) -->\n(.*?)\n<!-- /skeleton:\1 -->\n", re.S)
COMMIT = "[ADD]: Scheletro del progetto generato con Skeleton (kind={kind})"


@dataclass
class Options:
    kind: str
    name: str
    gh: str | None = None
    dest: str = "."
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


def copy_tree(src: Path, dst: Path, tokens: dict[str, str]) -> int:
    """Copy src into dst, replacing tokens in paths and in text files. Returns the bytes written."""
    written = 0
    for f in sorted(src.rglob("*")):
        rel = f.relative_to(src)
        if f.is_dir() or SKIP & set(rel.parts):
            continue
        out = dst / render(str(rel), tokens)
        out.parent.mkdir(parents=True, exist_ok=True)
        if is_text(f):
            out.write_text(render(f.read_text(encoding="utf-8"), tokens), encoding="utf-8")
            out.chmod(f.stat().st_mode)
        else:
            shutil.copy2(f, out)
        written += out.stat().st_size
    return written


def fill_doc(doc: Path, snippets: Path, tokens: dict[str, str]) -> list[str]:
    """Replace each marked section of DOC with the kind's snippet, if it has one; drop the markers."""
    used = []

    def swap(m: re.Match) -> str:
        s = snippets / f"{m.group(1)}.md"
        if s.is_file():
            used.append(m.group(1))
            return render(s.read_text(encoding="utf-8"), tokens).rstrip("\n") + "\n"
        return m.group(2) + "\n"

    for f in doc.rglob("*.md"):
        f.write_text(MARKER.sub(swap, f.read_text(encoding="utf-8")), encoding="utf-8")
    return sorted(set(used))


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
    target = Path(o.dest).expanduser().resolve() / o.name
    if target.exists():
        raise SystemExit(f"{target} already exists")
    if o.gh and not shutil.which("gh"):
        raise SystemExit("gh= needs the GitHub CLI (gh), logged in")

    tokens = {"__NAME__": o.name, "__PACKAGE__": package_name(o.name), "__KIND__": o.kind,
              "__DATE__": date.today().isoformat(), "__SKELETON_VERSION__": __version__}
    kind = KINDS_DIR / o.kind
    print(f"skeleton {__version__}: kind={o.kind} name={o.name} → {target}" + (" (dry run)" if o.dry else ""))
    if o.dry:
        print(f"  would copy {kind / 'files'} and DOC/, commit on main"
              + (f", create the {o.gh} GitHub repository '{o.name}' and push" if o.gh else ", local only"))
        return target

    t0 = time.perf_counter()
    with step(f"files of kind '{o.kind}'"):
        size = copy_tree(kind / "files", target, tokens)
    with step("DOC"):
        size += copy_tree(DOC, target / "DOC", tokens | {"<Nome del progetto>": o.name})
        filled = fill_doc(target / "DOC", kind / "snippets", tokens)
    with step(".skeleton.json"):
        meta = {"kind": o.kind, "skeleton_version": __version__, "skeleton_commit": skeleton_commit(),
                "created": tokens["__DATE__"], "doc_sections_filled": filled}
        (target / ".skeleton.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    with step("git init on main and first commit"):
        run(["git", "init", "-q", "-b", "main"], target)
        run(["git", "add", "-A"], target)
        run(["git", "commit", "-q", "-m", COMMIT.format(kind=o.kind)], target)
    if o.gh:
        with step(f"GitHub repository ({o.gh}) and push"):
            run(["gh", "repo", "create", o.name, f"--{o.gh}", "--source", ".", "--remote", "origin", "--push"], target)

    print(f"done in {time.perf_counter() - t0:.2f} s, {size / 1e3:.0f} kB written\n")
    print(f"next: cd {target} and read README.md (DOC/1_MANUALE.md for the details)")
    return target
