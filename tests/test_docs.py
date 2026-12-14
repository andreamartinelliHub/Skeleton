"""The rules of the documentation and of the pages, checked on the repository itself."""

import re
import unittest
from pathlib import Path

from common import KINDS, ROOT
from skeleton.generate import KINDS_DIR, TEMPLATE

DOCS = [ROOT / "DOC", *(KINDS_DIR / k / "DOC" for k in KINDS)]          # every DOC that follows the model
MD_LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")
HREF = re.compile(r'href="([^"]+)"')
HEADING = re.compile(r"^(#{1,6})\s+(.*)$", re.M)
ANCHOR = re.compile(r'<a id="([^"]+)"></a>')
EXTERNAL = ("http://", "https://", "mailto:", "fig:", "javascript:")


def md_files() -> list[Path]:
    return [f for f in ROOT.rglob("*.md") if not {".git", ".venv", "node_modules"} & set(f.relative_to(ROOT).parts)]


def slug(heading: str) -> str:
    """The anchor GitHub gives a heading."""
    h = re.sub(r"[^\w\- ]", "", heading.strip().lower().replace("`", ""))
    return h.replace(" ", "-")


def anchors(md: Path) -> set[str]:
    t = md.read_text(encoding="utf-8")
    return {slug(m.group(2)) for m in HEADING.finditer(t)} | set(ANCHOR.findall(t))


def links(md: Path) -> list[str]:
    """Markdown links, without those inside code."""
    t = re.sub(r"```.*?```", "", md.read_text(encoding="utf-8"), flags=re.S)
    return MD_LINK.findall(re.sub(r"`[^`\n]*`", "", t))


def sections(md: Path) -> list[str]:
    return [line for line in md.read_text(encoding="utf-8").splitlines() if line.startswith("## ")]


class Structure(unittest.TestCase):
    """Every DOC has the files and the sections of the model."""

    def test_same_files(self):
        model = sorted(str(f.relative_to(TEMPLATE)) for f in TEMPLATE.rglob("*.md"))
        for doc in DOCS:
            self.assertEqual(sorted(str(f.relative_to(doc)) for f in doc.rglob("*.md")), model, doc.relative_to(ROOT))

    def test_same_sections(self):
        for doc in DOCS:
            for m in TEMPLATE.glob("*.md"):
                if m.name in ("README.md", "GLOSSARIO.md"):        # their sections depend on the project
                    continue
                with self.subTest(file=str((doc / m.name).relative_to(ROOT))):
                    self.assertEqual(sections(doc / m.name), sections(m))

    def test_rationale_is_the_same_everywhere(self):
        model = (TEMPLATE / "RATIONALE.md").read_text(encoding="utf-8")
        for doc in DOCS:
            self.assertEqual((doc / "RATIONALE.md").read_text(encoding="utf-8"), model, doc.relative_to(ROOT))

    def test_readme_of_doc_stays_inside(self):
        for doc in [TEMPLATE, *DOCS]:
            outside = [t for t in links(doc / "README.md") if t.startswith("../") or t.startswith("/")]
            self.assertEqual(outside, [], doc.relative_to(ROOT))


class Links(unittest.TestCase):
    def test_markdown_links_and_anchors(self):
        broken = []
        for f in md_files():
            for target in links(f):
                if target.startswith(EXTERNAL):
                    continue
                path, _, frag = target.partition("#")
                dest = (f.parent / path).resolve() if path else f
                if not dest.exists():
                    broken.append(f"{f.relative_to(ROOT)}: {target}")
                elif frag and dest.suffix == ".md" and frag not in anchors(dest):
                    broken.append(f"{f.relative_to(ROOT)}: {target} (anchor)")
        self.assertEqual(broken, [])

    def test_html_links(self):
        broken = []
        for f in ROOT.glob("**/*.html"):
            if ".git" in f.relative_to(ROOT).parts:
                continue
            for target in HREF.findall(f.read_text(encoding="utf-8")):
                path = target.partition("#")[0]
                if path and not target.startswith(EXTERNAL) and "{" not in path and not (f.parent / path).exists():
                    broken.append(f"{f.relative_to(ROOT)}: {target}")
        self.assertEqual(broken, [])


class Kinds(unittest.TestCase):
    def test_readme_and_example_do_not_link_each_other(self):
        """Atomic documents: each one reads on its own."""
        for k in KINDS:
            d = KINDS_DIR / k
            for readme in ("README.md", "README.html"):
                self.assertNotIn("example.html", " ".join(links(d / readme) if readme.endswith(".md") else HREF.findall((d / readme).read_text(encoding="utf-8"))), f"{k}/{readme}")
            self.assertEqual([t for t in HREF.findall((d / "example.html").read_text(encoding="utf-8")) if "README" in t], [], f"{k}/example.html")

    def test_every_kind_is_a_complete_project(self):
        for k in KINDS:
            missing = [f for f in ("README.md", "README.html", "example.html", ".gitignore", "DOC/README.md") if not (KINDS_DIR / k / f).is_file()]
            self.assertEqual(missing, [], k)

    def test_no_pyproject_an_ide_would_import(self):
        """In a kind the file is pyproject.template.toml: PyCharm would import a pyproject.toml as a module named __NAME__."""
        self.assertEqual([str(f.relative_to(ROOT)) for f in KINDS_DIR.rglob("pyproject.toml")], [])


if __name__ == "__main__":
    unittest.main()
