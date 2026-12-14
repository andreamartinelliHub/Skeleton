"""Generation: every kind becomes a complete project, and wrong arguments stop before writing anything."""

import json
import re
import subprocess
import tempfile
import tomllib
import unittest
import uuid
from datetime import date
from pathlib import Path

from common import KINDS, ROOT, files, make, text_files
from skeleton import __version__
from skeleton.generate import COMMIT, KINDS_DIR, TEMPLATE, copy_tree, gitignored, package_name, real_name

TOKEN = re.compile(r"__(NAME|PACKAGE|KIND|DATE|AUTHOR|SKELETON_VERSION)__")
SCAFFOLDING = re.compile(r"^> (\*\*)?Guida|<Nome del progetto>", re.M)     # what the model has and a project must not


def git(project: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=project, capture_output=True, text=True, check=True).stdout.strip()


class GeneratedProject(unittest.TestCase):
    """One project per kind, generated once for all the tests of this class."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.projects = {kind: make(kind, f"prova-{kind}", cls.tmp.name) for kind in KINDS}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_entry_files(self):
        for kind, p in self.projects.items():
            missing = [f for f in ("README.md", "README.html", "example.html", ".gitignore", ".skeleton.json") if not (p / f).is_file()]
            self.assertEqual(missing, [], kind)

    def test_doc_has_every_file_of_the_model(self):
        model = sorted(str(f.relative_to(TEMPLATE)) for f in TEMPLATE.rglob("*.md"))
        for kind, p in self.projects.items():
            self.assertEqual(sorted(str(f.relative_to(p / "DOC")) for f in (p / "DOC").rglob("*.md")), model, kind)

    def test_no_token_or_scaffolding_left(self):
        for kind, p in self.projects.items():
            in_paths = [str(f.relative_to(p)) for f in files(p) if TOKEN.search(str(f.relative_to(p)))]
            in_text = [str(f.relative_to(p)) for f in text_files(p) if TOKEN.search(t := f.read_text(encoding="utf-8")) or SCAFFOLDING.search(t)]
            self.assertEqual(in_paths + in_text, [], kind)

    def test_names(self):
        for kind, p in self.projects.items():
            self.assertEqual([f.name for f in files(p) if ".template." in f.name], [], kind)
            if (KINDS_DIR / kind / "pyproject.template.toml").is_file():
                meta = tomllib.loads((p / "pyproject.toml").read_text(encoding="utf-8"))
                self.assertEqual(meta["project"]["name"], f"prova-{kind}")
        self.assertTrue((self.projects["library"] / "src" / "prova_library" / "__init__.py").is_file())

    def test_skeleton_json(self):
        for kind, p in self.projects.items():
            meta = json.loads((p / ".skeleton.json").read_text(encoding="utf-8"))
            own = KINDS_DIR / kind / "DOC"
            self.assertEqual(meta["kind"], kind)
            self.assertEqual(meta["skeleton_version"], __version__)
            self.assertEqual(meta["created"], date.today().isoformat())
            self.assertEqual(meta["doc_from_kind"], sorted(str(f.relative_to(own)) for f in own.rglob("*.md")))

    def test_first_commit(self):
        for kind, p in self.projects.items():
            self.assertEqual(git(p, "branch", "--show-current"), "main")
            self.assertEqual(git(p, "log", "--format=%s"), COMMIT.format(kind=kind))
            self.assertEqual(git(p, "status", "--porcelain"), "", f"{kind}: something left out of the first commit")


class CopyRules(unittest.TestCase):
    def test_real_name(self):
        self.assertEqual(real_name("pyproject.template.toml"), "pyproject.toml")
        self.assertEqual(real_name("a/b/package.template.json"), "a/b/package.json")
        self.assertEqual(real_name("src/template.py"), "src/template.py")

    def test_package_name(self):
        self.assertEqual(package_name("Prova-Lib"), "prova_lib")
        with self.assertRaises(SystemExit):
            package_name("class")

    def test_gitignore_decides_what_is_copied(self):
        with tempfile.TemporaryDirectory() as src, tempfile.TemporaryDirectory() as dst:
            src, dst = Path(src), Path(dst)
            for rel, text in {".gitignore": "# no\n.env\nlogs/\n*.ckpt\ndata/\n", "a.py": "x", ".env": "SECRET=1",
                              "logs/r.jsonl": "{}", "m.ckpt": "w", "data/cache.bin": "c", "data.py": "kept: not a folder",
                              "sub/__pycache__/m.pyc": "c", "pyproject.template.toml": 'name = "__NAME__"\n'}.items():
                (src / rel).parent.mkdir(parents=True, exist_ok=True)
                (src / rel).write_text(text)
            copy_tree(src, dst, {"__NAME__": "prova"}, ignore=gitignored(src))
            self.assertEqual(sorted(str(f.relative_to(dst)) for f in dst.rglob("*") if f.is_file()),
                             [".gitignore", "a.py", "data.py", "pyproject.toml"])
            self.assertEqual((dst / "pyproject.toml").read_text(), 'name = "prova"\n')


class Refusals(unittest.TestCase):
    """Every wrong argument stops with a message, and the destination stays as it was."""

    def test_wrong_arguments_write_nothing(self):
        cases = [("kind must be one of", dict(kind="blog", name="prova")),
                 ("letters, digits", dict(kind="website", name="1prova")),
                 ("letters, digits", dict(kind="website", name="a b")),
                 ("Python package name", dict(kind="library", name="class")),
                 ("gh must be private or public", dict(kind="website", name="prova", gh="internal"))]
        for message, args in cases:
            with self.subTest(**args), tempfile.TemporaryDirectory() as tmp:
                with self.assertRaises(SystemExit) as e:
                    make(dest=tmp, **args)
                self.assertIn(message, str(e.exception.code))
                self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_existing_folder_is_not_touched(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "prova").mkdir()
            (Path(tmp) / "prova" / "mio.txt").write_text("mio")
            with self.assertRaises(SystemExit) as e:
                make("website", "prova", tmp)
            self.assertIn("already exists", str(e.exception.code))
            self.assertEqual([f.name for f in (Path(tmp) / "prova").iterdir()], ["mio.txt"])

    def test_dry_run_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = make("library", "prova", tmp, dry=True)
            self.assertEqual(target, Path(tmp).resolve() / "prova")
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_default_dest_is_next_to_skeleton(self):
        name = f"prova_{uuid.uuid4().hex[:8]}"
        target = make("website", name, None, dry=True)
        self.assertEqual(target, ROOT.parent.resolve() / name)
        self.assertFalse(target.exists())


if __name__ == "__main__":
    unittest.main()
