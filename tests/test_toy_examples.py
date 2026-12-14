"""The toy examples work in a freshly generated project.

website runs every time: it has no dependencies and answers in milliseconds.
library, analysis and the wheel need uv and minutes: they run with SKELETON_SLOW=1.
"""

import json
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from common import ROOT, SLOW, make

HAS_UV = shutil.which("uv") is not None


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def request(url: str, data: dict | None = None) -> tuple[int, str]:
    body = json.dumps(data).encode() if data is not None else None
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"} if body else {})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        with e:
            return e.code, e.read().decode()


def run(cmd: list[str], cwd: Path, timeout: int) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)


class Website(unittest.TestCase):
    def test_server_answers(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = make("website", "prova", tmp)
            port = free_port()
            server = subprocess.Popen([sys.executable, "backend/server.py", str(port)], cwd=p,
                                      stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            try:
                base = f"http://127.0.0.1:{port}"
                for _ in range(50):                               # the server needs a moment to listen
                    try:
                        socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
                        break
                    except OSError:
                        time.sleep(0.1)
                status, page = request(base + "/")
                self.assertEqual(status, 200)
                self.assertIn("<html", page)
                status, body = request(base + "/api/time")
                self.assertEqual(status, 200)
                self.assertIn("server_time", json.loads(body))
                status, body = request(base + "/api/echo", {"text": "ciao"})
                self.assertEqual((status, json.loads(body)["uppercase"]), (200, "CIAO"))
                self.assertEqual(request(base + "/api/nope")[0], 404)
                self.assertEqual(request(base + "/nope.html")[0], 404)
            finally:
                server.terminate()
                server.communicate(timeout=5)                     # waits and closes the pipe
            self.assertTrue((p / "logs" / "requests.jsonl").is_file(), "every request is logged")


@unittest.skipUnless(SLOW and HAS_UV, "needs uv and minutes: SKELETON_SLOW=1")
class SlowToyExamples(unittest.TestCase):
    def test_library_tests_and_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = make("library", "prova", tmp)
            self.assertEqual(run(["uv", "sync", "-q"], p, 1800).returncode, 0)
            r = run(["uv", "run", "pytest", "-q"], p, 600)
            self.assertEqual(r.returncode, 0, r.stdout[-2000:])
            r = run(["uv", "run", "python", "-m", "prova"], p, 600)
            self.assertEqual(r.returncode, 0, r.stderr[-2000:])
            self.assertIn("vs persistence", r.stdout)

    def test_analysis_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = make("analysis", "prova", tmp)
            self.assertEqual(run(["uv", "sync", "-q"], p, 1800).returncode, 0)
            r = run(["uv", "run", "python", "pipeline.py"], p, 900)
            self.assertEqual(r.returncode, 0, r.stderr[-2000:])
            self.assertTrue((p / "out" / "01_file_formats.html").is_file())

    def test_wheel(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = run(["uv", "build", "--wheel", "-q", "-o", tmp], ROOT, 300)
            self.assertEqual(r.returncode, 0, r.stderr[-2000:])
            wheel = next(Path(tmp).glob("skeleton-*.whl"))
            names = zipfile.ZipFile(wheel).namelist()
            self.assertIn("skeleton/_data/template/DOC/README.md", names)
            self.assertIn("skeleton/_data/kinds/library/pyproject.template.toml", names)
            self.assertFalse([n for n in names if n.startswith(("DOC/", "tests/"))], "only the command, the model and the kinds")
            r = run(["uvx", "--from", str(wheel), "skeleton", "kind=website", "name=dal_wheel", f"dest={tmp}"], ROOT, 300)
            self.assertEqual(r.returncode, 0, r.stderr[-2000:])
            self.assertTrue((Path(tmp) / "dal_wheel" / "README.md").is_file())


if __name__ == "__main__":
    unittest.main()
