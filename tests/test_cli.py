"""The command line: key=value arguments, help, and the messages for wrong arguments."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import common  # noqa: F401  (puts Skeleton on the path)
from skeleton import cli


class CommandLine(unittest.TestCase):
    def test_help(self):
        for argv in ([], ["--help"], ["help"]):
            out = io.StringIO()
            with self.subTest(argv=argv), contextlib.redirect_stdout(out):
                self.assertEqual(cli.main(argv), 0)
            self.assertIn("kind=<kind> name=<name>", out.getvalue())

    def test_parse(self):
        self.assertEqual(cli.parse(["kind=library", "name=x", "dest=~/a b"]), {"kind": "library", "name": "x", "dest": "~/a b"})

    def test_wrong_arguments(self):
        cases = {"is not key=value": ["kind"],
                 "are required": ["kind=library"],
                 "unknown argument": ["kind=library", "name=x", "colour=red"]}
        for message, argv in cases.items():
            with self.subTest(argv=argv), self.assertRaises(SystemExit) as e:
                cli.main(argv)
            self.assertIn(message, str(e.exception.code))

    def test_dry_run_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(["kind=website", "name=prova", f"dest={tmp}", "dry=true"]), 0)
            self.assertEqual(list(Path(tmp).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
