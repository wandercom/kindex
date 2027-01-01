"""Release tag boundaries and the checker's command-line contract."""

import runpy
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check-release-version.py"
check_release_version = runpy.run_path(str(SCRIPT))["check_release_version"]


class TestReleaseVersionBoundaries(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.project = Path(directory) / "pyproject.toml"
        self.project.write_text('[project]\nversion = "12.34.56"\n')

    def test_matching_multidigit_version(self):
        self.assertEqual(check_release_version("v12.34.56", self.project), "12.34.56")

    def test_mismatch_in_either_direction(self):
        for tag in ("v12.34.55", "v12.34.57"):
            with self.subTest(tag=tag):
                with self.assertRaisesRegex(ValueError, "does not name the committed project version"):
                    check_release_version(tag, self.project)

    def test_format_requires_literal_dots_and_ascii_digits(self):
        for tag in ("v12-34.56", "v12.34/56", "v１２.34.56", "v12.３４.56", "v12.34.５６"):
            with self.subTest(tag=tag):
                with self.assertRaisesRegex(ValueError, r"must use the vX\.Y\.Z format"):
                    check_release_version(tag, self.project)

    def run_checker(self, *args):
        return subprocess.run(
            [sys.executable, SCRIPT, *args], capture_output=True, text=True, timeout=10
        )

    def test_cli_prints_only_the_version(self):
        result = self.run_checker("v12.34.56", self.project)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "12.34.56\n")
        self.assertEqual(result.stderr, "")

    def assert_cli_error(self, message, *args):
        result = self.run_checker(*args)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertEqual(result.stdout, "")
        self.assertIn(message, result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_cli_malformed_tag(self):
        self.assert_cli_error("must use the vX.Y.Z format", "v12-34.56", self.project)

    def test_cli_mismatched_version(self):
        for tag in ("v12.34.55", "v12.34.57"):
            with self.subTest(tag=tag):
                self.assert_cli_error(
                    f"Release tag {tag} does not name the committed project version 12.34.56",
                    tag,
                    self.project,
                )

    def test_cli_wrong_argument_count(self):
        for args in ((), ("v12.34.56",), ("v12.34.56", self.project, "extra")):
            with self.subTest(args=args):
                self.assert_cli_error(
                    "Usage: check-release-version.py vX.Y.Z path/to/pyproject.toml", *args
                )
