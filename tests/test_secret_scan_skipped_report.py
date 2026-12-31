"""Coverage warnings for mask scans with no matches."""

import json
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from kindex.secret_mask import SecretMask
from kindex.secret_scan import MaskScanReport, _scan, format_report


class TestMaskScanReport(TestCase):
    def test_no_matches_lists_skipped_tables(self):
        report = MaskScanReport(
            names=["MADE_UP_KEY"], files=["/tmp/x"], skipped_tables=["live_extra"]
        )
        self.assertEqual(format_report(report).splitlines()[1:], [
            "No stored occurrences of known secret values in scanned tables.",
            "Skipped tables: live_extra",
        ])

    def test_skipped_table_names_are_unambiguous(self):
        report = MaskScanReport()
        with closing(sqlite3.connect(":memory:")) as conn:
            conn.executescript("""
                CREATE TABLE "" (id TEXT PRIMARY KEY) WITHOUT ROWID;
                CREATE TABLE "notes, history" (id TEXT PRIMARY KEY) WITHOUT ROWID;
                CREATE TABLE notes (id TEXT PRIMARY KEY) WITHOUT ROWID;
                CREATE TABLE history (id TEXT PRIMARY KEY) WITHOUT ROWID;
            """)
            _scan(conn, SecretMask(files=[]), "live", report)

        self.assertEqual(
            format_report(report).splitlines()[-1],
            'Skipped tables: "", history, notes, "notes, history"',
        )

    def test_cli_reports_skipped_unicode_table_on_latin1_and_utf8(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "kin.yaml"
            config.write_text("secret_mask:\n  files: [fake.env]\n", encoding="utf-8")
            (root / "fake.env").write_text("MADE_UP_KEY=ExampleValueForScan42\n", encoding="utf-8")
            with closing(sqlite3.connect(root / "kindex.db")) as conn:
                conn.execute('CREATE TABLE "履歴" (id TEXT PRIMARY KEY) WITHOUT ROWID')

            def run_scan(encoding, *flags):
                result = subprocess.run(
                    [sys.executable, "-m", "kindex.cli", "mask", "scan",
                     "--config", str(config), "--data-dir", str(root), *flags],
                    cwd=root,
                    env={
                        "HOME": str(root),
                        "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src"),
                        "PYTHONDONTWRITEBYTECODE": "1",
                        "PYTHONIOENCODING": f"{encoding}:strict",
                        "KIN_NO_SCHEDULER_WRITES": "1",
                    },
                    capture_output=True, encoding=encoding, timeout=30,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                return result.stdout

            report = json.loads(run_scan("latin-1", "--json"))
            self.assertEqual(report["names"], ["MADE_UP_KEY"])
            self.assertEqual(report["rows"], 0)
            self.assertEqual(report["unmaskable"], {})
            self.assertEqual(report["skipped_tables"], ["履歴"])

            for encoding, label in (("latin-1", json.dumps("履歴")), ("utf-8", "履歴")):
                with self.subTest(encoding=encoding):
                    lines = run_scan(encoding).splitlines()
                    self.assertEqual(lines[-1], f"Skipped tables: {label}")

    def test_no_matches_with_complete_coverage(self):
        self.assertEqual(
            format_report(MaskScanReport(names=["MADE_UP_KEY"], files=["/tmp/x"])),
            "Secret masking: 1 key name(s) from 1 file(s)\n"
            "No stored occurrences of known secret values.",
        )
