"""Coverage warnings for mask scans with no matches."""

import json
import sqlite3
import subprocess
import sys
from contextlib import closing, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from kindex import secret_mask
from kindex.config import Config
from kindex.secret_mask import SecretMask
from kindex.secret_scan import MaskScanReport, _scan, format_report, scan
from kindex.store import Store


class TestMaskScanReport(TestCase):
    def test_no_matches_lists_skipped_tables(self):
        report = MaskScanReport(
            names=["MADE_UP_KEY"], files=["/tmp/x"], skipped_tables=["live_extra"]
        )
        self.assertEqual(format_report(report).splitlines()[1:], [
            "No stored occurrences of known secret values in scanned tables.",
            "Skipped tables: live_extra",
        ])

    def test_no_matches_lists_skipped_archive_table(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            profile = root / "fake.env"
            profile.write_text("MADE_UP_KEY=ExampleValueForScan42\n", encoding="utf-8")
            (root / "archive").mkdir()
            with closing(sqlite3.connect(root / "archive" / "old.db")) as conn:
                conn.executescript("""
                    CREATE TABLE notes (id TEXT PRIMARY KEY, body TEXT) WITHOUT ROWID;
                    INSERT INTO notes VALUES ('one', 'ExampleValueForScan42');
                """)
            with closing(Store(Config(data_dir=directory))) as store:
                report = scan(store, SecretMask(files=[profile]))

        self.assertEqual(report.skipped_tables, ["archive/old.db:notes"])
        self.assertEqual(format_report(report).splitlines()[1:], [
            "No stored occurrences of known secret values in scanned tables.",
            "Skipped tables: archive/old.db:notes",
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

    def test_format_report_masks_plain_and_quoted_skipped_table_names(self):
        report = MaskScanReport(skipped_tables=[
            "notes_ExampleValueForScan42", "notes, ExampleValueForScan42",
        ])
        with TemporaryDirectory() as directory:
            profile = Path(directory) / "fake.env"
            profile.write_text("MADE_UP_KEY=ExampleValueForScan42\n", encoding="utf-8")
            with patch.object(secret_mask, "_active", SecretMask([profile])):
                output = format_report(report)

        self.assertNotIn("ExampleValueForScan42", output)
        self.assertEqual(
            output.splitlines()[-1],
            'Skipped tables: notes_$MADE_UP_KEY, "notes, $MADE_UP_KEY"',
        )

    def test_scan_masks_plain_skipped_table_name_with_explicit_mask(self):
        with TemporaryDirectory() as directory:
            profile = Path(directory) / "fake.env"
            profile.write_text("MADE_UP_KEY=ExampleValueForScan42\n", encoding="utf-8")
            with closing(Store(Config(data_dir=directory))) as store:
                store.conn.execute(
                    "CREATE TABLE notes_ExampleValueForScan42 (id TEXT PRIMARY KEY) WITHOUT ROWID"
                )
                report = scan(store, SecretMask([profile]))

        self.assertNotIn("ExampleValueForScan42", report.model_dump_json())
        self.assertEqual(format_report(report).splitlines()[1:], [
            "No stored occurrences of known secret values in scanned tables.",
            "Skipped tables: notes_$MADE_UP_KEY",
        ])

    def test_cli_masks_plain_skipped_table_name(self):
        with self._cli_scan(
            "CREATE TABLE notes_ExampleValueForScan42 (id TEXT PRIMARY KEY) WITHOUT ROWID"
        ) as run_scan:
            output = run_scan("utf-8")

        self.assertNotIn("ExampleValueForScan42", output)
        self.assertEqual(output.splitlines()[-1], "Skipped tables: notes_$MADE_UP_KEY")

    def test_cli_apply_lists_skipped_tables_when_only_identifiers_remain(self):
        with self._cli_scan("""
            CREATE TABLE records (id TEXT PRIMARY KEY);
            INSERT INTO records VALUES ('ExampleValueForScan42');
            CREATE TABLE live_extra (id TEXT PRIMARY KEY) WITHOUT ROWID;
        """) as run_scan:
            output = run_scan("utf-8", "--apply")

        self.assertNotIn("ExampleValueForScan42", output)
        self.assertNotIn("No stored occurrences", output)
        self.assertIn("Identifiers containing a known secret", output)
        self.assertIn("  records.id: 1", output.splitlines())
        self.assertEqual(output.splitlines()[-1], "Skipped tables: live_extra")

    def test_cli_reports_skipped_unicode_table_on_latin1_and_utf8(self):
        self._check_cli_skipped_table(
            'CREATE TABLE "履歴" (id TEXT PRIMARY KEY) WITHOUT ROWID;',
            "履歴", "latin-1",
        )

    def test_cli_cp932_distinguishes_skipped_table_from_scanned_table(self):
        # CP932 encodes both names identically and decodes them with U+FF5E.
        self._check_cli_skipped_table(
            """
            CREATE TABLE "notes\u301c" (id TEXT PRIMARY KEY) WITHOUT ROWID;
            CREATE TABLE "notes\uff5e" (id TEXT PRIMARY KEY);
            """,
            "notes\u301c", "cp932",
        )

    def test_cli_cp864_escapes_percent_in_plain_and_quoted_table_names(self):
        # CP864 cannot encode ASCII '%', even inside a JSON string.
        with self._cli_scan("""
            CREATE TABLE "100%" (id TEXT PRIMARY KEY) WITHOUT ROWID;
            CREATE TABLE "notes, 50%" (id TEXT PRIMARY KEY) WITHOUT ROWID;
        """) as run_scan:
            report = json.loads(run_scan("utf-8", "--json"))
            self.assertEqual(report["skipped_tables"], ["100%", "notes, 50%"])
            self.assertEqual(run_scan("cp864").splitlines()[1:], [
                "No stored occurrences of known secret values in scanned tables.",
                r'Skipped tables: "100\u0025", "notes, 50\u0025"',
            ])
            self.assertEqual(
                run_scan("utf-8").splitlines()[-1],
                'Skipped tables: 100%, "notes, 50%"',
            )

    def test_cli_masks_known_value_before_escaping_percent(self):
        with self._cli_scan(
            'CREATE TABLE "notes, Example%ForScan42" (id TEXT PRIMARY KEY) WITHOUT ROWID;',
            value="Example%ForScan42",
        ) as run_scan:
            self.assertEqual(
                run_scan("cp864").splitlines()[-1],
                'Skipped tables: "notes, $MADE_UP_KEY"',
            )

    @contextmanager
    def _cli_scan(self, schema, *, value="ExampleValueForScan42"):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "kin.yaml"
            config.write_text("secret_mask:\n  files: [fake.env]\n", encoding="utf-8")
            (root / "fake.env").write_text(f"MADE_UP_KEY={value}\n", encoding="utf-8")
            with closing(sqlite3.connect(root / "kindex.db")) as conn:
                conn.executescript(schema)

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

            yield run_scan

    def _check_cli_skipped_table(self, schema, skipped, limited_encoding):
        with self._cli_scan(schema) as run_scan:
            report = json.loads(run_scan(limited_encoding, "--json"))
            self.assertEqual(report["names"], ["MADE_UP_KEY"])
            self.assertEqual(report["rows"], 0)
            self.assertEqual(report["unmaskable"], {})
            self.assertEqual(report["skipped_tables"], [skipped])

            for encoding, label in ((limited_encoding, json.dumps(skipped)), ("utf-8", skipped)):
                with self.subTest(encoding=encoding):
                    lines = run_scan(encoding).splitlines()
                    self.assertEqual(lines[-1], f"Skipped tables: {label}")

    def test_no_matches_with_complete_coverage(self):
        self.assertEqual(
            format_report(MaskScanReport(names=["MADE_UP_KEY"], files=["/tmp/x"])),
            "Secret masking: 1 key name(s) from 1 file(s)\n"
            "No stored occurrences of known secret values.",
        )
