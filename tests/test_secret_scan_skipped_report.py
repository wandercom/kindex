"""Coverage warnings for mask scans with no matches."""

import sqlite3
from contextlib import closing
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

    def test_no_matches_with_complete_coverage(self):
        self.assertEqual(
            format_report(MaskScanReport(names=["MADE_UP_KEY"], files=["/tmp/x"])),
            "Secret masking: 1 key name(s) from 1 file(s)\n"
            "No stored occurrences of known secret values.",
        )
