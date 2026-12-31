"""Coverage warnings for mask scans with no matches."""

from unittest import TestCase

from kindex.secret_scan import MaskScanReport, format_report


class TestMaskScanReport(TestCase):
    def test_no_matches_lists_skipped_tables(self):
        report = MaskScanReport(
            names=["MADE_UP_KEY"], files=["/tmp/x"], skipped_tables=["live_extra"]
        )
        self.assertEqual(format_report(report).splitlines()[1:], [
            "No stored occurrences of known secret values in scanned tables.",
            "Skipped tables: live_extra",
        ])

    def test_no_matches_with_complete_coverage(self):
        self.assertEqual(
            format_report(MaskScanReport(names=["MADE_UP_KEY"], files=["/tmp/x"])),
            "Secret masking: 1 key name(s) from 1 file(s)\n"
            "No stored occurrences of known secret values.",
        )
