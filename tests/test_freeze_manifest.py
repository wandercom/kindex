"""Offline checks for the future recall benchmark's freeze manifests."""

import hashlib
import os
import sys
import unittest
from codecs import BOM_UTF8
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
    import future_recall_ablation as benchmark


class FreezeManifestTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.fixture = Path(directory.name)
        corpus = self.fixture / "sources.json"
        corpus.write_bytes(b'{"sources":[]}')
        self.expected = hashlib.sha256(corpus.read_bytes()).hexdigest()
        self.main = self.fixture / "FREEZE.sha256"
        self.stress = self.fixture / "STRESS_FREEZE.sha256"
        for manifest in (self.main, self.stress):
            manifest.write_text(f"{self.expected}  sources.json\n")
        self.work_dir = Mock(spec=Path)
        self.work_dir.mkdir.side_effect = AssertionError("Created work directory")

    def run_benchmark(self):
        with patch.dict(os.environ, PYTHONHASHSEED="0"), patch.object(
            benchmark, "FIXTURE", self.fixture
        ):
            benchmark.run(SimpleNamespace(work_dir=self.work_dir))

    def test_matching_digest(self):
        for manifest in (self.main, self.stress):
            self.assertEqual(benchmark.check_manifest(manifest), {"sources.json": self.expected})

    def test_matching_multiple_entries(self):
        queries = self.fixture / "queries.json"
        queries.write_bytes(b'{"queries":[]}')
        digest = hashlib.sha256(queries.read_bytes()).hexdigest()
        self.main.write_text(f"{self.expected}  sources.json\n{digest}  queries.json\n")
        self.assertEqual(
            benchmark.check_manifest(self.main),
            {"sources.json": self.expected, "queries.json": digest},
        )

    def test_check_manifest_rejects_empty_file(self):
        for manifest in (self.main, self.stress):
            with self.subTest(manifest=manifest.name):
                manifest.write_bytes(b"")
                with self.assertRaises(ValueError) as error:
                    benchmark.check_manifest(manifest)
                self.assertIn(manifest.name, str(error.exception))

    def test_matching_manifests_reach_work_directory_creation(self):
        self.work_dir.mkdir.side_effect = FileExistsError("Stop before opening stores")
        with self.assertRaises(FileExistsError):
            self.run_benchmark()
        self.work_dir.mkdir.assert_called_once_with(parents=True, exist_ok=False)

    def assert_rejected(self, manifest, contents):
        manifest.write_bytes(contents)
        original_open = Path.open

        def open_manifest(path, *args, **kwargs):
            self.assertIn(path, (self.main, self.stress), f"Premature fixture read: {path}")
            return original_open(path, *args, **kwargs)

        with patch.object(Path, "open", open_manifest):
            with self.assertRaises(ValueError) as error:
                self.run_benchmark()
        self.assertIn(manifest.name, str(error.exception))
        self.work_dir.mkdir.assert_not_called()

    def test_empty_main(self):
        self.assert_rejected(self.main, b"")

    def test_both_empty(self):
        self.stress.write_bytes(b"")
        self.assert_rejected(self.main, b"")

    def test_empty_stress(self):
        self.assert_rejected(self.stress, b"")

    def test_whitespace_main(self):
        self.assert_rejected(self.main, b" \t\n ")

    def test_whitespace_stress(self):
        self.assert_rejected(self.stress, b" \t\n ")

    def test_no_complete_stress_entry(self):
        for contents in (
            BOM_UTF8,
            self.expected.encode(),
            b"0  sources.json\n",
            b"z" * 64 + b"  sources.json\n",
        ):
            with self.subTest(contents=contents):
                self.assert_rejected(self.stress, contents)

    def test_truncated_second_entry(self):
        self.assert_rejected(self.main, self.main.read_bytes() + self.expected.encode())

    def test_mismatched_digest_stops_before_mkdir(self):
        for manifest in (self.main, self.stress):
            with self.subTest(manifest=manifest.name):
                manifest.write_text(f"{'0' * 64}  sources.json\n")
                with self.assertRaisesRegex(ValueError, "Frozen fixture mismatch: sources[.]json"):
                    self.run_benchmark()
                self.work_dir.mkdir.assert_not_called()
                manifest.write_text(f"{self.expected}  sources.json\n")
