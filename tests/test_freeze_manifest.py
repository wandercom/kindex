"""Offline checks for the future recall benchmark's freeze manifests."""

import hashlib
import os
import sys
import unittest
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

    def test_matching_digest(self):
        for manifest in (self.main, self.stress):
            self.assertEqual(benchmark.check_manifest(manifest), {"sources.json": self.expected})

    def test_matching_manifests_reach_work_directory_creation(self):
        work_dir = Mock(spec=Path)
        work_dir.mkdir.side_effect = FileExistsError("Stop before opening stores")
        with patch.dict(os.environ, PYTHONHASHSEED="0"), patch.object(
            benchmark, "FIXTURE", self.fixture
        ), self.assertRaises(FileExistsError):
            benchmark.run(SimpleNamespace(work_dir=work_dir))
        work_dir.mkdir.assert_called_once_with(parents=True, exist_ok=False)

    def assert_rejected(self, manifest, contents):
        manifest.write_bytes(contents)
        work_dir = Mock(spec=Path)
        work_dir.mkdir.side_effect = AssertionError("Created work directory")
        original_open = Path.open

        def open_manifest(path, *args, **kwargs):
            self.assertIn(path, (self.main, self.stress), f"Premature fixture read: {path}")
            return original_open(path, *args, **kwargs)

        with patch.dict(os.environ, PYTHONHASHSEED="0"), patch.object(
            benchmark, "FIXTURE", self.fixture
        ), patch.object(Path, "open", open_manifest):
            with self.assertRaises(ValueError) as error:
                benchmark.run(SimpleNamespace(work_dir=work_dir))
        self.assertIn(manifest.name, str(error.exception))
        work_dir.mkdir.assert_not_called()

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
