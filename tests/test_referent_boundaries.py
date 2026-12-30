"""Boundary and failure cases for file and repository referents."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from kindex import referent
from kindex.config import Config
from kindex.store import Store


def file_binding(path, data):
    return {
        "path": str(path),
        "digest_scope": "file",
        "content_digest": hashlib.sha256(data).hexdigest(),
    }


class TestReferentBoundaries(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def open_store(self):
        store = Store(Config(data_dir=str(self.root / "data")))
        self.addCleanup(store.close)
        return store

    def test_commit_hint_limits(self):
        for length in (6, 7, 64, 65):
            with self.subTest(length=length):
                binding = {"path": ".", "digest_scope": "repo", "content_digest": "a" * length}
                if length in (7, 64):
                    self.assertEqual(referent.validate_referent(binding), binding)
                else:
                    with self.assertRaises(referent.ReferentError):
                        referent.validate_referent(binding)

    def test_hash_includes_last_byte_after_two_full_chunks(self):
        path = self.root / "payload"
        data = bytes(range(256)) * 512 + b"x"
        path.write_bytes(data)
        binding = file_binding(path, data)
        expected = binding["content_digest"]
        self.assertEqual(referent.hash_file(path), expected)

        changed = data[:-1] + b"y"
        path.write_bytes(changed)
        self.assertEqual(
            referent.check_node_referent({"referent": binding}),
            referent.ReferentCheck("stale", expected, hashlib.sha256(changed).hexdigest()),
        )

    def test_json_binding_prefers_explicit_base_over_cwd(self):
        base = self.root / "project"
        base.mkdir()
        (base / "source").write_bytes(b"project")
        (self.root / "source").write_bytes(b"local")
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(self.root)
        binding = file_binding("source", b"project")
        node = {"referent": json.dumps(binding)}
        expected = binding["content_digest"]
        self.assertEqual(
            referent.check_node_referent(node, base),
            referent.ReferentCheck("fresh", expected, expected),
        )
        self.assertEqual(
            referent.check_node_referent(node),
            referent.ReferentCheck("stale", expected, hashlib.sha256(b"local").hexdigest()),
        )

    def test_repo_scope_never_hashes_even_an_existing_file(self):
        path = self.root / "source"
        path.write_bytes(b"file")
        binding = {"path": str(path), "digest_scope": "repo", "content_digest": "abcdef0"}
        with patch.object(referent, "hash_file") as hash_file:
            self.assertEqual(
                referent.check_node_referent({"referent": binding}),
                referent.ReferentCheck("unhashable", "abcdef0"),
            )
            hash_file.assert_not_called()

    def test_sweep_reports_only_active_bindings_and_logs_digest_evidence(self):
        store = self.open_store()
        path = self.root / "source"
        path.write_bytes(b"new")
        binding = file_binding(path, b"old")
        store.add_node("Changed", node_id="changed", referent=binding)
        store.add_node("Archived", node_id="archived", status="archived", referent=binding)
        store.add_node("Unbound", node_id="plain")
        store.add_node("Repository", node_id="repo", referent={
            "path": str(path), "digest_scope": "repo", "content_digest": "abcdef0",
        })

        evidence = {
            "expected_digest": binding["content_digest"],
            "actual_digest": hashlib.sha256(b"new").hexdigest(),
        }
        self.assertEqual(referent.stale_sweep(store), {
            "checked": 2, "fresh": 0, "unhashable": 1,
            "stale": [{"id": "changed", "title": "Changed", **evidence}],
            "missing": [], "cleared": [],
        })
        self.assertNotIn("referent_stale", store.get_node("archived")["extra"])
        marker = store.get_node("changed")["extra"]["referent_stale"]
        self.assertTrue(marker["detected_at"])
        self.assertEqual(marker, {
            "reason": "digest-mismatch", **evidence, "detected_at": marker["detected_at"],
        })
        rows = store.conn.execute(
            "SELECT target_id, details FROM activity_log WHERE action = 'referent_stale'"
        )
        self.assertEqual([(key, json.loads(details)) for key, details in rows],
                         [("changed", marker)])

    def test_read_error_reports_missing_and_failed_rebind_preserves_state(self):
        store = self.open_store()
        path = self.root / "source"
        path.write_bytes(b"changed")
        binding = file_binding(path, b"original")
        store.add_node(
            "Claim", node_id="claim", referent=binding,
            asserted_at="2025-01-01T00:00:00Z", true_of="2025-01-02T00:00:00Z",
        )
        referent.stale_sweep(store)
        before = store.get_node("claim")
        self.assertEqual(before["extra"]["referent_stale"]["reason"], "digest-mismatch")
        with patch.object(referent, "hash_file", side_effect=OSError("read failed")):
            self.assertEqual(
                referent.check_node_referent(before),
                referent.ReferentCheck("missing", binding["content_digest"]),
            )
            with self.assertRaisesRegex(OSError, "read failed"):
                referent.rebind(store, "claim")

        after = store.get_node("claim")
        for key in ("referent", "asserted_at", "true_of", "extra"):
            self.assertEqual(after[key], before[key], key)
