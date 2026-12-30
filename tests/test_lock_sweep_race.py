"""Regression tests for concurrent changes during expired lock sweeps."""

import sqlite3
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch

from kindex.config import Config
from kindex.locks import cleanup_expired_locks, lock_node
from kindex.store import Store


class LockSweepRace(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        config = Config(data_dir=directory.name)
        self.store = Store(config)
        self.addCleanup(self.store.close)
        self.writer = Store(config)
        self.addCleanup(self.writer.close)
        self.update = self.store.atomic_extra_update
        self.first = self.expired("A")

    def expired(self, title):
        return self.store.add_node(
            title, extra={"lock": {"agent": "old", "expires_at": "2000-01-01T00:00:00"}}
        )

    def test_deleted_candidate_does_not_stop_sweep(self):
        remaining = {self.first, self.expired("B")}

        def delete_first(node_id, mutate):
            # Use the actual first candidate regardless of SQLite row order.
            if len(remaining) == 2:
                self.writer.delete_node(node_id)
                remaining.remove(node_id)
            return self.update(node_id, mutate)

        with patch.object(self.store, "atomic_extra_update", delete_first):
            self.assertEqual(cleanup_expired_locks(self.store), 1)
        survivor, = remaining
        self.assertNotIn("lock", self.store.get_node(survivor)["extra"])

    def test_refresh_survives_sweep(self):
        refreshed = {}

        def refresh(node_id, mutate):
            refreshed.update(lock_node(self.writer, node_id, "new"))
            return self.update(node_id, mutate)

        with patch.object(self.store, "atomic_extra_update", refresh):
            self.assertEqual(cleanup_expired_locks(self.store), 0)
        self.assertEqual(self.store.get_node(self.first)["extra"]["lock"], refreshed)

    def test_unexpected_errors_propagate(self):
        for error in (sqlite3.OperationalError("busy"), KeyError("unrelated")):
            with self.subTest(error=error):
                with patch.object(self.store, "atomic_extra_update", side_effect=error):
                    with self.assertRaises(type(error)):
                        cleanup_expired_locks(self.store)


if __name__ == "__main__":
    unittest.main()
