"""Exercise archive selection and a competing commit on separate connections."""

import sqlite3
import unittest
from contextlib import closing
from tempfile import TemporaryDirectory
from unittest.mock import patch

from kindex import archive
from kindex.config import Config
from kindex.store import Store


class ArchiveWriterRace(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.config = Config(data_dir=directory.name)
        self.reader = Store(self.config)
        self.addCleanup(self.reader.close)
        self.writer = Store(self.config)
        self.addCleanup(self.writer.close)

    def test_reactivated_concept_survives_batch(self):
        for nid in ("C", "D"):
            self.reader.add_node(f"Concept {nid}", node_id=nid, node_type="concept")
            self.reader.update_node(nid, status="archived", weight=0.01)
        self.reader.conn.execute(
            "UPDATE nodes SET updated_at = '2000-01-01T00:00:00' WHERE id IN ('C', 'D')"
        )
        self.reader.conn.commit()

        select = archive.find_archivable_nodes

        def select_then_reactivate(store):
            ids = select(store)
            self.assertEqual(ids, ["C", "D"])
            self.writer.update_node("C", status="active", weight=0.8, content="fresh")
            self.writer.conn.commit()
            return ids

        with patch.object(archive, "find_archivable_nodes", select_then_reactivate):
            count = archive.archive_cycle(self.config, self.reader)

        self.assertEqual(count, 1)
        node = self.reader.get_node("C")
        self.assertEqual(node["status"], "active")
        self.assertEqual(node["weight"], 0.8)
        self.assertEqual(node["content"], "fresh")
        self.assertIsNone(self.reader.get_node("D"))
        with closing(sqlite3.connect(archive._current_archive_path(self.config))) as db:
            self.assertEqual(db.execute("SELECT id FROM archived_nodes").fetchall(), [("D",)])

    def test_explicit_move_accepts_active_concept(self):
        self.reader.add_node("Active concept", node_id="C", node_type="concept")
        self.assertEqual(archive.archive_nodes(self.config, self.reader, ["C"]), 1)


if __name__ == "__main__":
    unittest.main()
