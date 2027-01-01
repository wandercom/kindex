"""Exercise archive selection and a competing commit on separate connections."""

import sqlite3
from contextlib import closing
from datetime import datetime
from unittest.mock import Mock, patch

import pytest

from kindex import archive
from kindex.config import Config
from kindex.store import Store


@pytest.fixture
def config(tmp_path):
    return Config(data_dir=str(tmp_path))


OLD = "2000-01-01T00:00:00"


@pytest.mark.parametrize(
    "status, weight, recent, content",
    [
        pytest.param("active", 0.8, True, "fresh", id="reactivated"),
        pytest.param("active", 0.01, False, "original", id="status-only"),
        pytest.param("archived", 0.8, False, "original", id="weight-only"),
        pytest.param("archived", 0.01, True, "original", id="age-only"),
    ],
)
def test_changed_concept_survives_batch(config, status, weight, recent, content):
    with closing(Store(config)) as reader, closing(Store(config)) as writer:
        for nid in ("C", "D"):
            reader.add_node(f"Concept {nid}", node_id=nid, node_type="concept", content="original")
            reader.update_node(nid, status="archived", weight=0.01)
        source = reader.conn
        source.execute("UPDATE nodes SET updated_at = ? WHERE id IN ('C', 'D')", (OLD,))
        source.commit()
        assert archive.find_archivable_nodes(reader) == ["C", "D"]

        updated_at = datetime.now().isoformat(timespec="seconds") if recent else OLD
        expected = (status, weight, updated_at, content)
        committed = False

        def execute(sql, *args):
            nonlocal committed
            if sql == "BEGIN IMMEDIATE" and not committed:
                # Commit after any unlocked reads, just before SQLite takes the lock.
                # Store.update_node would also refresh the age in the single-field cases.
                writer.conn.execute(
                    "UPDATE nodes SET status=?, weight=?, updated_at=?, content=? WHERE id='C'",
                    expected,
                )
                writer.conn.commit()
                committed = True
            return source.execute(sql, *args)

        connection = Mock(wraps=source)
        connection.execute.side_effect = execute
        with patch.object(reader, "_conn", connection):
            count = archive.archive_cycle(config, reader)

        assert committed
        assert count == 1
        node = reader.get_node("C")
        assert (node["status"], node["weight"], node["updated_at"], node["content"]) == expected
        assert reader.get_node("D") is None
        with closing(sqlite3.connect(archive._current_archive_path(config))) as db:
            assert db.execute("SELECT id FROM archived_nodes").fetchall() == [("D",)]


def test_explicit_move_accepts_active_concept(config):
    with closing(Store(config)) as store:
        store.add_node("Active concept", node_id="C", node_type="concept")
        assert archive.archive_nodes(config, store, ["C"]) == 1
