"""Live secret scan guarantees, independent of the optional MCP server."""

from pathlib import Path
from unittest.mock import Mock

import pytest

from kindex import archive, secret_scan, vectors
from kindex.config import Config
from kindex.secret_mask import SecretMask
from kindex.store import Store

SECRET = "SyntheticScanValue84721"


@pytest.fixture
def store(tmp_path):
    db = Store(Config(data_dir=str(tmp_path / "data")))
    try:
        yield db
    finally:
        db.close()


@pytest.fixture
def mask(tmp_path):
    profile = tmp_path / "synthetic.env"
    profile.write_text(f"TEST_TOKEN={SECRET}\n")
    return SecretMask([profile], keys=["TEST_TOKEN"])


def _seed_node(store):
    node_id = store.add_node("Historical note", "clean")
    store.conn.execute("UPDATE nodes SET content = ? WHERE id = ?", (SECRET, node_id))
    store.conn.commit()
    return node_id


def _apply_count(store):
    return store.conn.execute(
        "SELECT count(*) FROM activity_log WHERE action = 'secret_mask_apply'"
    ).fetchone()[0]


def test_scan_only_reports_genuinely_skipped_tables(store, mask):
    assert secret_scan.scan(store, mask).skipped_tables == []
    store.conn.execute("CREATE TABLE notes (id TEXT PRIMARY KEY) WITHOUT ROWID")
    assert secret_scan.scan(store, mask).skipped_tables == ["notes"]


@pytest.mark.parametrize("apply", [False, True])
def test_scan_reports_archived_supersession_ids_without_rewriting_them(store, mask, apply):
    # IDs written before masking was configured can contain a now-known value.
    old = store.add_node("Earlier note", node_id=f"old-{SECRET}")
    new = store.add_node("Later note", node_id=f"new-{SECRET}")
    store.add_edge(new, old, "supersedes")
    assert archive.archive_nodes(store.config, store, [old]) == 1
    _seed_node(store)  # Exercise the locked rescan on apply.

    report = secret_scan.scan(store, mask, apply=apply)

    assert report.applied is apply
    assert report.skipped_tables == []
    assert report.unmaskable["archived_supersessions.predecessor"] == 1
    assert report.unmaskable["archived_supersessions.successor"] == 1
    assert SECRET not in report.model_dump_json()
    assert SECRET not in secret_scan.format_report(report)
    pair, = store.conn.execute("SELECT predecessor, successor FROM archived_supersessions")
    assert tuple(pair) == (old, new)
    assert store.suggestion_predecessors() == {old}


def test_apply_preserves_foreign_key_while_masking_same_row(store, mask):
    conn = store.conn
    conn.execute("CREATE TABLE parents (id TEXT PRIMARY KEY)")
    conn.execute("CREATE TABLE children (parent_id TEXT REFERENCES parents(id), note TEXT)")
    conn.execute("INSERT INTO parents VALUES (?)", (SECRET,))
    conn.execute("INSERT INTO children VALUES (?, ?)", (SECRET, SECRET))
    conn.commit()

    report = secret_scan.scan(store, mask, apply=True)

    assert report.applied
    assert report.unmaskable["children.parent_id"] == 1
    assert "children.parent_id" in secret_scan.format_report(report)
    row = conn.execute(
        "SELECT parent_id, note FROM children JOIN parents ON parent_id = parents.id"
    ).fetchone()
    assert tuple(row) == (SECRET, "$TEST_TOKEN")
    assert conn.execute("PRAGMA foreign_key_check").fetchall() == []


def test_empty_apply_does_no_work(store, mask, monkeypatch):
    rewrite = Mock()
    monkeypatch.setattr(secret_scan, "_rewrite", rewrite)
    before = store.conn.total_changes

    report = secret_scan.scan(store, mask, apply=True)

    assert report.rows == 0
    assert report.applied is False
    assert report.snapshots == []
    rewrite.assert_not_called()
    assert store.conn.total_changes == before
    assert _apply_count(store) == 0


def test_live_failure_rolls_back_and_propagates(store, mask, monkeypatch):
    node_id = _seed_node(store)
    rewrite = secret_scan._rewrite
    failure = RuntimeError("injected after live update")

    def content():
        return store.conn.execute(
            "SELECT content FROM nodes WHERE id = ?", (node_id,)
        ).fetchone()[0]

    def fail_after_update(conn, hits):
        rewrite(conn, hits)
        assert content() == "$TEST_TOKEN"
        raise failure

    monkeypatch.setattr(secret_scan, "_rewrite", fail_after_update)
    with pytest.raises(RuntimeError) as caught:
        secret_scan.scan(store, mask, apply=True)

    assert caught.value is failure
    assert not store.conn.in_transaction
    assert content() == SECRET
    assert _apply_count(store) == 0


@pytest.mark.parametrize("state_dir", ["state", SECRET, "line\nbreak"])
def test_apply_maintains_search_embeddings_wal_and_reports_snapshot(
    store, mask, monkeypatch, tmp_path, state_dir
):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / state_dir))
    node_id = _seed_node(store)
    store.add_node("Unchanged note", "clean")
    enqueue = Mock()
    monkeypatch.setattr(vectors, "enqueue_embeddings", enqueue)
    statements = []
    store.conn.set_trace_callback(statements.append)
    try:
        report = secret_scan.scan(store, mask, apply=True)
    finally:
        store.conn.set_trace_callback(None)

    assert report.applied
    assert _apply_count(store) == 1
    # Update triggers alone can remove the token without rebuilding the index.
    sql = {" ".join(stmt.lower().split()) for stmt in statements}
    assert "insert into nodes_fts(nodes_fts) values('rebuild')" in sql
    assert store.fts_search(SECRET) == []
    enqueue.assert_called_once_with(store, [node_id])
    assert "pragma wal_checkpoint(truncate)" in sql

    snapshot, = report.snapshots
    assert Path(snapshot).is_file()
    assert tmp_path / state_dir in Path(snapshot).parents
    rendered = secret_scan.format_report(report)
    # Only the required recovery path may contain the synthetic value.
    assert rendered.endswith(f"\n  {snapshot}")
    assert SECRET not in rendered.replace(snapshot, "", 1)
