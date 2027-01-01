"""A proposal and a rejection refer to the nodes present when cron ran."""

from __future__ import annotations

import sqlite3
import subprocess
import sys
from contextlib import closing

import pytest

from kindex import archive, daemon, dream, graph, graph_transfer
from kindex.config import Config
from kindex.schema import CREATE_TABLES, CROSS_COMPONENT_SUGGESTION_SOURCE
from kindex.store import SchemaMigrationError, Store


TITLE = "Seasonal planning schedule"
PEER = TITLE + " notes"
CRON = CROSS_COMPONENT_SUGGESTION_SOURCE


@pytest.fixture
def store(tmp_path):
    with closing(Store(Config(data_dir=str(tmp_path / "data")))) as graph_store:
        yield graph_store


def kin(store, *args):
    return subprocess.run(
        [sys.executable, "-m", "kindex.cli", *args, "--data-dir", str(store.config.data_path)],
        capture_output=True, text=True, timeout=30,
    )


def accept_cli(store, sid, *, success=False):
    result = kin(store, "suggest", "--accept", str(sid))
    assert result.returncode == (0 if success else 1), (result.stdout, result.stderr)
    assert ("Accepted" in result.stdout) is success
    if not success:
        assert "Cannot accept" in result.stderr


def assert_unlinked(store, sid):
    assert not store.conn.in_transaction
    assert store.pending_suggestion(sid) is not None
    assert not store.conn.execute("SELECT 1 FROM edges WHERE type = 'relates_to'").fetchone()


def legacy_titles(store):
    """v16 wrote titles without any identity triggers or candidate IDs."""
    store.conn.executescript("""
        DROP TRIGGER bind_cron_ids;
        DROP TRIGGER reject_cron_pair;
        DROP TRIGGER bind_suggestion_pairs;
        DROP TABLE suggestion_pairs;
        DROP INDEX idx_suggestions_title_pair;
        DROP INDEX idx_nodes_supersedes;
        UPDATE meta SET value = '16' WHERE key = 'schema_version';
    """)


def legacy_arcs(store):
    """Leave the same columns, log and arc weights as the v21 writers."""
    store.conn.executescript("""
        DROP TRIGGER bind_cron_ids;
        DROP TRIGGER reject_cron_pair;
        DROP INDEX idx_nodes_supersession_source;
        ALTER TABLE edges DROP COLUMN supersedes_reverse;
        DROP TABLE IF EXISTS archived_supersessions;
        DELETE FROM suggestion_pairs WHERE suggestion_id IN (
            SELECT id FROM suggestions WHERE identity_kind = 'node_id'
        );
        UPDATE meta SET value = '21' WHERE key = 'schema_version';
    """)


def legacy_archive(store):
    """v22 retained whole archive rows but no lookup in the fast graph."""
    store.conn.executescript("""
        DROP TABLE IF EXISTS archived_supersessions;
        UPDATE meta SET value = '22' WHERE key = 'schema_version';
    """)


def prune_log(store):
    with store.conn as db:
        db.execute("UPDATE activity_log SET timestamp = '2000-01-01'")
    assert store.prune_activity() > 0


def prune_peer_creation(store, peer):
    with store.conn as db:
        db.execute("UPDATE nodes SET created_at = '2000-01-01' WHERE id = ?", (peer,))
        db.execute("UPDATE activity_log SET timestamp = '2000-01-01' WHERE target_id = ?", (peer,))
    assert store.prune_activity() == 1


@pytest.mark.parametrize("history", ["manual", "chain"])
@pytest.mark.parametrize("consumer", ["cli", "dream", "store", "status", "ranking"])
def test_replaying_an_archived_predecessor_cannot_revive_a_proposal(store, history, consumer):
    store.add_node(TITLE, node_id="first")
    store.add_node(TITLE, node_id="second")
    assert daemon._suggest_links(store) == 1
    (proposal,) = store.pending_suggestions()
    sid = proposal["id"]
    a, b = proposal["concept_a"], proposal["concept_b"]
    old, peer = (a, b) if history == "manual" else (b, a)
    snapshot = graph_transfer.export_record(store.peek_node(old), [], {old}, public=False)
    if history == "manual":
        current = store.add_node(TITLE, node_id="current")
        result = kin(store, "link", current, old, "supersedes")
        assert result.returncode == 0, result.stderr
        assert archive.archive_nodes(store.config, store, [old]) == 1
    else:
        middle = store.supersede_node(old, TITLE)["id"]
        current = store.supersede_node(middle, TITLE)["id"]
        assert archive.archive_nodes(store.config, store, [old, middle]) == 2

    assert graph_transfer.import_records(store, [snapshot])["created"] == 1
    assert store.peek_node(old)["status"] == "active"
    assert not store.edges_to(old) and not store.edges_from(old)
    prune_log(store)
    store.close()

    if consumer == "cli":
        accept_cli(store, sid)
    elif consumer == "dream":
        assert dream.auto_apply_suggestions(store) == 0
    elif consumer == "store":
        with pytest.raises(ValueError, match="superseded"):
            store.accept_suggestion(sid, a, b)
    elif consumer == "status":
        with pytest.raises(ValueError, match="superseded"):
            store.update_suggestion(sid, "accepted")
    else:
        store.update_node(old, weight=1.0)
        store.update_node(current, weight=0.1)
        assert set(graph.build_nx_from_store(store, active_only=True, limit=2)) == {current, peer}
        (fresh,) = graph.suggest_cross_component_links(store, max_suggestions=1)
        assert {fresh["id_a"], fresh["id_b"]} == {current, peer}
        assert daemon._suggest_links(store) == 1
        assert dream.auto_apply_suggestions(store) == 1
        assert [e["to_id"] for e in store.edges_from(peer)] == [current]
        assert not store.edges_to(old) and not store.edges_from(old)
        assert store.pending_suggestions() == [proposal]
        return
    assert_unlinked(store, sid)


@pytest.mark.parametrize("evidence", ["manual", "marker", "provenance", "retired"])
def test_upgrade_indexes_rotated_archives_before_replaying_a_snapshot(store, evidence):
    old = store.add_node(TITLE, node_id="original")
    peer = store.add_node(PEER)
    snapshot = graph_transfer.export_record(store.peek_node(old), [], {old}, public=False)
    sid = store.add_suggestion(old, peer, source=CRON, identity_kind="node_id")
    if evidence == "manual":
        current = store.add_node(TITLE)
        store.add_edge(current, old, "supersedes")
    elif evidence == "retired":
        current = store.supersede_node(old, TITLE)["id"]
        store.delete_node(current)
    else:
        # A partial transfer can carry just the marker or the provenance.
        record = {"id": "current", "title": TITLE}
        if evidence == "marker":
            record["extra"] = {"supersedes": old}
        else:
            record.update(prov_activity="supersede", prov_source=old)
        assert graph_transfer.import_records(store, [record])["created"] == 1
        assert archive.archive_nodes(store.config, store, ["current"]) == 1
    assert archive.archive_nodes(store.config, store, [old]) == 1
    path = archive._current_archive_path(store.config)
    rotated = path.with_name("archive_20000101_000000.db")
    path.rename(rotated)
    before = rotated.read_bytes()
    legacy_archive(store)
    prune_log(store)
    store.close()
    assert graph_transfer.import_records(store, [snapshot])["created"] == 1
    assert rotated.read_bytes() == before
    assert store.suggestion_predecessors() == {old}
    assert store.suggestion_predecessors((old, peer)) == {old}
    accept_cli(store, sid)
    assert_unlinked(store, sid)


def test_failed_archive_does_not_commit_a_predecessor_record(store):
    old, new = store.add_node(TITLE), store.add_node(PEER)
    store.add_edge(new, old, "supersedes")
    store.conn.execute("""
        CREATE TRIGGER stop_archive BEFORE DELETE ON nodes
        BEGIN SELECT RAISE(ABORT, 'still in use'); END
    """)
    assert archive.archive_nodes(store.config, store, [old]) == 0
    assert store.peek_node(old)
    assert not store.conn.execute("SELECT 1 FROM archived_supersessions").fetchone()
    assert store.suggestion_predecessors() == {old}


def test_fresh_graph_indexes_existing_archives_before_importing_older_nodes(store, tmp_path):
    old, current = store.add_node(TITLE), store.add_node(PEER)
    store.add_edge(current, old, "supersedes")
    assert archive.archive_nodes(store.config, store, [old]) == 1
    # The archive can be recovered separately from a graph export.
    config = Config(data_dir=str(tmp_path / "recovered"))
    archive._current_archive_path(config).write_bytes(
        archive._current_archive_path(store.config).read_bytes())
    with closing(Store(config)) as recovered:
        graph_transfer.import_records(recovered, [{"id": old, "title": TITLE}])
        assert recovered.suggestion_predecessors() == {old}
        assert not graph.build_nx_from_store(recovered, active_only=True)


def interrupt_upgrade(store):
    # Inject a failure on the final write, after the recovery snapshot
    # replaced the previous migration reason but before the version stamp.
    store.close()
    with closing(sqlite3.connect(store.db_path)) as db:
        db.execute("""
            CREATE TRIGGER stop_v23 BEFORE UPDATE OF value ON meta
            WHEN NEW.key = 'schema_version' AND NEW.value = '23'
            BEGIN SELECT RAISE(ABORT, 'interrupted upgrade'); END
        """)
    with pytest.raises(SchemaMigrationError, match="interrupted upgrade"):
        store.get_meta("schema_version")
    with closing(sqlite3.connect(store.db_path)) as db:
        assert db.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone() == ("22",)
        assert not db.execute("SELECT 1 FROM sqlite_master WHERE name='archived_supersessions'").fetchone()
        db.execute("DROP TRIGGER stop_v23")


def test_v23_rollback_leaves_the_v22_graph_and_archives_recoverable(store):
    old, current = store.add_node(TITLE), store.add_node(PEER)
    store.add_edge(current, old, "supersedes")
    assert archive.archive_nodes(store.config, store, [old]) == 1
    legacy_archive(store)
    before = archive._current_archive_path(store.config).read_bytes()
    interrupt_upgrade(store)
    assert archive._current_archive_path(store.config).read_bytes() == before
    assert store.get_meta("schema_version") == "23"
    assert store.suggestion_predecessors() == {old}


@pytest.mark.parametrize("upgrade", ["direct", "v22", "pruned_v22", "archived_v22", "retry_v23"])
@pytest.mark.parametrize("import_first", [True, False])
def test_independent_import_opposes_local_supersession_on_upgrade(store, import_first, upgrade):
    a = store.add_node(TITLE, node_id="a")
    b = store.add_node(TITLE, node_id="b")
    peer = store.add_node(PEER)
    sid = store.add_suggestion(a, peer, source=CRON, identity_kind="node_id")
    records = [{"id": b, "edges": [{"type": "supersedes", "to": a, "bidirectional": False}]}]
    if import_first:
        assert graph_transfer.import_records(store, records)["edges"] == 1
    store.add_edge(a, b, "supersedes", bidirectional=False)
    if not import_first:
        assert graph_transfer.import_records(store, records)["edges"] == 1
    legacy_arcs(store)
    if upgrade != "direct":
        store._migrate_v22()
        store.set_meta("schema_recovery_snapshot_reason", "schema-v21-to-v22")
        store._log("db_snapshot", details={"reason": "schema-v21-to-v22"})
        assert store.edges_from(b)[0]["supersedes_reverse"] == 1
        if upgrade in ("pruned_v22", "retry_v23"):
            prune_log(store)
        elif upgrade == "archived_v22":
            # v22 copied the incorrectly inferred flag into the whole row.
            from kindex.schema import ARCHIVED_SUPERSESSIONS_SCHEMA

            store.conn.execute(ARCHIVED_SUPERSESSIONS_SCHEMA)
            assert archive.archive_nodes(store.config, store, [b]) == 1
            legacy_archive(store)
    store.close()
    if upgrade == "retry_v23":
        interrupt_upgrade(store)
    accept_cli(store, sid)
    assert store.get_meta("schema_v23_direction_origin") is None
    assert store.suggestion_predecessors() == {a, b}
    if upgrade == "archived_v22":
        assert archive.restore_node(store.config, store, b)
        assert not store.edges_from(b)[0]["supersedes_reverse"]
    assert_unlinked(store, sid)


@pytest.mark.parametrize("retry", [False, True])
def test_reweighting_a_v22_import_does_not_erase_its_generated_reverse(store, retry):
    old, current = store.add_node(TITLE), store.add_node(PEER)
    assert graph_transfer.import_records(store, [{
        "id": current, "edges": [{"to": old, "type": "supersedes", "weight": 0.9}],
    }])["edges"] == 2
    store.add_edge(current, old, "supersedes", weight=0.5)
    assert store.suggestion_predecessors() == {old}
    legacy_archive(store)
    store.close()
    if retry:
        interrupt_upgrade(store)
    assert store.suggestion_predecessors() == {old}


@pytest.mark.parametrize("rearchived", [False, True])
def test_previously_restored_v21_archive_recovers_the_declared_direction(store, rearchived):
    old, current = store.add_node(TITLE), store.add_node(PEER)
    store.add_edge(current, old, "supersedes")
    assert archive.archive_nodes(store.config, store, [old]) == 1
    store._log("db_snapshot", details={"reason": "schema-v21-to-v22"})
    assert archive.restore_node(store.config, store, old)
    # v22 restored unmarked archived edges using the column default.
    with store.conn as db:
        db.execute("UPDATE edges SET supersedes_reverse = 0")
    if rearchived:
        assert archive.archive_nodes(store.config, store, [old]) == 1
    legacy_archive(store)
    store.close()
    assert store.suggestion_predecessors() == {old}
    if rearchived:
        assert archive.restore_node(store.config, store, old)
    assert store.edges_from(old)[0]["supersedes_reverse"] == 1
    assert store.suggestion_predecessors() == {old}


def test_v22_restore_does_not_demote_a_declaration_when_its_activity_expires(store):
    a, b = store.add_node(TITLE), store.add_node(PEER)
    store.add_edge(a, b, "supersedes", bidirectional=False)
    with store.conn as db:
        db.execute("UPDATE activity_log SET timestamp = '2000-01-01'")
    store.add_edge(b, a, "supersedes", bidirectional=False)
    assert archive.archive_nodes(store.config, store, [a]) == 1
    assert archive.restore_node(store.config, store, a)
    assert store.prune_activity() > 0
    legacy_archive(store)
    store.close()
    assert store.suggestion_predecessors() == {a, b}


def test_replaying_a_generated_reverse_cannot_erase_a_later_declaration(store):
    old, current, peer = store.add_node(TITLE), store.add_node(TITLE), store.add_node(PEER)
    sid = store.add_suggestion(current, peer, source=CRON, identity_kind="node_id")
    store.add_edge(current, old, "supersedes")
    records = [
        graph_transfer.export_record(store.peek_node(n), store.edges_from(n), {old, current}, public=False)
        for n in (old, current)
    ]
    store.add_edge(old, current, "supersedes", weight=0.2, bidirectional=False)
    assert store.suggestion_predecessors() == {old, current}
    graph_transfer.import_records(store, records, replace=True)
    assert store.suggestion_predecessors() == {old, current}
    assert store.edges_from(old)[0]["weight"] == 0.2
    accept_cli(store, sid)
    assert_unlinked(store, sid)


@pytest.mark.parametrize("version", [21, 22, 23])
def test_restoring_reciprocal_arcs_keeps_the_successor_eligible(store, version):
    old = store.add_node(TITLE)
    current = store.add_node(TITLE)
    peer = store.add_node(PEER)
    store.add_edge(current, old, "supersedes", weight=0.9)
    store.add_edge(current, old, "supersedes", weight=0.5)
    sid = store.add_suggestion(current, peer, source=CRON, identity_kind="node_id")
    assert archive.archive_nodes(store.config, store, [old]) == 1
    if version == 21:
        legacy_arcs(store)
        with closing(sqlite3.connect(archive._current_archive_path(store.config))) as db, db:
            db.execute("UPDATE archived_edges SET edge_row = json_remove(edge_row, '$.supersedes_reverse')")
    elif version == 22:
        legacy_archive(store)
    store.close()
    prune_log(store)
    assert archive.restore_node(store.config, store, old)
    accept_cli(store, sid, success=True)
    assert store.suggestion_predecessors() == {old}
    assert [e["to_id"] for e in store.edges_from(peer)] == [current]
    assert store.edges_from(old)[0]["weight"] == pytest.approx(0.72)


@pytest.mark.parametrize("reject", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_pruning_only_peers_creation_preserves_the_original_pair(store, reject, reverse):
    legacy_titles(store)
    peer_title = TITLE if reject else PEER
    peer = store.add_node(peer_title, node_id="peer")
    original = store.add_node(TITLE, node_id="original")
    names = (peer_title, TITLE) if reverse else (TITLE, peer_title)
    sid = store.add_suggestion(*names, source=CRON)
    if reject:
        store.update_suggestion(sid, "rejected")
    # Unlike edit_node, update_node retains no alias on a title change.
    store.update_node(original, title=TITLE + " revised")
    if not reject:
        newcomer = store.add_node(TITLE, node_id="newcomer")
    prune_peer_creation(store, peer)
    store.close()

    if reject:
        assert daemon._suggest_links(store) == 0
        assert dream.auto_apply_suggestions(store) == 0
        assert not store.edges_from(peer)
    else:
        accept_cli(store, sid)
        assert_unlinked(store, sid)
        assert daemon._suggest_links(store) > 0
        assert store.suggestion_exists(newcomer, peer, identity_kind="node_id")
    assert store.conn.execute(
        "SELECT 1 FROM suggestion_pairs WHERE suggestion_id = ? AND node_a = ? AND node_b = ?",
        (sid, *sorted((original, peer))),
    ).fetchone()


def test_older_peer_does_not_bind_a_v21_proposal_to_an_inactive_twin(store):
    peer = store.add_node(PEER)
    inactive = store.add_node(TITLE, status="archived")
    current = store.add_node(TITLE)
    sid = store.add_suggestion(TITLE, PEER, source=CRON)
    prune_peer_creation(store, peer)
    legacy_arcs(store)
    store.close()
    with pytest.raises(ValueError, match="ambiguous"):
        store.accept_suggestion(sid, current, peer)
    store.delete_node(inactive)
    store.accept_suggestion(sid, current, peer)
    assert [e["to_id"] for e in store.edges_from(peer)] == [current]


@pytest.mark.parametrize("peer_edit", [TITLE.lower(), TITLE + " overview"])
def test_partially_pruned_rejection_keeps_the_peer_named_in_its_edit_history(store, peer_edit):
    legacy_titles(store)
    peer = store.add_node(TITLE)
    original = store.add_node(TITLE)
    rejected = store.add_suggestion(TITLE, TITLE, source=CRON)
    store.update_suggestion(rejected, "rejected")
    store.update_node(original, title=PEER)
    prune_peer_creation(store, peer)
    store.edit_node(peer, title=peer_edit)
    store.close()
    assert [tuple(row) for row in store.conn.execute(
        "SELECT node_a, node_b FROM suggestion_pairs WHERE suggestion_id = ?", (rejected,)
    )] == [tuple(sorted((original, peer)))]
    assert daemon._suggest_links(store) == 0
    assert dream.auto_apply_suggestions(store) == 0


@pytest.mark.parametrize("via_v22", [False, True])
def test_partially_pruned_rejection_retires_an_already_pending_duplicate(store, via_v22):
    legacy_titles(store)
    peer = store.add_node(TITLE)
    original = store.add_node(TITLE)
    rejected = store.add_suggestion(TITLE, TITLE, source=CRON)
    store.update_suggestion(rejected, "rejected")
    store.update_node(original, title=PEER)
    duplicate = store.add_suggestion(PEER, TITLE, source=CRON)
    assert duplicate != rejected
    prune_peer_creation(store, peer)
    if via_v22:
        for version in range(17, 23):
            getattr(store, f"_migrate_v{version}")()
        assert store.pending_suggestion(duplicate)
    store.close()
    assert dict(store.conn.execute("SELECT id, status FROM suggestions")) == {
        rejected: "rejected", duplicate: "stale",
    }
    assert dream.auto_apply_suggestions(store) == 0
    assert daemon._suggest_links(store) == 0
    assert not store.edges_from(peer)


@pytest.mark.parametrize("keep_markers", [False, True])
def test_supersession_between_v16_proposal_commit_and_activity_write(store, monkeypatch, keep_markers):
    # Open the second handle before reproducing the older schema.
    with closing(Store(store.config)) as writer:
        assert writer.get_meta("schema_version") == "23"
        legacy_titles(store)
        old = store.add_node(TITLE)
        peer = store.add_node(PEER)
        with store.conn as db:
            db.execute("UPDATE nodes SET created_at = datetime('now', '-2 days')")
            db.execute("UPDATE activity_log SET timestamp = datetime('now', '-2 days')")
        log = store._log

        def interleave(action, *args, **kwargs):
            if action == "add_suggestion":
                # A real second writer can see the committed row before _log runs.
                assert len(writer.pending_suggestions()) == 1
                with writer.conn as db:
                    db.execute("UPDATE suggestions SET created_at = datetime('now', '-1 day')")
                current = writer.supersede_node(old, TITLE)["id"]
                if not keep_markers:
                    writer.update_node(current, extra={}, prov_activity="import", prov_source="")
                assert archive.archive_nodes(writer.config, writer, [old]) == 1
            log(action, *args, **kwargs)

        monkeypatch.setattr(store, "_log", interleave)
        sid = store.add_suggestion(TITLE, PEER, source=CRON)
    store.close()
    accept_cli(store, sid)
    assert_unlinked(store, sid)
    assert not store.edges_from(peer)


@pytest.mark.parametrize("evidence", ["marker", "provenance", "predecessor"])
def test_pruned_proposal_predating_successor_cannot_change_owners(store, evidence):
    legacy_titles(store)
    old = store.add_node(TITLE)
    peer = store.add_node(PEER)
    sid = store.add_suggestion(TITLE, PEER, source=CRON)
    with store.conn as db:
        db.execute("UPDATE nodes SET created_at = '2000-01-01T00:00:00'")
        db.execute("UPDATE suggestions SET created_at = '2000-01-02 00:00:00'")
    store.update_node(old, title="Original plan")
    current = store.supersede_node(old, TITLE)["id"]
    if evidence == "marker":
        store.update_node(current, prov_activity="import", prov_source="")
    elif evidence == "provenance":
        store.update_node(current, extra={})
    else:
        store.update_node(current, extra={}, prov_activity="import", prov_source="")
    prune_log(store)
    store.close()
    with pytest.raises(ValueError, match="endpoints changed"):
        store.accept_suggestion(sid, current, peer)
    assert_unlinked(store, sid)
    assert daemon._suggest_links(store) == 1
    (fresh,) = store.pending_suggestions()
    assert fresh["id"] != sid and fresh["identity_kind"] == "node_id"
    accept_cli(store, fresh["id"], success=True)


def test_pruned_title_cannot_bind_to_a_node_created_after_the_proposal(store):
    legacy_titles(store)
    original = store.add_node(TITLE)
    peer = store.add_node(PEER)
    sid = store.add_suggestion(TITLE, PEER, source=CRON)
    with store.conn as db:
        db.execute("UPDATE nodes SET created_at = '2000-01-01T00:00:00'")
        db.execute("UPDATE suggestions SET created_at = '2000-01-02 00:00:00'")
    store.update_node(original, title="Earlier plan")
    newcomer = store.add_node(TITLE)
    prune_log(store)
    store.close()
    with pytest.raises(ValueError, match="no longer pending"):
        store.accept_suggestion(sid, newcomer, peer)
    assert store.suggestion_exists(TITLE, PEER, status="stale", identity_kind="title")
    assert not store.edges_from(peer)
    assert daemon._suggest_links(store) == 1
    (fresh,) = store.pending_suggestions()
    assert fresh["id"] != sid and fresh["identity_kind"] == "node_id"
    assert {fresh["concept_a"], fresh["concept_b"]} == {newcomer, peer}
    accept_cli(store, fresh["id"], success=True)


@pytest.mark.parametrize("consumer", ["dream", "mcp"])
@pytest.mark.parametrize("reciprocal", [False, True])
def test_merging_a_predecessor_keeps_the_successor_eligible(store, monkeypatch, consumer, reciprocal):
    old = store.add_node(TITLE)
    duplicate = store.add_node(TITLE)
    current = store.add_node(TITLE)
    peer = store.add_node(PEER)
    store.add_edge(current, old, "supersedes", weight=0.9, bidirectional=reciprocal)
    store.add_edge(current, old, "supersedes", weight=0.5, bidirectional=reciprocal)
    sid = store.add_suggestion(current, peer, source=CRON, identity_kind="node_id")
    if consumer == "dream":
        assert dream.merge_nodes(store, old, duplicate)
    else:
        from kindex import mcp_server

        monkeypatch.setattr(mcp_server, "_store", store)
        monkeypatch.setattr(mcp_server, "_config", store.config)
        assert "Merged" in mcp_server.graph_merge(old, duplicate)
    assert store.suggestion_predecessors() == {old, duplicate}
    assert [e["weight"] for e in store.edges_from(duplicate)] == (
        [pytest.approx(0.72)] if reciprocal else [])
    accept_cli(store, sid, success=True)
    assert [e["to_id"] for e in store.edges_from(peer)] == [current]


@pytest.mark.parametrize("opposite", [False, True])
def test_merging_the_successor_preserves_each_independent_direction(store, opposite):
    old, current, duplicate = [store.add_node(TITLE) for _ in range(3)]
    store.add_edge(current, old, "supersedes", weight=0.8)
    if opposite:
        store.add_edge(old, current, "supersedes", weight=0.3, bidirectional=False)
    assert dream.merge_nodes(store, current, duplicate)
    assert store.suggestion_predecessors() == ({old, current, duplicate} if opposite else {old})
    reverse = next(edge for edge in store.edges_from(old) if edge["to_id"] == duplicate)
    assert reverse["supersedes_reverse"] == int(not opposite)
    assert reverse["weight"] == pytest.approx(0.3 if opposite else 0.64)


def test_failed_manual_link_preserves_callers_pending_edit(store):
    first = store.add_node(TITLE)
    target = store.add_node(PEER)
    other = store.add_node("Separate note", content="before")
    with closing(Store(store.config)) as writer:
        writer.delete_node(target)
        store.conn.execute("UPDATE nodes SET content = 'pending' WHERE id = ?", (other,))
        with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
            store.add_edge(first, target)
        assert store.conn.in_transaction
        assert store.peek_node(other)["content"] == "pending"
        assert writer.peek_node(other)["content"] == "before"
        store.conn.commit()
        assert writer.peek_node(other)["content"] == "pending"
        assert not writer.edges_from(first)


def test_reverse_insert_failure_preserves_the_callers_savepoint(store):
    a, b = store.add_node(TITLE, node_id="a"), store.add_node(PEER, node_id="b")
    store.conn.execute("""
        CREATE TRIGGER stop_reverse BEFORE INSERT ON edges WHEN NEW.from_id = 'b'
        BEGIN SELECT RAISE(ABORT, 'reverse failed'); END
    """)
    store.conn.execute("SAVEPOINT caller")
    store.conn.execute("UPDATE nodes SET weight = 0.2 WHERE id = 'a'")
    with pytest.raises(sqlite3.IntegrityError, match="reverse failed"):
        store.add_edge(a, b)
    assert store.peek_node(a)["weight"] == 0.2
    assert not store.edges_from(a)
    with closing(Store(store.config)) as reader:
        assert reader.peek_node(a)["weight"] == 0.5
        assert not reader.edges_from(a)
    store.conn.execute("ROLLBACK TO caller")
    store.conn.execute("RELEASE caller")
    assert store.peek_node(a)["weight"] == 0.5
    assert not store.edges_from(a)
    assert not store.conn.execute("SELECT 1 FROM activity_log WHERE action = 'add_edge'").fetchone()


def test_successful_manual_link_retains_its_commit_boundary(store):
    a, b = store.add_node(TITLE), store.add_node(PEER)
    store.conn.execute("UPDATE nodes SET weight = 0.2 WHERE id = ?", (a,))
    store.add_edge(a, b, bidirectional=False)
    assert not store.conn.in_transaction
    with closing(Store(store.config)) as reader:
        assert reader.peek_node(a)["weight"] == 0.2
        assert [e["to_id"] for e in reader.edges_from(a)] == [b]
        assert reader.conn.execute("SELECT 1 FROM activity_log WHERE action = 'add_edge'").fetchone()


@pytest.mark.parametrize("before_meta", [False, True])
def test_interrupted_v14_creation_finishes_the_edge_schema(store, before_meta):
    # Earlier creates could stop between any two statements, even after edges.
    script = CREATE_TABLES.split("CREATE TABLE IF NOT EXISTS meta" if before_meta
                                 else "-- Reminders")[0]
    script = script.replace("    supersedes_reverse INTEGER NOT NULL DEFAULT 0,\n", "")
    store.db_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(store.db_path)) as db:
        db.executescript(script)
        assert "supersedes_reverse" not in {r[1] for r in db.execute("PRAGMA table_info(edges)")}
        with db:
            db.execute("INSERT INTO nodes (id, title) VALUES ('kept', 'Existing note')")

    current = store.add_node(TITLE)
    store.add_edge(current, "kept")
    assert [e["to_id"] for e in store.edges_from("kept")] == [current]
    assert store.schema_drift() == {}
    store.add_edge(current, "kept", "supersedes")
    assert store.suggestion_predecessors() == {"kept"}


def test_upgrade_repairs_an_interrupted_create_already_stamped_v22(store):
    first, second = store.add_node(TITLE), store.add_node(PEER)
    legacy_archive(store)
    store.conn.execute("ALTER TABLE edges DROP COLUMN supersedes_reverse")
    store.close()
    store.add_edge(first, second)
    assert store.get_meta("schema_version") == "23"
    assert store.schema_drift() == {}
    assert [e["to_id"] for e in store.edges_from(second)] == [first]
