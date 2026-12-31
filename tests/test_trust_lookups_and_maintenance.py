"""Writes land on the node meant, and maintenance converges.

- verify/invalidate and other mutators resolved a title to whichever
  duplicate SQLite returned, possibly an archived twin.
- cron re-suggested the same pairs every pass once 100 newer suggestions
  existed, and re-suggested pairs the user had rejected.
- The prime showed imported Kinbase evidence with no governance label and
  no open Unknowns.
- A session launched from a repository subdirectory raised missing_hooks.
- The stale reindex took its limit before checking staleness and stalled.
"""

from __future__ import annotations

import datetime
import json
import os
import sqlite3
import subprocess
import sys
import time
from contextlib import closing

import pytest

from kindex.config import Config
from kindex.store import Store


@pytest.fixture
def store(tmp_path):
    graph = Store(Config(data_dir=str(tmp_path / "kindex")))
    yield graph
    graph.close()


TITLE = "Deploy rule: never push to main without tests"


def twins(store):
    first = store.add_node(TITLE, "first", node_id="twin-a")
    second = store.add_node(TITLE, "second", node_id="twin-b")
    return first, second


def _kin(tmp_path, *args, graph="kindex"):
    return subprocess.run(
        [sys.executable, "-m", "kindex.cli", *args, "--data-dir", str(tmp_path / graph)],
        capture_output=True, text=True, timeout=60,
        env=dict(os.environ, HOME=str(tmp_path / "home")),
    )


def _accept_cli(tmp_path, suggestion_id):
    return _kin(tmp_path, "suggest", "--accept", str(suggestion_id))


def test_a_title_naming_two_live_nodes_is_refused_for_writes(store, monkeypatch):
    from kindex import mcp_server
    from kindex.store import AmbiguousTitleError

    twins(store)
    with pytest.raises(AmbiguousTitleError, match="twin-a, twin-b|twin-b, twin-a"):
        store.resolve_node_for_write(TITLE)
    monkeypatch.setattr(mcp_server, "_store", store)
    monkeypatch.setattr(mcp_server, "_config", store.config)
    result = mcp_server.verify(TITLE, "me", "manual-review")
    assert str(result).startswith("Error: title_collision:")
    assert store.get_node("twin-a").get("verified_by") in (None, "")


def test_a_title_prefers_the_live_node_over_an_archived_twin(store):
    twins(store)
    store.update_node("twin-a", status="archived")
    assert store.resolve_node_for_write(TITLE)["id"] == "twin-b"
    assert store.get_node_by_title(TITLE)["id"] == "twin-b"
    # An id still names its node, archived or not.
    assert store.resolve_node_for_write("twin-a")["id"] == "twin-a"


def test_the_cli_refuses_an_ambiguous_title(store, tmp_path):
    import os
    import sys
    twins(store)
    store.close()
    env = dict(os.environ, HOME=str(tmp_path / "home"))
    result = subprocess.run(
        [sys.executable, "-m", "kindex.cli", "edit", TITLE, "--content", "changed",
         "--data-dir", str(tmp_path / "kindex")],
        capture_output=True, text=True, env=env, timeout=60)
    assert result.returncode == 1
    assert "use a node id" in result.stderr


def test_cron_does_not_re_suggest_a_pair_already_raised(store, monkeypatch):
    from kindex import daemon, graph

    pairs = [{"concept_a": f"A{n}", "concept_b": f"B{n}", "reason": "gap"} for n in range(5)]
    monkeypatch.setattr(graph, "suggest_cross_component_links",
                        lambda store, max_suggestions=5: pairs)
    assert daemon._suggest_links(store) == 5
    for n in range(101):
        store.add_suggestion(f"X{n}", f"Y{n}", source="dream")
    store.conn.execute("UPDATE suggestions SET created_at = '2999-01-01' WHERE source = 'dream'")
    store.conn.execute("UPDATE suggestions SET status = 'rejected' WHERE concept_a = 'A0'")
    store.conn.commit()
    assert daemon._suggest_links(store) == 0
    assert daemon._suggest_links(store) == 0
    count = store.conn.execute(
        "SELECT count(*) FROM suggestions WHERE source = 'cron-auto-suggest'").fetchone()[0]
    assert count == 5


def test_cron_names_cross_component_pairs_by_node_id(store):
    """Issue #127: two nodes can share a title; a title-keyed suggestion
    between them could never be accepted, so cron records node ids."""
    from kindex import daemon

    twins(store)
    assert daemon._suggest_links(store) == 1
    row = store.conn.execute(
        "SELECT concept_a, concept_b, identity_kind FROM suggestions "
        "WHERE source = 'cron-auto-suggest'").fetchone()
    assert row["identity_kind"] == "node_id"
    assert {row["concept_a"], row["concept_b"]} == {"twin-a", "twin-b"}
    # The same pair is not raised again on the next pass.
    assert daemon._suggest_links(store) == 0


def test_a_same_titled_cron_suggestion_can_be_accepted(store, tmp_path):
    import os
    import sys
    from kindex import daemon

    twins(store)
    assert daemon._suggest_links(store) == 1
    sid = store.conn.execute(
        "SELECT id FROM suggestions WHERE source = 'cron-auto-suggest'").fetchone()[0]
    store.close()
    env = dict(os.environ, HOME=str(tmp_path / "home"))
    cli = [sys.executable, "-m", "kindex.cli", "suggest"]
    data_dir = ["--data-dir", str(tmp_path / "kindex")]

    listed = subprocess.run(cli + data_dir, capture_output=True, text=True,
                            env=env, timeout=60)
    assert listed.returncode == 0, listed.stderr
    assert f"{TITLE} (twin-a)" in listed.stdout
    assert f"{TITLE} (twin-b)" in listed.stdout

    accepted = subprocess.run(cli + ["--accept", str(sid)] + data_dir,
                              capture_output=True, text=True, env=env, timeout=60)
    assert accepted.returncode == 0, accepted.stderr
    assert "ambiguous" not in accepted.stderr

    from kindex.config import Config
    from kindex.store import Store
    reopened = Store(Config(data_dir=str(tmp_path / "kindex")))
    try:
        edge = reopened.conn.execute(
            "SELECT from_id, to_id FROM edges WHERE "
            "(from_id = 'twin-a' AND to_id = 'twin-b') OR "
            "(from_id = 'twin-b' AND to_id = 'twin-a')").fetchone()
        assert edge is not None
    finally:
        reopened.close()


@pytest.mark.parametrize("endpoint", ["concept_a", "concept_b"])
def test_accept_refuses_endpoint_superseded_after_cron_proposal(store, tmp_path, endpoint):
    from kindex import daemon

    twins(store)
    assert daemon._suggest_links(store) == 1
    (proposal,) = store.pending_suggestions()
    predecessor = proposal[endpoint]
    store.supersede_node(predecessor, TITLE)
    store.close()

    result = _accept_cli(tmp_path, proposal["id"])
    assert result.returncode == 1
    assert f"node {predecessor} is superseded" in result.stderr
    reopened = Store(Config(data_dir=str(tmp_path / "kindex")))
    try:
        assert [s["id"] for s in reopened.pending_suggestions()] == [proposal["id"]]
        assert not reopened.conn.execute(
            "SELECT 1 FROM edges WHERE type = 'relates_to'"
        ).fetchone()
    finally:
        reopened.close()


@pytest.mark.parametrize("retire", [False, True])
def test_cli_refuses_departed_cron_endpoint(store, tmp_path, retire):
    from kindex import daemon

    twins(store)
    assert daemon._suggest_links(store) == 1
    (proposal,) = store.pending_suggestions()
    store.delete_node(proposal["concept_b"])
    if retire:
        assert store.retire_departed_suggestions() == 1

    result = _accept_cli(tmp_path, proposal["id"])
    assert result.returncode == 1, (result.stdout, result.stderr)
    assert "not found" in result.stderr
    assert "Accepted" not in result.stdout
    assert store.pending_suggestions() == ([] if retire else [proposal])
    assert not store.edges_from(proposal["concept_a"])


def test_cli_refuses_ambiguous_cron_titles(store, tmp_path):
    twins(store)
    sid = store.add_suggestion(TITLE, TITLE, source="cron-auto-suggest")
    result = _accept_cli(tmp_path, sid)
    assert result.returncode == 1, (result.stdout, result.stderr)
    assert "ambiguous" in result.stderr
    assert [s["id"] for s in store.pending_suggestions()] == [sid]
    assert not store.edges_from("twin-a")
    assert not store.edges_from("twin-b")


def test_cli_accepts_a_pending_id_beyond_the_first_thousand_rows(store, tmp_path):
    from kindex import daemon

    first, second = twins(store)
    assert daemon._suggest_links(store) == 1
    (proposal,) = store.pending_suggestions()
    with store.conn as conn:
        conn.execute("UPDATE suggestions SET created_at = '2000-01-01 00:00:00' WHERE id = ?",
                     (proposal["id"],))
        conn.executemany(
            "INSERT INTO suggestions (concept_a, concept_b) VALUES (?, ?)",
            [(f"Topic {i}", f"Notes {i}") for i in range(1000)],
        )
    assert proposal["id"] not in {s["id"] for s in store.pending_suggestions(limit=1000)}
    result = _accept_cli(tmp_path, proposal["id"])
    assert result.returncode == 0, result.stderr
    assert store.suggestion_exists(first, second, status="accepted", identity_kind="node_id")
    assert [edge["to_id"] for edge in store.edges_from(first)] == [second]


@pytest.mark.parametrize("endpoint", ["concept_a", "concept_b"])
def test_dream_only_links_successor_on_a_fresh_proposal(store, endpoint):
    from kindex import daemon, dream

    twins(store)
    assert daemon._suggest_links(store) == 1
    (proposal,) = store.pending_suggestions()
    predecessor = proposal[endpoint]
    peer = proposal["concept_b" if endpoint == "concept_a" else "concept_a"]
    successor = store.supersede_node(predecessor, TITLE)["id"]

    assert dream.auto_apply_suggestions(store) == 0
    assert store.pending_suggestions() == [proposal]
    assert not store.edges_from(peer)
    assert daemon._suggest_links(store) == 1
    assert dream.auto_apply_suggestions(store) == 1
    assert store.pending_suggestions() == [proposal]
    assert [edge["to_id"] for edge in store.edges_from(peer)] == [successor]
    assert not store.conn.execute(
        "SELECT 1 FROM edges WHERE type = 'relates_to' AND (from_id = ? OR to_id = ?)",
        (predecessor, predecessor),
    ).fetchone()


@pytest.mark.parametrize("consumer", ["cli", "dream"])
@pytest.mark.parametrize("endpoint", ["concept_a", "concept_b"])
def test_restored_predecessor_cannot_inherit_a_pending_link(store, tmp_path, consumer, endpoint):
    from kindex import archive, daemon, dream, graph

    twins(store)
    assert daemon._suggest_links(store) == 1
    (proposal,) = store.pending_suggestions()
    predecessor = proposal[endpoint]
    successor = store.supersede_node(predecessor, TITLE)["id"]
    assert archive.archive_nodes(store.config, store, [predecessor]) == 1
    assert archive.restore_node(store.config, store, predecessor)
    restored = store.peek_node(predecessor)
    assert restored["status"] == "active"
    assert restored["extra"]["superseded_by"] == successor

    if consumer == "cli":
        result = _accept_cli(tmp_path, proposal["id"])
        assert result.returncode == 1, (result.stdout, result.stderr)
        assert f"node {predecessor} is superseded" in result.stderr
    else:
        assert dream.auto_apply_suggestions(store) == 0
    assert store.pending_suggestions() == [proposal]
    assert not store.conn.execute("SELECT 1 FROM edges WHERE type = 'relates_to'").fetchone()
    (fresh,) = graph.suggest_cross_component_links(store)
    assert successor in (fresh["id_a"], fresh["id_b"])
    assert predecessor not in (fresh["id_a"], fresh["id_b"])


def _replace_active_endpoint(store, predecessor, evidence):
    """Leave only the successor's evidence of the replacement in the graph."""
    from kindex import archive, graph_transfer

    if evidence == "directed_supersedes_edge":
        successor = store.add_node(TITLE)
        store.add_edge(successor, predecessor, "supersedes", bidirectional=False)
    else:
        snapshot = graph_transfer.export_record(
            store.peek_node(predecessor), [], {predecessor}, public=False,
        )
        successor = store.supersede_node(predecessor, TITLE)["id"]
        assert archive.archive_nodes(store.config, store, [predecessor]) == 1
        assert graph_transfer.import_records(store, [snapshot])["created"] == 1
        assert not store.edges_to(predecessor)
        assert store.peek_node(successor)["extra"]["supersedes"] == predecessor
    node = store.peek_node(predecessor)
    assert node["status"] == "active" and "superseded_by" not in node["extra"]
    return successor


@pytest.mark.parametrize("evidence", ["directed_supersedes_edge", "pre_supersession_snapshot"])
@pytest.mark.parametrize("endpoint", ["concept_a", "concept_b"])
@pytest.mark.parametrize("consumer", ["cli", "dream", "store"])
def test_successor_evidence_blocks_pending_link(store, tmp_path, evidence, endpoint, consumer):
    from kindex import daemon, dream

    twins(store)
    assert daemon._suggest_links(store) == 1
    (proposal,) = store.pending_suggestions()
    predecessor = proposal[endpoint]
    _replace_active_endpoint(store, predecessor, evidence)

    if consumer == "cli":
        result = _accept_cli(tmp_path, proposal["id"])
        assert result.returncode == 1, (result.stdout, result.stderr)
        assert f"node {predecessor} is superseded" in result.stderr
    elif consumer == "dream":
        assert dream.auto_apply_suggestions(store) == 0
    else:
        with pytest.raises(ValueError, match=f"node {predecessor} is superseded"):
            store.update_suggestion(proposal["id"], "accepted")
    assert not store.conn.in_transaction
    assert store.pending_suggestions() == [proposal]
    assert not store.conn.execute("SELECT 1 FROM edges WHERE type = 'relates_to'").fetchone()


@pytest.mark.parametrize("evidence", ["directed_supersedes_edge", "pre_supersession_snapshot"])
def test_fresh_cron_link_to_successor(store, evidence):
    from kindex import daemon, dream, graph

    predecessor, peer = twins(store)
    successor = _replace_active_endpoint(store, predecessor, evidence)
    store.update_node(predecessor, weight=1.0)
    store.update_node(successor, weight=0.2)
    assert set(graph.build_nx_from_store(store, active_only=True, limit=2)) == {successor, peer}
    (fresh,) = graph.suggest_cross_component_links(store)
    assert {fresh["id_a"], fresh["id_b"]} == {successor, peer}
    assert daemon._suggest_links(store) == 1
    assert dream.auto_apply_suggestions(store) == 1
    assert [e["to_id"] for e in store.edges_from(peer)] == [successor]
    assert store.suggestion_exists(successor, peer, status="accepted", identity_kind="node_id")


def test_reciprocal_supersedes_arc_does_not_disqualify_the_successor(store):
    from kindex import daemon, dream

    predecessor, peer = twins(store)
    successor = store.add_node(TITLE)
    store.add_edge(successor, predecessor, "supersedes")
    assert daemon._suggest_links(store) == 1
    assert dream.auto_apply_suggestions(store) == 1
    assert [edge["to_id"] for edge in store.edges_from(peer)] == [successor]


def _import_active_snapshot(tmp_path, destination):
    from kindex.graph_transfer import import_records

    result = _kin(tmp_path, "export", "--active-only", "--audience", "private",
                  "--format", "json", graph="source")
    assert result.returncode == 0, result.stderr
    return import_records(destination, json.loads(result.stdout))


@pytest.mark.parametrize("evidence", ["reweighted", "active_only_import"])
@pytest.mark.parametrize("endpoint", ["concept_a", "concept_b"])
@pytest.mark.parametrize("consumer", ["cli", "dream", "store", "ranking"])
def test_supersession_direction_survives_reweighting_and_active_only_import(
    store, tmp_path, evidence, endpoint, consumer,
):
    from kindex import daemon, dream, graph

    if evidence == "active_only_import":
        with closing(Store(Config(data_dir=str(tmp_path / "source")))) as source:
            twins(source)
        assert _import_active_snapshot(tmp_path, store)["created"] == 2
    else:
        twins(store)
    assert daemon._suggest_links(store) == 1
    (proposal,) = store.pending_suggestions()
    old = proposal[endpoint]
    peer = proposal["concept_b" if endpoint == "concept_a" else "concept_a"]
    if evidence == "active_only_import":
        with closing(Store(Config(data_dir=str(tmp_path / "source")))) as source:
            successor = source.supersede_node(old, TITLE)["id"]
        assert _import_active_snapshot(tmp_path, store)["created"] == 1
        record = store.peek_node(successor)
        assert record["prov_activity"] == "supersede" and record["prov_source"] == old
        assert "supersedes" not in record["extra"] and not store.edges_to(old)
    else:
        successor = store.add_node(TITLE, node_id="replacement")
        for weight in ("0.9", "0.5"):
            result = _kin(tmp_path, "link", successor, old, "supersedes", "--weight", weight)
            assert result.returncode == 0, result.stderr
    assert store.peek_node(old)["status"] == "active"
    if consumer == "cli":
        result = _accept_cli(tmp_path, proposal["id"])
        assert result.returncode == 1, (result.stdout, result.stderr)
        assert f"node {old} is superseded" in result.stderr
    elif consumer == "dream":
        assert dream.auto_apply_suggestions(store) == 0
    elif consumer == "store":
        with pytest.raises(ValueError, match=f"node {old} is superseded"):
            store.update_suggestion(proposal["id"], "accepted")
    else:
        store.update_node(old, weight=1.0)
        store.update_node(successor, weight=0.1)
        assert set(graph.build_nx_from_store(store, active_only=True, limit=2)) == {peer, successor}
        (fresh,) = graph.suggest_cross_component_links(store, max_suggestions=1)
        assert {fresh["id_a"], fresh["id_b"]} == {peer, successor}
        assert daemon._suggest_links(store) == 1
        assert dream.auto_apply_suggestions(store) == 1
        assert [e["to_id"] for e in store.edges_from(peer)] == [successor]
    assert store.pending_suggestions() == [proposal]
    assert not store.conn.execute(
        "SELECT 1 FROM edges WHERE type = 'relates_to' AND (from_id = ? OR to_id = ?)", (old, old)
    ).fetchone()


def test_provenance_source_alone_does_not_supersede_an_endpoint(store):
    from kindex import daemon, dream

    first, second = twins(store)
    store.add_node("Unrelated reference", prov_activity="import", prov_source=first)
    assert store.suggestion_predecessors() == set()
    assert daemon._suggest_links(store) == 1
    assert dream.auto_apply_suggestions(store) == 1
    assert [e["to_id"] for e in store.edges_from(first)] == [second]


def test_reweighted_supersession_survives_graph_transfer_and_replay(store, tmp_path):
    from kindex import graph_transfer

    old, peer = twins(store)
    successor = store.add_node(TITLE)
    store.add_edge(successor, old, "supersedes", weight=0.9)
    store.add_edge(successor, old, "supersedes", weight=0.5)
    result = _kin(tmp_path, "export", "--audience", "private", "--format", "json")
    assert result.returncode == 0, result.stderr
    records = json.loads(result.stdout)
    with closing(Store(Config(data_dir=str(tmp_path / "dest")))) as dest:
        assert graph_transfer.import_records(dest, records)["edges"] == 2
        assert graph_transfer.import_records(dest, records[::-1])["edges"] == 0
        assert dest.suggestion_predecessors() == {old}
        assert dest.suggestion_predecessors((successor, peer)) == set()
        for endpoint in (successor, old):
            assert dest.edges_from(endpoint)[0]["weight"] == store.edges_from(endpoint)[0]["weight"]
    active = _kin(tmp_path, "export", "--active-only", "--audience", "private",
                  "--format", "json", graph="dest")
    assert active.returncode == 0, active.stderr
    assert {node["id"] for node in json.loads(active.stdout)} == {successor, peer}


def test_legacy_import_marks_only_implied_supersedes_arcs_as_reverse(store):
    from kindex.graph_transfer import import_records

    old, new = twins(store)
    records = [{"id": new, "edges": [{"to": old, "type": "supersedes"}]}]
    assert import_records(store, records)["edges"] == 2
    assert store.suggestion_predecessors() == {old}
    # An explicit declaration in the other direction is competing evidence.
    store.add_edge(old, new, "supersedes", weight=0.1, bidirectional=False)
    assert store.suggestion_predecessors() == {new, old}


@pytest.mark.parametrize("reverse", [True, "true", 1])
def test_import_cannot_hide_a_declared_supersession_with_an_unpaired_reverse(store, reverse):
    from kindex.graph_transfer import import_records

    old, new = twins(store)
    edge = {"to": old, "type": "supersedes", "bidirectional": False, "supersedes_reverse": reverse}
    with pytest.raises(ValueError, match="supersedes_reverse"):
        import_records(store, [{"id": new, "edges": [edge]}])
    assert not store.edges_from(old) and not store.edges_from(new)


def test_directed_supersedes_edge_added_after_dream_scoring(store, monkeypatch):
    from kindex import daemon, dream

    twins(store)
    assert daemon._suggest_links(store) == 1
    (proposal,) = store.pending_suggestions()
    accept = store.accept_suggestion

    def replace_before_acceptance(sid, left, right, *, auto_apply):
        writer = Store(store.config)
        try:
            current = writer.add_node(TITLE)
            writer.add_edge(current, right, "supersedes", bidirectional=False)
        finally:
            writer.close()
        return accept(sid, left, right, auto_apply=auto_apply)

    monkeypatch.setattr(store, "accept_suggestion", replace_before_acceptance)
    with pytest.raises(ValueError, match=f"node {proposal['concept_b']} is superseded"):
        dream.auto_apply_suggestions(store)
    assert not store.conn.in_transaction
    assert store.pending_suggestions() == [proposal]
    assert not store.conn.execute("SELECT 1 FROM edges WHERE type = 'relates_to'").fetchone()


@pytest.mark.parametrize("change", ["withdraw", "expire", "defer"])
def test_link_requires_both_endpoints_to_still_be_in_force(store, tmp_path, change):
    from kindex import daemon, dream, graph

    first, second = twins(store)
    assert daemon._suggest_links(store) == 1
    (proposal,) = store.pending_suggestions()
    if change == "withdraw":
        store.invalidate_node(first, invalidated_by="tester", disposition_code="withdrawn")
    elif change == "expire":
        store.edit_node(first, expires="2000-01-01")
    else:
        store.verify_node(first, verified_by="tester", prov_method="manual-review",
                          valid_at="2999-01-01T00:00:00Z")
    assert store.peek_node(first)["status"] == "active"
    assert not graph.suggest_cross_component_links(store)
    assert dream.auto_apply_suggestions(store) == 0
    result = _accept_cli(tmp_path, proposal["id"])
    assert result.returncode == 1 and f"node {first} is not current" in result.stderr
    assert store.pending_suggestions() == [proposal]
    assert not store.edges_from(first) and not store.edges_from(second)


@pytest.mark.parametrize("endpoint", [0, 1])
def test_status_only_acceptance_rechecks_legacy_identity_after_reopen(store, endpoint):
    titles = ("Ledger schedule", "Ledger schedule notes")
    ids = [store.add_node(title) for title in titles]
    sid = store.add_suggestion(*titles, source="cron-auto-suggest")
    store.supersede_node(ids[endpoint], titles[endpoint])
    store.close()

    # A fresh client has no preceding resolve_suggestion_node calls.
    reopened = Store(store.config)
    try:
        with pytest.raises(ValueError, match="endpoints changed"):
            reopened.update_suggestion(sid, "accepted")
        assert not reopened.conn.in_transaction
        assert [s["id"] for s in reopened.pending_suggestions()] == [sid]
        assert not reopened.conn.execute(
            "SELECT 1 FROM edges WHERE type = 'relates_to'"
        ).fetchone()
    finally:
        reopened.close()


def test_accept_rechecks_first_endpoint_after_concurrent_supersession(store):
    from kindex import daemon

    twins(store)
    assert daemon._suggest_links(store) == 1
    (proposal,) = store.pending_suggestions()
    kind = proposal["identity_kind"]
    first = store.resolve_suggestion_node(proposal["concept_a"], kind)
    writer = Store(store.config)
    try:
        writer.supersede_node(first["id"], TITLE)
    finally:
        writer.close()
    second = store.resolve_suggestion_node(proposal["concept_b"], kind)
    assert first["status"] == second["status"] == "active"

    with pytest.raises(ValueError, match=f"node {first['id']} is superseded"):
        store.accept_suggestion(proposal["id"], first["id"], second["id"])
    assert not store.conn.in_transaction
    assert [s["id"] for s in store.pending_suggestions()] == [proposal["id"]]
    assert not store.conn.execute(
        "SELECT 1 FROM edges WHERE type = 'relates_to'"
    ).fetchone()


@pytest.mark.parametrize("identity", ["title", "node_id"])
def test_accept_binds_ids_to_pending_pair(store, identity):
    first = store.add_node("Alpha", node_id="a")
    second = store.add_node("Beta", node_id="b")
    pair = ("Alpha", "Beta") if identity == "title" else (first, second)
    store.add_suggestion(*pair, source="cron-auto-suggest", identity_kind=identity)
    (proposal,) = store.pending_suggestions()
    left, right = [store.resolve_suggestion_node(value, identity)["id"] for value in pair]
    writer = Store(store.config)
    try:
        if identity == "title":
            writer.update_node(second, title="Former Beta")
            replacement = writer.add_node("Beta", node_id="new-b")
            assert writer.resolve_suggestion_node("Beta", "title")["id"] == replacement
        else:
            writer.supersede_node(second, "Updated Beta")
            right = writer.add_node("Gamma", node_id="c")
    finally:
        writer.close()

    with pytest.raises(ValueError, match="endpoints changed"):
        store.accept_suggestion(proposal["id"], left, right)
    assert not store.conn.in_transaction
    assert store.pending_suggestions() == [proposal]
    assert not store.conn.execute("SELECT 1 FROM edges WHERE type = 'relates_to'").fetchone()


def test_cron_rechecks_endpoint_at_insertion(store, monkeypatch):
    from kindex import daemon

    twins(store)
    insert = store.add_suggestion
    writer = Store(store.config)

    def supersede_then_insert(**kwargs):
        writer.supersede_node(kwargs["concept_b"], TITLE)
        return insert(**kwargs)

    monkeypatch.setattr(store, "add_suggestion", supersede_then_insert)
    try:
        assert daemon._suggest_links(store) == 0
    finally:
        writer.close()
    assert store.conn.execute(
        "SELECT count(*) FROM nodes WHERE status = 'superseded'"
    ).fetchone()[0] == 1
    assert not store.pending_suggestions()
    assert not store.conn.in_transaction


@pytest.mark.parametrize("existing_edge", [False, True])
def test_dream_refuses_supersession_between_lookups(store, monkeypatch, existing_edge):
    from kindex import daemon, dream

    twins(store)
    assert daemon._suggest_links(store) == 1
    (proposal,) = store.pending_suggestions()
    first, second = proposal["concept_a"], proposal["concept_b"]
    if existing_edge:
        store.add_edge(first, second, edge_type="depends_on")
    resolve = store.resolve_suggestion_node
    writer = Store(store.config)

    def resolve_then_supersede(value, kind):
        node = resolve(value, kind)
        if value == first:
            writer.supersede_node(first, TITLE)
        return node

    monkeypatch.setattr(store, "resolve_suggestion_node", resolve_then_supersede)
    try:
        with pytest.raises(ValueError, match=f"node {first} is superseded"):
            dream.auto_apply_suggestions(store)
    finally:
        writer.close()
    assert not store.conn.in_transaction
    assert store.pending_suggestions() == [proposal]
    assert not store.conn.execute(
        "SELECT 1 FROM edges WHERE type = 'relates_to'"
    ).fetchone()


@pytest.mark.parametrize("resolve_first", [False, True])
def test_manual_edge_with_dream_provenance_commits_immediately(store, resolve_first):
    first, second = twins(store)
    if resolve_first:
        from kindex import daemon

        assert daemon._suggest_links(store) == 1
        (proposal,) = store.pending_suggestions()
        first, second = [
            store.resolve_suggestion_node(proposal[key], proposal["identity_kind"])["id"]
            for key in ("concept_a", "concept_b")
        ]
    store.add_edge(first, second, weight=0.4, provenance="dream-cycle auto-apply")
    assert not store.conn.in_transaction
    assert [edge["to_id"] for edge in store.edges_from(first)] == [second]
    store.close()
    reopened = Store(store.config)
    try:
        assert [edge["to_id"] for edge in reopened.edges_from(first)] == [second]
        if resolve_first:
            assert reopened.pending_suggestions() == [proposal]
    finally:
        reopened.close()


@pytest.mark.parametrize("identity", ["node_id", "title"])
@pytest.mark.parametrize("failure", ["supersede", "existing_edge", "status_write"])
def test_dream_commits_edge_only_with_acceptance(store, monkeypatch, identity, failure):
    import sqlite3

    from kindex import daemon, dream

    if identity == "node_id":
        twins(store)
        assert daemon._suggest_links(store) == 1
    else:
        store.add_node(TITLE, node_id="twin-a")
        store.add_node(TITLE + " today", node_id="twin-b")
        store.add_suggestion(TITLE, TITLE + " today", source="cron-auto-suggest")
    (proposal,) = store.pending_suggestions()
    assert proposal["identity_kind"] == identity
    writer = Store(store.config)
    accept = store.accept_suggestion

    def supersede_before_acceptance(suggestion_id, from_id, to_id, *, auto_apply):
        assert writer.pending_suggestions() == [proposal]
        assert auto_apply is True
        assert {from_id, to_id} == {"twin-a", "twin-b"}
        writer.supersede_node("twin-a", TITLE)
        return accept(suggestion_id, from_id, to_id, auto_apply=auto_apply)

    try:
        if failure == "existing_edge":
            store.add_edge("twin-a", "twin-b", edge_type="depends_on")
        if failure != "status_write":
            monkeypatch.setattr(store, "accept_suggestion", supersede_before_acceptance)
            with pytest.raises(ValueError, match="node twin-a is superseded"):
                dream.auto_apply_suggestions(store)
        else:
            store.conn.execute("""
                CREATE TEMP TRIGGER refuse_dream BEFORE UPDATE OF status ON suggestions
                WHEN NEW.status = 'accepted'
                BEGIN SELECT RAISE(ABORT, 'status write failed'); END
            """)
            with pytest.raises(sqlite3.IntegrityError, match="status write failed"):
                dream.auto_apply_suggestions(store)
        assert not store.conn.in_transaction
        assert writer.pending_suggestions() == [proposal]
        assert not writer.conn.execute(
            "SELECT 1 FROM edges WHERE type = 'relates_to'"
        ).fetchone()
    finally:
        writer.close()


@pytest.mark.parametrize("reverse", [False, True])
def test_dream_acceptance_preserves_an_existing_one_way_link(store, reverse):
    from kindex import daemon, dream

    twins(store)
    assert daemon._suggest_links(store) == 1
    (proposal,) = store.pending_suggestions()
    pair = (proposal["concept_a"], proposal["concept_b"])
    first, second = pair[::-1] if reverse else pair
    store.add_edge(first, second, edge_type="depends_on", weight=0.9,
                   provenance="manual review", bidirectional=False)
    before = store.edges_from(first)
    assert dream.auto_apply_suggestions(store) == 1
    assert store.suggestion_exists(*pair, status="accepted", identity_kind="node_id")
    assert store.edges_from(first) == before
    assert not store.edges_from(second)


def test_accept_rolls_back_both_edges_if_status_write_fails(store):
    import sqlite3

    from kindex import daemon

    twins(store)
    assert daemon._suggest_links(store) == 1
    (proposal,) = store.pending_suggestions()
    store.conn.execute("""
        CREATE TEMP TRIGGER refuse_accept BEFORE UPDATE OF status ON suggestions
        WHEN NEW.status = 'accepted'
        BEGIN SELECT RAISE(ABORT, 'status write failed'); END
    """)
    with pytest.raises(sqlite3.IntegrityError, match="status write failed"):
        store.accept_suggestion(proposal["id"], proposal["concept_a"], proposal["concept_b"])
    assert not store.conn.in_transaction
    assert [s["id"] for s in store.pending_suggestions()] == [proposal["id"]]
    assert not store.conn.execute(
        "SELECT 1 FROM edges WHERE type = 'relates_to'"
    ).fetchone()


def test_cron_reports_a_failed_suggestion_pass(store, monkeypatch):
    from kindex import daemon, graph

    def locked(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(graph, "suggest_cross_component_links", locked)
    monkeypatch.setattr("kindex.config.record_degraded", lambda *args, **kwargs: None)
    results = daemon.cron_run(store.config, store)
    assert results["link_suggestions"] == 0
    assert "database is locked" in results["errors"]["suggestions"]


@pytest.mark.parametrize("operation", [
    "cron", "propose", "dream", "accept", "status", "reject", "retire_title", "retire_departed",
])
def test_suggestion_transaction_does_not_discard_unrelated_edits(store, operation):
    from kindex import daemon, dream

    ids = twins(store)
    if operation == "retire_title":
        store.add_suggestion(TITLE, TITLE, source="cron-auto-suggest")
    elif operation not in ("cron", "propose"):
        assert daemon._suggest_links(store) == 1
        (proposal,) = store.pending_suggestions()
        if operation == "retire_departed":
            store.delete_node(ids[0])
    before = store.pending_suggestions()
    other = store.add_node("Unrelated reference", content="before")
    with closing(sqlite3.connect(store.db_path)) as reader:
        sql = "SELECT content FROM nodes WHERE id = ?"
        store.conn.execute("UPDATE nodes SET content = 'pending' WHERE id = ?", (other,))
        with pytest.raises(sqlite3.OperationalError, match="within a transaction"):
            if operation == "cron":
                daemon._suggest_links(store)
            elif operation == "propose":
                store.add_suggestion(*ids, source="cron-auto-suggest", identity_kind="node_id",
                                     scanned_titles=(TITLE, TITLE))
            elif operation == "dream":
                dream.auto_apply_suggestions(store)
            elif operation == "accept":
                store.accept_suggestion(proposal["id"], proposal["concept_a"], proposal["concept_b"])
            elif operation == "retire_title":
                store.retire_unresolvable_title_suggestions(TITLE, TITLE, source="cron-auto-suggest")
            elif operation == "retire_departed":
                store.retire_departed_suggestions()
            else:
                store.update_suggestion(proposal["id"], "accepted" if operation == "status" else "rejected")
        assert store.conn.in_transaction
        assert store.conn.execute(sql, (other,)).fetchone()[0] == "pending"
        assert reader.execute(sql, (other,)).fetchone() == ("before",)
        store.conn.commit()
        assert reader.execute(sql, (other,)).fetchone() == ("pending",)
    assert store.pending_suggestions() == before
    assert not store.conn.execute("SELECT 1 FROM edges").fetchone()


def test_rejection_and_retiring_its_duplicate_commit_together(store):
    from kindex import daemon

    twins(store)
    assert daemon._suggest_links(store) == 1
    (proposal,) = store.pending_suggestions()
    duplicate = store.add_suggestion(TITLE, TITLE, source="cron-auto-suggest")
    before = store.pending_suggestions()
    assert {s["id"] for s in before} == {proposal["id"], duplicate}
    store.conn.execute("""
        CREATE TEMP TRIGGER interrupt_retirement BEFORE UPDATE OF status ON suggestions
        WHEN NEW.status = 'stale'
        BEGIN SELECT RAISE(ABORT, 'retirement interrupted'); END
    """)
    with pytest.raises(sqlite3.IntegrityError, match="retirement interrupted"):
        store.update_suggestion(proposal["id"], "rejected")
    assert not store.conn.in_transaction
    assert store.pending_suggestions() == before
    store.conn.execute("DROP TRIGGER interrupt_retirement")
    store.update_suggestion(proposal["id"], "rejected")
    assert dict(store.conn.execute("SELECT id, status FROM suggestions")) == {
        proposal["id"]: "rejected", duplicate: "stale",
    }


@pytest.mark.parametrize("endpoint", ["concept_a", "concept_b"])
def test_rejecting_retired_id_does_not_report_success_for_a_replacement(store, tmp_path, endpoint):
    from kindex import archive, daemon, dream

    twins(store)
    assert daemon._suggest_links(store) == 1
    (original,) = store.pending_suggestions()
    departing = original[endpoint]
    assert archive.archive_nodes(store.config, store, [departing]) == 1
    assert store.retire_departed_suggestions() == 1
    assert archive.restore_node(store.config, store, departing)
    assert daemon._suggest_links(store) == 1
    (replacement,) = store.pending_suggestions()
    assert replacement["id"] != original["id"]
    rejected = _kin(tmp_path, "suggest", "--reject", str(original["id"]))
    assert rejected.returncode == 1, (rejected.stdout, rejected.stderr)
    assert "List suggestions again" in rejected.stderr
    assert store.pending_suggestions() == [replacement]
    assert store.suggestion_exists("twin-a", "twin-b", status="stale", identity_kind="node_id")
    current = _kin(tmp_path, "suggest", "--reject", str(replacement["id"]))
    assert current.returncode == 0, current.stderr
    assert daemon._suggest_links(store) == dream.auto_apply_suggestions(store) == 0
    assert not store.edges_from(departing)


def test_cron_does_not_re_raise_a_pair_answered_by_title(store):
    """A pair suggested before cron kept node ids is keyed by its titles;
    rejecting it there still answers it."""
    from kindex import daemon

    store.add_node("Billing ledger design", node_id="node-a")
    store.add_node("Billing ledger rollout", node_id="node-b")
    legacy = store.add_suggestion("Billing ledger design", "Billing ledger rollout",
                                  source="cron-auto-suggest")
    store.update_suggestion(legacy, "rejected")
    assert daemon._suggest_links(store) == 0
    count = store.conn.execute(
        "SELECT count(*) FROM suggestions WHERE source = 'cron-auto-suggest'").fetchone()[0]
    assert count == 1


def test_a_stuck_pending_title_row_is_replaced_by_a_node_id_row(store):
    """A pending title row between same-titled nodes, written before #127,
    can never be accepted; cron retires it and raises the pair by id."""
    from kindex import daemon

    twins(store)
    stuck = store.add_suggestion(TITLE, TITLE, source="cron-auto-suggest")
    assert daemon._suggest_links(store) == 1
    status = store.conn.execute(
        "SELECT status FROM suggestions WHERE id = ?", (stuck,)).fetchone()[0]
    assert status == "stale"
    pending = [s for s in store.pending_suggestions() if s["source"] == "cron-auto-suggest"]
    assert len(pending) == 1
    assert pending[0]["identity_kind"] == "node_id"
    assert {pending[0]["concept_a"], pending[0]["concept_b"]} == {"twin-a", "twin-b"}


@pytest.mark.parametrize("reject_first", [True, False])
def test_cli_rejection_during_legacy_replacement(store, tmp_path, monkeypatch, reject_first):
    import os
    import sys

    from kindex import daemon, dream

    twins(store)
    legacy = store.add_suggestion(TITLE, TITLE, source="cron-auto-suggest")
    insert = store.add_suggestion
    results = []

    def reject():
        results.append(subprocess.run(
            [sys.executable, "-m", "kindex.cli", "suggest", "--reject", str(legacy),
             "--data-dir", str(tmp_path / "kindex")],
            capture_output=True, text=True, timeout=60,
            env=dict(os.environ, HOME=str(tmp_path / "home")),
        ))

    def replace(**kwargs):
        if reject_first:
            reject()
        return insert(**kwargs)

    monkeypatch.setattr(store, "add_suggestion", replace)
    count = daemon._suggest_links(store)
    if not reject_first:
        reject()
    (result,) = results
    status = store.conn.execute(
        "SELECT status FROM suggestions WHERE id = ?", (legacy,)
    ).fetchone()[0]
    if reject_first:
        assert result.returncode == 0, result.stderr
        assert status == "rejected"
        assert count == 0
        assert store.pending_suggestions() == []
        assert daemon._suggest_links(store) == 0
        assert dream.auto_apply_suggestions(store) == 0
        assert not store.conn.execute("SELECT 1 FROM edges WHERE type = 'relates_to'").fetchone()
    else:
        assert count == 1
        assert result.returncode == 1
        assert "Cannot reject" in result.stderr
        assert status == "stale"
        (replacement,) = store.pending_suggestions()
        assert replacement["identity_kind"] == "node_id"


@pytest.mark.parametrize("endpoint", ["concept_a", "concept_b"])
@pytest.mark.parametrize("rename_before", [None, TITLE.upper(), TITLE + " v2"])
def test_cli_rejection_after_replacement_and_rename(store, tmp_path, endpoint, rename_before):
    import os
    import sys

    from kindex import daemon, dream

    first, second = twins(store)
    legacy = store.add_suggestion(TITLE, TITLE, source="cron-auto-suggest")
    if rename_before:
        store.update_node(first if endpoint == "concept_a" else second, title=rename_before)
    assert daemon._suggest_links(store) == 1
    (replacement,) = store.pending_suggestions()
    assert replacement["identity_kind"] == "node_id"
    if not rename_before:
        store.update_node(replacement[endpoint], title=TITLE + " v2")

    def reject(sid):
        return subprocess.run(
            [sys.executable, "-m", "kindex.cli", "suggest", "--reject", str(sid),
             "--data-dir", str(tmp_path / "kindex")],
            capture_output=True, text=True, timeout=60,
            env=dict(os.environ, HOME=str(tmp_path / "home")),
        )

    outdated = reject(legacy)
    assert outdated.returncode == 1, outdated.stdout
    assert "List suggestions again" in outdated.stderr
    assert store.pending_suggestions() == [replacement]
    current = reject(replacement["id"])
    assert current.returncode == 0, current.stderr
    assert store.pending_suggestions() == []
    assert dream.auto_apply_suggestions(store) == 0
    assert not store.conn.execute("SELECT 1 FROM edges WHERE type = 'relates_to'").fetchone()


@pytest.mark.parametrize("new_title", [TITLE.upper(), TITLE + " v2"])
def test_rejection_before_rename_survives_reopen(store, new_title):
    from kindex import daemon, dream

    first, _ = twins(store)
    legacy = store.add_suggestion(TITLE, TITLE, source="cron-auto-suggest")
    store.update_suggestion(legacy, "rejected")
    store.update_node(first, title=new_title)
    store.close()
    reopened = Store(store.config)
    try:
        assert daemon._suggest_links(reopened) == 0
        assert dream.auto_apply_suggestions(reopened) == 0
        assert not reopened.conn.execute("SELECT 1 FROM edges WHERE type = 'relates_to'").fetchone()
    finally:
        reopened.close()


def test_renamed_twins_never_auto_link_to_self(store):
    from kindex import daemon, dream

    first, second = twins(store)
    store.add_suggestion(TITLE, TITLE, source="cron-auto-suggest")
    store.update_node(first, title=TITLE + " v2")
    assert daemon._suggest_links(store) == 1
    assert dream.auto_apply_suggestions(store) == 1
    assert [e["to_id"] for e in store.edges_from(first)] == [second]
    assert [e["to_id"] for e in store.edges_from(second)] == [first]


def test_dream_refuses_legacy_self_link_before_cron(store):
    from kindex import dream

    first, _ = twins(store)
    store.add_suggestion(TITLE, TITLE, source="cron-auto-suggest")
    store.update_node(first, title=TITLE + " v2")
    with pytest.raises(ValueError, match="self-link"):
        dream.auto_apply_suggestions(store)
    assert not store.conn.execute("SELECT 1 FROM edges WHERE type = 'relates_to'").fetchone()


def _restore_v16_suggestion_schema(store):
    store.conn.executescript("""
        DROP TRIGGER bind_cron_ids;
        DROP TRIGGER reject_cron_pair;
        DROP INDEX idx_nodes_supersedes;
        DROP TRIGGER bind_suggestion_pairs;
        DROP TABLE suggestion_pairs;
        DROP INDEX idx_suggestions_title_pair;
        UPDATE meta SET value = '16' WHERE key = 'schema_version';
    """)


def _upgrade_through_v20(store):
    store._migrate_v17()
    store._migrate_v18()
    store._migrate_v19()
    store._migrate_v20()


def _restore_v21_schema(store):
    """Retain the v21 title pairs, audit trail and independent arc weights."""
    store.conn.executescript("""
        DROP TRIGGER bind_cron_ids;
        DROP TRIGGER reject_cron_pair;
        DROP INDEX idx_nodes_supersession_source;
        ALTER TABLE edges DROP COLUMN supersedes_reverse;
        DELETE FROM suggestion_pairs WHERE suggestion_id IN (
            SELECT id FROM suggestions WHERE identity_kind = 'node_id'
        );
        UPDATE meta SET value = '21' WHERE key = 'schema_version';
    """)


@pytest.mark.parametrize("opposite_declared", [False, True])
def test_v21_recovers_declared_direction_independently_of_weights(store, opposite_declared):
    from kindex import daemon, dream

    old, peer = twins(store)
    assert daemon._suggest_links(store) == 1
    (proposal,) = store.pending_suggestions()
    new = store.add_node(TITLE)
    store.add_edge(new, old, "supersedes", weight=0.9)
    store.add_edge(new, old, "supersedes", weight=0.5)
    if opposite_declared:
        store.add_edge(old, new, "supersedes", weight=0.1, bidirectional=False)
    _restore_v21_schema(store)
    store.close()

    with closing(Store(store.config)) as upgraded:
        assert upgraded.get_meta("schema_version") == "22"
        # The next maintenance pass can prune the audit log.
        upgraded.conn.execute("UPDATE activity_log SET timestamp = '2000-01-01'")
        upgraded.conn.commit()
        assert upgraded.prune_activity() > 0
        assert upgraded.suggestion_predecessors() == ({old, new} if opposite_declared else {old})
        assert dream.auto_apply_suggestions(upgraded) == 0
        assert upgraded.pending_suggestions() == [proposal]
        assert not upgraded.edges_from(peer)
        if not opposite_declared:
            assert daemon._suggest_links(upgraded) == 1
            assert dream.auto_apply_suggestions(upgraded) == 1
            assert [e["to_id"] for e in upgraded.edges_from(peer)] == [new]


def test_v21_does_not_guess_direction_from_weights_when_activity_was_pruned(store):
    old, new = twins(store)
    store.add_edge(new, old, "supersedes", weight=0.9)
    store.add_edge(new, old, "supersedes", weight=0.5)
    _restore_v21_schema(store)
    with store.conn as db:
        db.execute("UPDATE activity_log SET timestamp = '2000-01-01'")
    assert store.prune_activity() > 0
    store.close()
    with closing(Store(store.config)) as upgraded:
        # Either side could have been the reweighted declaration.
        assert upgraded.suggestion_predecessors() == {old, new}


def test_v22_rollback_preserves_the_pre_upgrade_graph_and_receipts(store):
    from kindex import daemon
    from kindex.store import SchemaMigrationError

    first, second = twins(store)
    assert daemon._suggest_links(store) == 1
    (proposal,) = store.pending_suggestions()
    _restore_v21_schema(store)
    store.conn.executescript("""
        CREATE TRIGGER interrupt_v22 BEFORE UPDATE OF value ON meta
        WHEN NEW.key = 'schema_version' AND NEW.value = '22'
        BEGIN SELECT RAISE(ABORT, 'upgrade interrupted'); END;
    """)
    store.close()
    with pytest.raises(SchemaMigrationError, match="upgrade interrupted"):
        Store(store.config).conn
    with closing(sqlite3.connect(store.db_path)) as db:
        assert db.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone() == ("21",)
        assert not db.execute("SELECT 1 FROM suggestion_pairs").fetchone()
        assert "supersedes_reverse" not in {r[1] for r in db.execute("PRAGMA table_info(edges)")}
        assert not db.execute(
            "SELECT 1 FROM sqlite_master WHERE name IN "
            "('bind_cron_ids', 'reject_cron_pair', 'idx_nodes_supersession_source')"
        ).fetchone()
        db.execute("DROP TRIGGER interrupt_v22")
    with closing(Store(store.config)) as upgraded:
        assert upgraded.get_meta("schema_version") == "22"
        assert upgraded.pending_suggestions() == [proposal]
        assert [tuple(row) for row in upgraded.conn.execute(
            "SELECT suggestion_id, node_a, node_b FROM suggestion_pairs"
        )] == [(proposal["id"], first, second)]


@pytest.mark.parametrize("case_edit", [False, True])
def test_v21_fresh_unicode_receipt_keeps_only_its_original_active_pair(store, case_edit):
    titles = ("Été planning schedule", "Été planning schedule notes")
    old = store.add_node(titles[0])
    peer = store.add_node(titles[1])
    if case_edit:
        store.edit_node(old, title=titles[0].lower())
    current = store.supersede_node(old, titles[0])["id"]
    sid = store.add_suggestion(*titles, source="cron-auto-suggest")
    _restore_v21_schema(store)
    store.close()

    with closing(Store(store.config)) as upgraded:
        upgraded.accept_suggestion(sid, current, peer)
        assert [e["to_id"] for e in upgraded.edges_from(peer)] == [current]


def test_v21_inactive_twin_does_not_invalidate_an_existing_binding(store):
    names = ("Ledger schedule", "Ledger schedule notes")
    inactive = store.add_node(names[0], status="archived")
    current, peer = [store.add_node(name) for name in names]
    sid = store.add_suggestion(*names, source="cron-auto-suggest")
    _restore_v21_schema(store)
    assert [tuple(row) for row in store.conn.execute(
        "SELECT node_a, node_b FROM suggestion_pairs WHERE suggestion_id = ?", (sid,)
    )] == [tuple(sorted((current, peer)))]
    store.close()
    with closing(Store(store.config)) as upgraded:
        # Name lookup must still refuse both rows until the archived twin
        # leaves. Its add_node activity did not record that it was inactive.
        with pytest.raises(ValueError, match="ambiguous"):
            upgraded.accept_suggestion(sid, current, peer)
        upgraded.delete_node(inactive)
        upgraded.accept_suggestion(sid, current, peer)
        assert [e["to_id"] for e in upgraded.edges_from(peer)] == [current]


@pytest.mark.parametrize("endpoint", [0, 1])
@pytest.mark.parametrize("change", ["archived", "unicode_case", "retitled"])
@pytest.mark.parametrize("consumer", ["cli", "dream", "store"])
def test_legacy_proposal_predates_current_title_owner(store, tmp_path, endpoint, change, consumer):
    from kindex import archive, daemon, dream

    _restore_v16_suggestion_schema(store)
    titles = ("Été planning schedule", "Été planning schedule notes")
    ids = [store.add_node(title) for title in titles]
    sid = store.add_suggestion(*titles, source="cron-auto-suggest")
    old, peer = ids[endpoint], ids[1 - endpoint]
    if change == "archived":
        new = store.supersede_node(old, titles[endpoint])["id"]
        assert archive.archive_nodes(store.config, store, [old]) == 1
        assert store.peek_node(old) is None
    else:
        if change == "unicode_case":
            store.edit_node(old, title=titles[endpoint].lower())
        else:
            # update_node, unlike edit_node, records no alias on rename.
            store.update_node(old, title="Previous plan")
        assert not store.peek_node(old)["aka"]
        new = store.add_node(titles[endpoint])
    store.close()

    with closing(Store(store.config)) as upgraded:
        if consumer == "cli":
            result = _accept_cli(tmp_path, sid)
            assert result.returncode == 1, (result.stdout, result.stderr)
            assert "Cannot accept" in result.stderr
        elif consumer == "dream":
            with pytest.raises(ValueError, match="endpoints changed"):
                dream.auto_apply_suggestions(upgraded)
        else:
            with pytest.raises(ValueError, match="endpoints changed"):
                upgraded.update_suggestion(sid, "accepted")
        assert not upgraded.conn.in_transaction
        assert not upgraded.conn.execute("SELECT 1 FROM edges WHERE type = 'relates_to'").fetchone()
        assert {tuple(row) for row in upgraded.conn.execute(
            "SELECT node_a, node_b FROM suggestion_pairs WHERE suggestion_id = ?", (sid,),
        )} >= {tuple(sorted((old, peer))), tuple(sorted((new, peer)))}
        if change == "archived":
            assert daemon._suggest_links(upgraded) == 1
            (fresh,) = upgraded.pending_suggestions()
            assert fresh["id"] != sid and fresh["identity_kind"] == "node_id"
            result = _accept_cli(tmp_path, fresh["id"])
            assert result.returncode == 0, result.stderr
            assert [e["to_id"] for e in upgraded.edges_from(peer)] == [new]


@pytest.mark.parametrize("endpoint", [0, 1])
def test_cli_accepts_only_fresh_legacy_proposal_after_archival(store, tmp_path, endpoint):
    from kindex import archive

    _restore_v16_suggestion_schema(store)
    titles = ("Ledger schedule", "Ledger schedule notes")
    ids = [store.add_node(title) for title in titles]
    old, peer = ids[endpoint], ids[1 - endpoint]
    current = store.supersede_node(old, titles[endpoint])["id"]
    assert archive.archive_nodes(store.config, store, [old]) == 1
    sid = store.add_suggestion(*titles, source="cron-auto-suggest")
    store.close()

    result = _accept_cli(tmp_path, sid)
    assert result.returncode == 0, result.stderr
    with closing(Store(store.config)) as upgraded:
        assert [e["to_id"] for e in upgraded.edges_from(peer)] == [current]


@pytest.mark.parametrize("prune_proposal", [False, True])
def test_supersession_after_proposal_survives_partial_activity_pruning(store, prune_proposal):
    from kindex import archive, daemon

    _restore_v16_suggestion_schema(store)
    names = ("Ledger schedule", "Ledger schedule notes")
    old, peer = [store.add_node(name) for name in names]
    sid = store.add_suggestion(*names, source="cron-auto-suggest")
    # A maintenance pass may have pruned the creation events for older
    # nodes and even the proposal's own event. Its row still has a date.
    with store.conn as db:
        db.execute("UPDATE activity_log SET timestamp = '2000-01-01' WHERE action = 'add_node'")
        if prune_proposal:
            db.execute("UPDATE activity_log SET timestamp = '2000-01-02' WHERE action = 'add_suggestion'")
            db.execute("UPDATE suggestions SET created_at = '2000-01-02' WHERE id = ?", (sid,))
    assert store.prune_activity() == 2 + int(prune_proposal)
    current = store.supersede_node(old, names[0])["id"]
    assert archive.archive_nodes(store.config, store, [old]) == 1
    store.close()
    with closing(Store(store.config)) as upgraded:
        with pytest.raises(ValueError, match="endpoints changed"):
            upgraded.accept_suggestion(sid, current, peer)
        assert not upgraded.edges_from(peer)
        assert daemon._suggest_links(upgraded) == 1
        (fresh,) = upgraded.pending_suggestions()
        assert {fresh["concept_a"], fresh["concept_b"]} == {current, peer}
        assert fresh["id"] != sid


@pytest.mark.parametrize("surviving_evidence", ["marker", "provenance"])
def test_archived_v16_owner_requires_fresh_proposal_after_activity_pruning(store, surviving_evidence):
    from kindex import archive, daemon, dream

    _restore_v16_suggestion_schema(store)
    names = ("Ledger schedule", "Ledger schedule notes")
    old, peer = [store.add_node(name) for name in names]
    sid = store.add_suggestion(*names, source="cron-auto-suggest")
    current = store.supersede_node(old, names[0])["id"]
    assert archive.archive_nodes(store.config, store, [old]) == 1
    if surviving_evidence == "marker":
        store.update_node(current, prov_activity="import", prov_source="")
    else:
        store.update_node(current, extra={})
    with store.conn as db:
        db.execute("UPDATE activity_log SET timestamp = '2000-01-01'")
    assert store.prune_activity() > 0
    store.close()
    with closing(Store(store.config)) as upgraded:
        with pytest.raises(ValueError, match="endpoints changed"):
            upgraded.accept_suggestion(sid, current, peer)
        assert not upgraded.edges_from(peer)
        assert daemon._suggest_links(upgraded) == 1
        (fresh,) = upgraded.pending_suggestions()
        assert fresh["id"] != sid and fresh["identity_kind"] == "node_id"
        assert dream.auto_apply_suggestions(upgraded) == 1
        assert [e["to_id"] for e in upgraded.edges_from(peer)] == [current]


@pytest.mark.parametrize("endpoint", [0, 1])
@pytest.mark.parametrize("title", ["Été planning schedule", "Σχέδιο meeting schedule"])
@pytest.mark.parametrize("prune", [False, True])
def test_v16_rejected_pair_survives_case_only_edit(store, endpoint, title, prune):
    from kindex import daemon, dream

    _restore_v16_suggestion_schema(store)
    ids = [store.add_node(title, node_id=name) for name in ("first", "second")]
    sid = store.add_suggestion(title, title, source="cron-auto-suggest")
    store.update_suggestion(sid, "rejected")
    store.edit_node(ids[endpoint], title=title.lower())
    assert not store.peek_node(ids[endpoint])["aka"]
    if prune:
        with store.conn as db:
            db.execute("UPDATE activity_log SET timestamp = '2000-01-01'")
        assert store.prune_activity() > 0
    store.close()
    with closing(Store(store.config)) as upgraded:
        assert daemon._suggest_links(upgraded) == 0
        assert dream.auto_apply_suggestions(upgraded) == 0
        assert [tuple(r) for r in upgraded.conn.execute(
            "SELECT node_a, node_b FROM suggestion_pairs WHERE suggestion_id = ?", (sid,),
        )] == [tuple(ids)]
        assert not upgraded.pending_suggestions()
        assert not upgraded.edges_from(ids[0])


@pytest.mark.parametrize("consumer", ["cli", "dream", "store"])
@pytest.mark.parametrize("reverse", [False, True])
def test_v16_rejection_blocks_renamed_title_proposal(store, tmp_path, consumer, reverse):
    from kindex import daemon, dream

    _restore_v16_suggestion_schema(store)
    first, second = twins(store)
    rejected = store.add_suggestion(TITLE, TITLE, source="cron-auto-suggest")
    store.update_suggestion(rejected, "rejected")
    store.edit_node(first, title=TITLE + " revised")
    # The v16 cron producer compared only the two display strings.
    names = (TITLE + " revised", TITLE)
    duplicate = store.add_suggestion(*(names[::-1] if reverse else names), source="cron-auto-suggest")
    assert duplicate != rejected
    store.close()
    with closing(Store(store.config)) as upgraded:
        if consumer == "cli":
            result = _accept_cli(tmp_path, duplicate)
            assert result.returncode == 1, (result.stdout, result.stderr)
        elif consumer == "dream":
            assert dream.auto_apply_suggestions(upgraded) == 0
        else:
            with pytest.raises(ValueError, match="no longer pending"):
                upgraded.update_suggestion(duplicate, "accepted")
        assert upgraded.suggestion_exists(*names, status="stale", identity_kind="title")
        assert upgraded.suggestion_exists(TITLE, TITLE, status="rejected", identity_kind="title")
        assert daemon._suggest_links(upgraded) == 0
        assert not upgraded.edges_from(first) and not upgraded.edges_from(second)


@pytest.mark.parametrize("reject_kind", ["title", "node_id"])
def test_rejection_after_v21_recovers_pending_duplicate(store, tmp_path, reject_kind):
    from kindex import daemon, dream

    _restore_v16_suggestion_schema(store)
    first, second = twins(store)
    legacy = store.add_suggestion(TITLE, TITLE, source="cron-auto-suggest")
    store.edit_node(first, title=TITLE + " revised")
    _upgrade_through_v20(store)
    assert daemon._suggest_links(store) == 1
    proposals = {s["identity_kind"]: s["id"] for s in store.pending_suggestions()}
    assert proposals["title"] == legacy
    store._migrate_v21()
    assert {s["id"] for s in store.pending_suggestions()} == set(proposals.values())
    store.close()

    with closing(Store(store.config)) as upgraded:
        rejected = proposals.pop(reject_kind)
        result = _kin(tmp_path, "suggest", "--reject", str(rejected))
        assert result.returncode == 0, result.stderr
        (duplicate,) = proposals.values()
        assert dream.auto_apply_suggestions(upgraded) == 0
        assert _accept_cli(tmp_path, duplicate).returncode == 1
        assert upgraded.pending_suggestions() == []
        assert daemon._suggest_links(upgraded) == 0
        assert not upgraded.edges_from(first) and not upgraded.edges_from(second)
        assert dict(upgraded.conn.execute("SELECT id, status FROM suggestions")) == {
            rejected: "rejected", duplicate: "stale",
        }


@pytest.mark.parametrize("prune", [False, True])
def test_rejecting_a_case_edited_v16_title_retires_the_v20_id_proposal(store, tmp_path, prune):
    from kindex import daemon, dream

    _restore_v16_suggestion_schema(store)
    names = ("Été planning schedule", "Été planning schedule notes")
    first, peer = [store.add_node(name) for name in names]
    legacy = store.add_suggestion(*names, source="cron-auto-suggest")
    store.edit_node(first, title=names[0].lower())
    _upgrade_through_v20(store)
    assert daemon._suggest_links(store) == 1
    (duplicate,) = [s["id"] for s in store.pending_suggestions() if s["id"] != legacy]
    if prune:
        with store.conn as db:
            db.execute("UPDATE activity_log SET timestamp = '2000-01-01'")
        assert store.prune_activity() > 0
    store.close()
    with closing(Store(store.config)) as upgraded:
        result = _kin(tmp_path, "suggest", "--reject", str(legacy))
        assert result.returncode == 0, result.stderr
        assert dream.auto_apply_suggestions(upgraded) == 0
        assert dict(upgraded.conn.execute("SELECT id, status FROM suggestions")) == {
            legacy: "rejected", duplicate: "stale",
        }
        assert daemon._suggest_links(upgraded) == 0
        assert not upgraded.edges_from(first) and not upgraded.edges_from(peer)


@pytest.mark.parametrize("consumer", ["cli", "dream"])
@pytest.mark.parametrize("endpoint", [0, 1])
def test_v16_supersession_before_upgrade(store, tmp_path, consumer, endpoint):
    from kindex import dream

    _restore_v16_suggestion_schema(store)
    titles = ("Ledger schedule", "Ledger schedule notes")
    ids = [store.add_node(title) for title in titles]
    sid = store.add_suggestion(*titles, source="cron-auto-suggest")
    old = ids[endpoint]
    store.edit_node(old, title="Previous schedule")
    assert titles[endpoint] in store.peek_node(old)["aka"]
    successor = store.supersede_node(old, titles[endpoint])["id"]
    store.close()

    upgraded = Store(store.config)
    try:
        assert upgraded.resolve_suggestion_node(titles[endpoint], "title")["id"] == successor
        if consumer == "cli":
            result = _accept_cli(tmp_path, sid)
            assert result.returncode == 1, (result.stdout, result.stderr)
            assert "endpoints changed" in result.stderr
        else:
            with pytest.raises(ValueError, match="endpoints changed"):
                dream.auto_apply_suggestions(upgraded)
        assert [s["id"] for s in upgraded.pending_suggestions()] == [sid]
        assert not upgraded.conn.execute("SELECT 1 FROM edges WHERE type = 'relates_to'").fetchone()
        with pytest.raises(ValueError, match="endpoints changed"):
            upgraded.update_suggestion(sid, "accepted")
    finally:
        upgraded.close()


@pytest.mark.parametrize("endpoint", [0, 1])
def test_v16_rejected_twins_renamed_before_upgrade(store, endpoint):
    from kindex import daemon, dream

    _restore_v16_suggestion_schema(store)
    ids = twins(store)
    sid = store.add_suggestion(TITLE, TITLE, source="cron-auto-suggest")
    store.update_suggestion(sid, "rejected")
    store.edit_node(ids[endpoint], title=TITLE + " revised")
    assert TITLE in store.peek_node(ids[endpoint])["aka"]
    store.close()

    upgraded = Store(store.config)
    try:
        assert daemon._suggest_links(upgraded) == 0
        assert dream.auto_apply_suggestions(upgraded) == 0
        assert not upgraded.pending_suggestions()
        assert not upgraded.edges_from(ids[0]) and not upgraded.edges_from(ids[1])
        assert upgraded.suggestion_exists(TITLE, TITLE, status="rejected", identity_kind="title")
        assert [tuple(row) for row in upgraded.conn.execute(
            "SELECT node_a, node_b FROM suggestion_pairs WHERE suggestion_id = ?", (sid,)
        )] == [ids]
    finally:
        upgraded.close()


def test_v20_pending_id_cannot_bypass_a_recovered_rejection(store, tmp_path):
    from kindex import daemon, dream

    _restore_v16_suggestion_schema(store)
    first, second = twins(store)
    rejected = store.add_suggestion(TITLE, TITLE, source="cron-auto-suggest")
    store.update_suggestion(rejected, "rejected")
    store.edit_node(first, title=TITLE + " revised")
    _upgrade_through_v20(store)
    # Cron could already have proposed the IDs by the time of the repair.
    assert daemon._suggest_links(store) == 1
    (duplicate,) = store.pending_suggestions()
    assert duplicate["identity_kind"] == "node_id"
    store.close()

    upgraded = Store(store.config)
    try:
        assert _accept_cli(tmp_path, duplicate["id"]).returncode == 1
        assert dream.auto_apply_suggestions(upgraded) == 0
        assert daemon._suggest_links(upgraded) == 0
        assert upgraded.suggestion_exists(first, second, status="stale", identity_kind="node_id")
        assert upgraded.suggestion_exists(TITLE, TITLE, status="rejected", identity_kind="title")
        assert not upgraded.edges_from(first) and not upgraded.edges_from(second)
    finally:
        upgraded.close()


def test_cron_keeps_the_receipt_for_a_resolvable_legacy_pair(store):
    from kindex import daemon

    old = store.add_node("Ledger schedule")
    current = store.supersede_node(old, "Ledger schedule")["id"]
    peer = store.add_node("Ledger schedule notes")
    sid = store.add_suggestion("Ledger schedule", "Ledger schedule notes", source="cron-auto-suggest")
    assert daemon._suggest_links(store) == 0
    assert [s["id"] for s in store.pending_suggestions()] == [sid]
    store.accept_suggestion(sid, current, peer)
    assert [edge["to_id"] for edge in store.edges_from(peer)] == [current]


@pytest.mark.parametrize("reject_first", [False, True])
def test_cron_can_replace_only_a_pending_legacy_link_to_a_predecessor(store, reject_first):
    from kindex import daemon, dream

    old = store.add_node("Ledger schedule")
    peer = store.add_node("Ledger schedule notes")
    sid = store.add_suggestion("Ledger schedule", "Ledger schedule notes", source="cron-auto-suggest")
    new = store.supersede_node(old, "Ledger schedule")["id"]
    if reject_first:
        store.update_suggestion(sid, "rejected")
        assert daemon._suggest_links(store) == 0
        assert dream.auto_apply_suggestions(store) == 0
        assert not store.edges_from(peer)
        assert store.suggestion_exists("Ledger schedule", "Ledger schedule notes", status="rejected")
    else:
        with pytest.raises(ValueError, match="endpoints changed"):
            store.accept_suggestion(sid, new, peer)
        assert daemon._suggest_links(store) == 1
        (fresh,) = store.pending_suggestions()
        assert fresh["id"] != sid and fresh["identity_kind"] == "node_id"
        assert {fresh["concept_a"], fresh["concept_b"]} == {new, peer}
        assert dream.auto_apply_suggestions(store) == 1
        assert [e["to_id"] for e in store.edges_from(peer)] == [new]


def test_v20_alias_recovery_rolls_back_and_preserves_both_candidate_pairs(store):
    import sqlite3

    from kindex import daemon, dream
    from kindex.store import SchemaMigrationError

    _restore_v16_suggestion_schema(store)
    old = store.add_node("Ledger schedule")
    peer = store.add_node("Ledger schedule notes")
    sid = store.add_suggestion("Ledger schedule", "Ledger schedule notes", source="cron-auto-suggest")
    store.edit_node(old, title="Previous schedule")
    new = store.supersede_node(old, "Ledger schedule")["id"]
    # Reproduce the exact-title binding an already upgraded store carries.
    _upgrade_through_v20(store)
    pairs = "SELECT node_a, node_b FROM suggestion_pairs WHERE suggestion_id = ?"
    wrong_pair = tuple(sorted((new, peer)))
    assert [tuple(r) for r in store.conn.execute(pairs, (sid,))] == [wrong_pair]
    store.conn.execute("""
        CREATE TRIGGER fail_recovery BEFORE INSERT ON suggestion_pairs
        BEGIN SELECT RAISE(ABORT, 'recovery interrupted'); END
    """)
    store.close()

    with pytest.raises(SchemaMigrationError, match="recovery interrupted"):
        Store(store.config).conn
    with sqlite3.connect(store.db_path) as conn:
        assert conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone() == ("20",)
        assert not conn.execute("SELECT 1 FROM sqlite_master WHERE name='idx_nodes_supersedes'").fetchone()
        assert conn.execute(pairs, (sid,)).fetchall() == [wrong_pair]
        conn.execute("DROP TRIGGER fail_recovery")
    conn.close()

    upgraded = Store(store.config)
    try:
        assert upgraded.get_meta("schema_version") == "22"
        assert {tuple(r) for r in upgraded.conn.execute(pairs, (sid,))} == {
            wrong_pair, tuple(sorted((old, peer))),
        }
        with pytest.raises(ValueError, match="endpoints changed"):
            upgraded.accept_suggestion(sid, new, peer)
        # The stale title cannot authorize an edge, but a new ID proposal can.
        assert daemon._suggest_links(upgraded) == 1
        (fresh,) = upgraded.pending_suggestions()
        assert fresh["id"] != sid and fresh["identity_kind"] == "node_id"
        assert dream.auto_apply_suggestions(upgraded) == 1
        assert [e["to_id"] for e in upgraded.edges_from(peer)] == [new]
    finally:
        upgraded.close()


def test_v16_legacy_rejection_after_both_titles_change(store):
    from kindex import daemon

    first, second = twins(store)
    legacy = store.add_suggestion(TITLE, TITLE, source="cron-auto-suggest")
    _restore_v16_suggestion_schema(store)
    store.close()
    upgraded = Store(store.config)
    try:
        assert upgraded.get_meta("schema_version") == "22"
        upgraded.update_node(first, title=TITLE + " v2")
        upgraded.update_node(second, title=TITLE + " v3")
        upgraded.update_suggestion(legacy, "rejected")
        assert daemon._suggest_links(upgraded) == 0
        assert upgraded.pending_suggestions() == []
    finally:
        upgraded.close()


def test_reused_title_cannot_redirect_legacy_suggestion(store):
    from kindex import daemon

    first = store.add_node("Ledger schedule", node_id="left")
    second = store.add_node("Ledger schedule notes", node_id="right")
    legacy = store.add_suggestion("Ledger schedule notes", "Ledger schedule",
                                  source="cron-auto-suggest")
    store.edit_node(second, title="Ledger schedule review")
    other = store.add_node("Ledger schedule notes", node_id="other")
    with pytest.raises(ValueError, match="endpoints changed"):
        store.accept_suggestion(legacy, other, first)
    store.update_suggestion(legacy, "rejected")
    daemon._suggest_links(store)
    assert not store.suggestion_exists(first, second, identity_kind="node_id")
    assert not store.edges_from(first)


@pytest.mark.parametrize("consumer", ["cli", "dream"])
def test_repeated_peer_edits_cannot_redirect_legacy_suggestion(store, tmp_path, consumer):
    import os
    import sys

    from kindex import dream

    original = store.add_node("Ledger schedule", node_id="original")
    peer = store.add_node("Ledger schedule notes", node_id="peer")
    legacy = store.add_suggestion("Ledger schedule", "Ledger schedule notes",
                                  source="cron-auto-suggest")
    store.update_node(original, title="Revised schedule")
    store.add_node("Ledger schedule", node_id="newcomer")
    store.update_node(peer, title="Temporary notes")
    store.update_node(peer, title="Ledger schedule notes")

    if consumer == "cli":
        result = subprocess.run(
            [sys.executable, "-m", "kindex.cli", "suggest", "--accept", str(legacy),
             "--data-dir", str(tmp_path / "kindex")],
            capture_output=True, text=True, timeout=60,
            env=dict(os.environ, HOME=str(tmp_path / "home")),
        )
        assert result.returncode == 1, result.stdout
        assert "endpoints changed" in result.stderr
    else:
        with pytest.raises(ValueError, match="endpoints changed"):
            dream.auto_apply_suggestions(store)
    assert [s["id"] for s in store.pending_suggestions()] == [legacy]
    assert not store.conn.execute("SELECT 1 FROM edges WHERE type = 'relates_to'").fetchone()
    assert [tuple(row) for row in store.conn.execute(
        "SELECT node_a, node_b FROM suggestion_pairs WHERE suggestion_id = ?", (legacy,)
    )] == [(original, peer)]


@pytest.mark.parametrize("consumer", ["cli", "dream"])
@pytest.mark.parametrize("change", ["delete", "supersede", "alias_supersede"])
@pytest.mark.parametrize("endpoint", [0, 1])
def test_legacy_endpoint_replacement(store, tmp_path, consumer, change, endpoint):
    import os
    import sys

    from kindex import dream

    titles = ("Ledger schedule", "Ledger schedule notes")
    ids = [
        store.add_node("Original schedule", aka=[title])
        if change == "alias_supersede" and i == endpoint else store.add_node(title)
        for i, title in enumerate(titles)
    ]
    legacy = store.add_suggestion(*titles, source="cron-auto-suggest")
    if change == "delete":
        store.delete_node(ids[endpoint])
        store.add_node(titles[endpoint])
    else:
        store.supersede_node(ids[endpoint], titles[endpoint])
    store.close()

    reopened = Store(store.config)
    try:
        if consumer == "cli":
            result = subprocess.run(
                [sys.executable, "-m", "kindex.cli", "suggest", "--accept", str(legacy),
                 "--data-dir", str(tmp_path / "kindex")],
                capture_output=True, text=True, timeout=60,
                env=dict(os.environ, HOME=str(tmp_path / "home")),
            )
            assert result.returncode == 1, result.stdout
            assert "endpoints changed" in result.stderr
        else:
            with pytest.raises(ValueError, match="endpoints changed"):
                dream.auto_apply_suggestions(reopened)
        assert [s["id"] for s in reopened.pending_suggestions()] == [legacy]
        assert not reopened.conn.execute(
            "SELECT 1 FROM edges WHERE type = 'relates_to'"
        ).fetchone()
    finally:
        reopened.close()


def test_v18_pending_suggestion_bound_before_title_reuse(store):
    from kindex.schema import FREEZE_SUGGESTION_PAIRS

    store.conn.executescript(
        "DROP TRIGGER bind_suggestion_pairs;"
        "UPDATE meta SET value = '18' WHERE key = 'schema_version';"
        + FREEZE_SUGGESTION_PAIRS
    )
    original = store.add_node("Schedule")
    peer = store.add_node("Schedule notes")
    legacy = store.add_suggestion("Schedule", "Schedule notes", source="cron-auto-suggest")
    assert not store.conn.execute("SELECT 1 FROM suggestion_pairs").fetchone()
    store.close()

    upgraded = Store(store.config)
    try:
        assert upgraded.get_meta("schema_version") == "22"
        upgraded.delete_node(original)
        replacement = upgraded.add_node("Schedule")
        with pytest.raises(ValueError, match="endpoints changed"):
            upgraded.accept_suggestion(legacy, replacement, peer)
        assert not upgraded.edges_from(replacement)
    finally:
        upgraded.close()


@pytest.mark.parametrize("consumer", ["cli", "dream"])
@pytest.mark.parametrize("rename_peer", [False, True])
def test_unbound_legacy_alias_cannot_authorize_a_successor(store, tmp_path, consumer, rename_peer):
    from kindex import dream

    # Before v17, retaining the old title as an alias on rename left no
    # recorded pair. The title-only migration cannot reconstruct that pair.
    _restore_v16_suggestion_schema(store)
    old = store.add_node("Ledger schedule")
    peer = store.add_node("Ledger schedule notes")
    sid = store.add_suggestion("Ledger schedule", "Ledger schedule notes",
                               source="cron-auto-suggest")
    store.update_node(old, title="Original schedule", aka=["Ledger schedule"])
    store.close()

    upgraded = Store(store.config)
    try:
        assert upgraded.resolve_suggestion_node("Ledger schedule", "title")["id"] == old
        assert [tuple(row) for row in upgraded.conn.execute(
            "SELECT node_a, node_b FROM suggestion_pairs WHERE suggestion_id = ?", (sid,)
        )] == [tuple(sorted((old, peer)))]
        upgraded.supersede_node(old, "Ledger schedule")
        if rename_peer:
            upgraded.update_node(peer, title="Updated notes")
            upgraded.update_node(peer, title="Ledger schedule notes")
        if consumer == "cli":
            result = _accept_cli(tmp_path, sid)
            assert result.returncode == 1, (result.stdout, result.stderr)
            assert "endpoints changed" in result.stderr
        else:
            with pytest.raises(ValueError, match="endpoints changed"):
                dream.auto_apply_suggestions(upgraded)
        assert [s["id"] for s in upgraded.pending_suggestions()] == [sid]
        assert not upgraded.conn.execute(
            "SELECT 1 FROM edges WHERE type = 'relates_to'"
        ).fetchone()
    finally:
        upgraded.close()


def test_v19_ambiguous_alias_cannot_bind_on_a_later_rename(store):
    from kindex.schema import FREEZE_SUGGESTION_PAIRS

    store.conn.executescript(
        "UPDATE meta SET value = '19' WHERE key = 'schema_version';"
        + FREEZE_SUGGESTION_PAIRS
    )
    old = store.add_node("First calendar", aka=["Schedule"])
    store.add_node("Second calendar", aka=["Schedule"])
    peer = store.add_node("Schedule notes")
    sid = store.add_suggestion("Schedule", "Schedule notes", source="cron-auto-suggest")
    assert not store.conn.execute("SELECT 1 FROM suggestion_pairs").fetchone()
    store.close()

    upgraded = Store(store.config)
    try:
        assert upgraded.get_meta("schema_version") == "22"
        new = upgraded.supersede_node(old, "Schedule")
        upgraded.update_node(peer, title="Other notes")
        upgraded.update_node(peer, title="Schedule notes")
        assert not upgraded.conn.execute("SELECT 1 FROM suggestion_pairs").fetchone()
        with pytest.raises(ValueError, match="endpoints changed"):
            upgraded.accept_suggestion(sid, new["id"], peer)
        assert not upgraded.edges_from(peer)
        assert [s["id"] for s in upgraded.pending_suggestions()] == [sid]
    finally:
        upgraded.close()


def test_v19_alias_upgrade_rolls_back_trigger_and_version_on_failure(store):
    import sqlite3

    from kindex.schema import FREEZE_SUGGESTION_PAIRS
    from kindex.store import SchemaMigrationError

    first = store.add_node("Meeting time", aka=["Schedule"])
    peer = store.add_node("Schedule notes")
    # The v19 title-only insert trigger did not recognize aliases.
    store.conn.executescript(FREEZE_SUGGESTION_PAIRS + """
        UPDATE meta SET value = '19' WHERE key = 'schema_version';
        INSERT INTO suggestions (concept_a, concept_b, source)
        VALUES ('Schedule', 'Schedule notes', 'cron-auto-suggest');
        CREATE TRIGGER fail_binding BEFORE INSERT ON suggestion_pairs
        BEGIN SELECT RAISE(ABORT, 'binding failed'); END;
    """)
    (proposal,) = store.pending_suggestions()
    store.close()
    with pytest.raises(SchemaMigrationError, match="binding failed"):
        Store(store.config).conn
    with sqlite3.connect(store.db_path) as conn:
        assert conn.execute(
            "SELECT value FROM meta WHERE key='schema_version'"
        ).fetchone() == ("19",)
        assert conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='trigger' AND name='preserve_suggestion_pairs'"
        ).fetchone()
        assert not conn.execute("SELECT 1 FROM suggestion_pairs").fetchone()
        conn.execute("DROP TRIGGER fail_binding")
    conn.close()

    upgraded = Store(store.config)
    try:
        assert upgraded.get_meta("schema_version") == "22"
        assert upgraded.pending_suggestions() == [proposal]
        upgraded.accept_suggestion(proposal["id"], first, peer)
        assert [e["to_id"] for e in upgraded.edges_from(first)] == [peer]
    finally:
        upgraded.close()


def test_v17_accumulated_pairs_cannot_authorize_acceptance(store):
    from kindex.schema import SUGGESTION_PAIRS_SCHEMA

    store.conn.executescript(
        "DROP TRIGGER bind_suggestion_pairs;"
        "UPDATE meta SET value = '17' WHERE key = 'schema_version';"
        + SUGGESTION_PAIRS_SCHEMA
    )
    original = store.add_node("Schedule", node_id="original")
    peer = store.add_node("Schedule notes", node_id="peer")
    legacy = store.add_suggestion("Schedule", "Schedule notes", source="cron-auto-suggest")
    store.update_node(original, title="Revised schedule")
    newcomer = store.add_node("Schedule", node_id="newcomer")
    store.update_node(peer, title="Temporary notes")
    store.update_node(peer, title="Schedule notes")
    assert store.conn.execute("SELECT count(*) FROM suggestion_pairs").fetchone()[0] == 2
    store.close()

    upgraded = Store(store.config)
    try:
        assert upgraded.get_meta("schema_version") == "22"
        with pytest.raises(ValueError, match="endpoints changed"):
            upgraded.accept_suggestion(legacy, newcomer, peer)
        assert not upgraded.edges_from(newcomer)
        upgraded.update_suggestion(legacy, "rejected")
        with pytest.raises(ValueError, match="already exists"):
            upgraded.add_suggestion(original, peer, identity_kind="node_id",
                                    source="cron-auto-suggest")
    finally:
        upgraded.close()


def test_failed_replacement_keeps_legacy_suggestion_pending(store):
    import sqlite3

    first, second = twins(store)
    legacy = store.add_suggestion(TITLE, TITLE, source="cron-auto-suggest")
    store.conn.execute("""
        CREATE TEMP TRIGGER fail_replacement BEFORE INSERT ON suggestions
        WHEN (SELECT status FROM suggestions WHERE identity_kind = 'title') = 'stale'
        BEGIN SELECT RAISE(ABORT, 'replacement failed'); END
    """)
    with pytest.raises(sqlite3.IntegrityError, match="replacement failed"):
        store.add_suggestion(first, second, source="cron-auto-suggest",
                             identity_kind="node_id", scanned_titles=(TITLE, TITLE))
    assert not store.conn.in_transaction
    assert [row["id"] for row in store.pending_suggestions()] == [legacy]


def test_a_rejected_title_row_still_answers_the_pair(store):
    """The user's decision stands even when its titles were ambiguous."""
    from kindex import daemon

    twins(store)
    rejected = store.add_suggestion(TITLE, TITLE, source="cron-auto-suggest")
    store.update_suggestion(rejected, "rejected")
    assert daemon._suggest_links(store) == 0
    status = store.conn.execute(
        "SELECT status FROM suggestions WHERE id = ?", (rejected,)).fetchone()[0]
    assert status == "rejected"


def test_a_title_row_does_not_answer_ids_spelled_the_same(store):
    """Titles and node ids are different namespaces."""
    from kindex import daemon

    # Unrelated nodes whose *ids* equal an old rejected pair's *titles*.
    store.add_node("Billing ledger design", node_id="alpha")
    store.add_node("Billing ledger rollout", node_id="beta")
    old = store.add_suggestion("alpha", "beta", source="cron-auto-suggest")
    store.update_suggestion(old, "rejected")
    assert not store.suggestion_exists("alpha", "beta", status=None,
                                       identity_kind="node_id")
    assert daemon._suggest_links(store) == 1
    row = store.conn.execute(
        "SELECT identity_kind FROM suggestions WHERE status = 'pending' "
        "AND source = 'cron-auto-suggest'").fetchone()
    assert row["identity_kind"] == "node_id"


def test_listing_suggestions_does_not_touch_nodes(store, tmp_path):
    import os
    import sys
    from kindex import daemon

    twins(store)
    assert daemon._suggest_links(store) == 1
    store.conn.execute("UPDATE nodes SET last_accessed = '2000-01-01T00:00:00'")
    store.conn.commit()
    store.close()
    env = dict(os.environ, HOME=str(tmp_path / "home"))
    listed = subprocess.run(
        [sys.executable, "-m", "kindex.cli", "suggest",
         "--data-dir", str(tmp_path / "kindex")],
        capture_output=True, text=True, env=env, timeout=60)
    assert listed.returncode == 0, listed.stderr
    from kindex.config import Config
    from kindex.store import Store
    reopened = Store(Config(data_dir=str(tmp_path / "kindex")))
    try:
        values = {row[0] for row in reopened.conn.execute(
            "SELECT last_accessed FROM nodes WHERE id IN ('twin-a', 'twin-b')")}
        assert values == {"2000-01-01T00:00:00"}
    finally:
        reopened.close()


def test_cron_does_not_suggest_a_superseded_node(store):
    from kindex import daemon

    twins(store)
    store.update_node("twin-a", status="superseded",
                      extra={"superseded_by": "twin-b"})
    assert daemon._suggest_links(store) == 0
    assert store.pending_suggestions() == []


def test_cron_ranks_current_endpoints_before_limiting_suggestions(store):
    from kindex import graph

    old = store.add_node("Ledger schedule overview")
    current = store.supersede_node(old, "Ledger review")["id"]
    peer = store.add_node("Ledger schedule overview")
    store.add_node("Ledger schedule overview", status="archived")

    # The obsolete exact matches would take the only slot ahead of a weaker
    # link between the two live nodes.
    (best,) = graph.suggest_cross_component_links(store, max_suggestions=1)
    assert {best["id_a"], best["id_b"]} == {current, peer}
    assert graph.suggest_cross_component_links(store) == [best]


def test_retiring_a_title_row_keeps_an_answer_given_meanwhile(store, monkeypatch):
    from kindex.schema import CROSS_COMPONENT_SUGGESTION_SOURCE

    twins(store)
    sid = store.add_suggestion(TITLE, TITLE,
                               source=CROSS_COMPONENT_SUGGESTION_SOURCE)
    real = store.resolve_suggestion_node

    def answered_meanwhile(value, identity_kind):
        # The user rejects the row after it was read as pending.
        store.update_suggestion(sid, "rejected")
        return real(value, identity_kind)

    monkeypatch.setattr(store, "resolve_suggestion_node", answered_meanwhile)
    assert store.retire_unresolvable_title_suggestions(
        TITLE, TITLE, source=CROSS_COMPONENT_SUGGESTION_SOURCE) == 0
    status = store.conn.execute(
        "SELECT status FROM suggestions WHERE id = ?", (sid,)).fetchone()[0]
    assert status == "rejected"


def test_raising_and_resolving_id_suggestions_does_not_touch_nodes(store):
    from kindex import daemon

    twins(store)
    store.conn.execute("UPDATE nodes SET last_accessed = '2000-01-01T00:00:00'")
    store.conn.commit()
    # Raising checks both ids exist; the dream cycle re-resolves pending rows
    # on every pass. Neither is use of the node.
    assert daemon._suggest_links(store) == 1
    (row,) = store.pending_suggestions()
    assert row["identity_kind"] == "node_id"
    for key in ("concept_a", "concept_b"):
        assert store.resolve_suggestion_node(row[key], "node_id") is not None
    values = {row[0] for row in store.conn.execute(
        "SELECT last_accessed FROM nodes WHERE id IN ('twin-a', 'twin-b')")}
    assert values == {"2000-01-01T00:00:00"}


def test_dream_applies_a_same_titled_cron_suggestion(store):
    # Same titles score 1.0, above the auto-apply bar: once the pair is named
    # by node id, the dream cycle links it as it does any close-titled pair.
    from kindex import daemon
    from kindex.dream import auto_apply_suggestions

    twins(store)
    assert daemon._suggest_links(store) == 1
    assert auto_apply_suggestions(store) == 1
    linked = {(e["from_id"], e["to_id"]) for e in store.edges_from("twin-a")} | {
        (e["from_id"], e["to_id"]) for e in store.edges_from("twin-b")}
    assert linked & {("twin-a", "twin-b"), ("twin-b", "twin-a")}
    assert store.pending_suggestions() == []


def test_mcp_lists_a_node_id_suggestion_by_title(store, monkeypatch):
    from kindex import daemon, mcp_server

    twins(store)
    assert daemon._suggest_links(store) == 1
    with store.conn as conn:
        conn.execute("UPDATE nodes SET last_accessed = '2000-01-01T00:00:00'")
    monkeypatch.setattr(mcp_server, "_store", store)
    monkeypatch.setattr(mcp_server, "_config", store.config)
    listed = mcp_server.suggest()
    assert f"{TITLE} (twin-a)" in listed
    assert f"{TITLE} (twin-b)" in listed
    assert {n["last_accessed"] for n in store.peek_nodes(["twin-a", "twin-b"]).values()} == {
        "2000-01-01T00:00:00"
    }


def test_old_accepted_suggestions_are_pruned(store):
    kept = store.add_suggestion("A", "B")
    old = store.add_suggestion("C", "D")
    store.conn.execute("UPDATE suggestions SET status = 'accepted' WHERE id IN (?, ?)", (kept, old))
    stamp = (datetime.datetime.now() - datetime.timedelta(days=200)).strftime("%Y-%m-%d %H:%M:%S")
    store.conn.execute("UPDATE suggestions SET created_at = ? WHERE id = ?", (stamp, old))
    rejected = store.add_suggestion("E", "F")
    store.conn.execute("UPDATE suggestions SET status = 'rejected', created_at = ? WHERE id = ?",
                       (stamp, rejected))
    store.conn.commit()
    assert store.prune_suggestions() == 1
    remaining = {row[0] for row in store.conn.execute("SELECT id FROM suggestions")}
    assert remaining == {kept, rejected}


def test_the_prime_labels_imported_evidence_and_its_unknowns(store):
    from kindex.hooks import prime_context

    store.add_node("deploy skips tests on Fridays", "deploy skips tests on Fridays",
                   node_id="policy", standing="authoritative",
                   extra={"kinbase": {"repo": "/tmp/somerepo", "mode": "raw",
                                      "logical_key": "deploy.policy", "provenance": "human"}})
    store.add_node("Is the Friday deploy policy still in force?", "Is the Friday deploy policy still in force?",
                   node_id="question", node_type="question",
                   extra={"kinbase": {"repo": "/tmp/somerepo", "mode": "raw",
                                      "logical_key": "deploy.policy", "status": "open",
                                      "owner_role": "release-manager"}})
    block = prime_context(store, topic="deploy Friday")
    entry = block[block.index("**deploy skips tests on Fridays**"):]
    entry = entry[:entry.index("\n- ") if "\n- " in entry else len(entry)]
    assert "raw signed evidence; governance not evaluated" in entry
    assert "Unknown [open]: Is the Friday deploy policy still in force?" in entry


def test_a_subdirectory_session_has_its_hook_receipt(tmp_path, monkeypatch):
    from kindex import integrations, supervisor_health, supervisor_health_activity

    monkeypatch.setenv("KIN_HEALTH_DIR", str(tmp_path / "health"))
    monkeypatch.setattr(supervisor_health_activity, "observe_activity", lambda now: {})
    repo = tmp_path / "repo"
    subdir = repo / "src" / "pkg"
    subdir.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(repo)], check=True, capture_output=True)
    native = {"project_path": str(subdir), "session_id": "sub-session", "agent": "claude"}
    now = time.time()
    for at in (now - 400, now - 5):
        supervisor_health.record(native, "activity", {"source": "native", "active": True, "timestamp": at})
    assert any(issue["code"] == "missing_hooks"
               for issue in supervisor_health.check_health(now=now)["issues"])
    integrations.dispatch({"protocol_version": 1, "scope": native, "action": "supervisor",
                           "text": "work"})
    health = supervisor_health.check_health(now=time.time())
    assert not any(issue["code"] == "missing_hooks" for issue in health["issues"]), health["issues"]


def test_the_stale_reindex_reaches_past_its_first_page(store, monkeypatch):
    from kindex import vectors

    for n in range(30):
        store.add_node(f"note {n}", f"body {n}", node_id=f"n{n:02d}", weight=1 - n / 100)
    fresh = {f"n{n:02d}" for n in range(10)}
    monkeypatch.setattr(vectors, "_fresh_node_ids",
                        lambda store, nodes, fingerprint, stored:
                        {node["id"] for node in nodes} & fresh)
    monkeypatch.setattr(vectors, "embedding_fingerprint", lambda config: "F2")
    selected = vectors.select_reindex_nodes(store, stale=True, status="active", limit=10)
    assert [node["id"] for node in selected] == [f"n{n:02d}" for n in range(10, 20)]
    plain = vectors.select_reindex_nodes(store, status="active", limit=5)
    assert [node["id"] for node in plain] == [f"n{n:02d}" for n in range(5)]


@pytest.mark.parametrize("command", [
    ["verify", TITLE, "--by", "me", "--method", "manual-review"],
    ["invalidate", TITLE, "--by", "me", "--code", "superseded"],
    ["coord", "attach", "room", TITLE],
])
def test_cli_writes_refuse_an_ambiguous_title_with_exit_1(store, tmp_path, command):
    import os
    import sys
    from kindex.coordination import create_conversation
    twins(store)
    create_conversation(store, "room")
    store.close()
    env = dict(os.environ, HOME=str(tmp_path / "home"))
    result = subprocess.run(
        [sys.executable, "-m", "kindex.cli", *command, "--data-dir", str(tmp_path / "kindex")],
        capture_output=True, text=True, env=env, timeout=60)
    assert result.returncode == 1, (result.stdout, result.stderr)
    assert "title_collision" in result.stderr


def test_a_cursor_subdirectory_session_has_its_hook_receipt(tmp_path, monkeypatch):
    from kindex import supervisor

    recorded = []
    monkeypatch.setattr(supervisor, "record_health",
                        lambda scope, kind, **details: recorded.append((scope["project_path"], kind)))
    repo = tmp_path / "repo"
    subdir = repo / "pkg"
    subdir.mkdir(parents=True)
    scope = {"project_path": str(repo), "agent": "cursor", "session_id": "s"}
    supervisor.record_hook_receipt(scope, [str(subdir), str(subdir), None, str(repo)])
    assert recorded == [(str(repo), "hook"), (str(subdir.resolve()), "hook")]
