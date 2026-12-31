"""Imported retirement markers must fence ordinary search while preserving history."""

import json
import random
import subprocess
import sys

import pytest

from kindex.config import Config
from kindex.graph_transfer import import_records
from kindex.retrieve import build_fence_note, hybrid_search
from kindex.store import Store


@pytest.fixture
def graph(tmp_path, monkeypatch):
    monkeypatch.setattr("kindex.vectors.enqueue_embedding", lambda *args, **kwargs: False)
    store = Store(Config(data_dir=str(tmp_path)))
    try:
        yield store
    finally:
        store.close()


@pytest.mark.parametrize("explicit", [False, True], ids=["marker", "explicit"])
def test_retired_binding(graph, tmp_path, explicit):
    record = {"id": "x", "type": "decision", "title": "Binding", "extra": {"superseded_by": "y"}}
    if explicit:
        record["status"] = "superseded"
    import_records(graph, [record])

    export = subprocess.run(
        [sys.executable, "-m", "kindex.cli", "export", "--active-only", "--audience", "private",
         "--format", "json", "--data-dir", str(tmp_path), "--config", "/dev/null"],
        capture_output=True, text=True, check=True, timeout=10,
    )
    assert json.loads(export.stdout) == []
    history = graph.fts_search("Binding", include_archived=True)
    assert [node["id"] for node in history] == ["x"]
    assert history[0]["extra"]["superseded_by"] == "y"
    assert graph.fts_search("Binding") == []


@pytest.mark.parametrize("explicit", [False, True], ids=["marker", "explicit"])
def test_retired_binding_neighbor(graph, explicit):
    retired = {
        "id": "x", "type": "decision", "title": "Earlier ruling",
        "extra": {"superseded_by": "y"},
    }
    if explicit:
        retired["status"] = "superseded"
    successor = {
        "id": "y", "type": "decision", "title": "Binding",
        "edges": [{"to": "x", "type": "relates_to"}],
    }
    import_records(graph, [retired, successor])

    # Only graph expansion can bring the earlier ruling into the results.
    assert {n["id"] for n in graph.fts_search("Binding", include_archived=True)} == {"y"}
    history = hybrid_search(graph, "Binding", use_vectors=False, include_archived=True)
    assert {n["id"] for n in history} == {"x", "y"}
    ordinary = hybrid_search(graph, "Binding", use_vectors=False)
    assert {n["id"] for n in ordinary} == {"y"}


@pytest.mark.parametrize("status", ["active", "archived", "deprecated", "pending"])
@pytest.mark.parametrize("replace", [False, True], ids=["merge", "replace"])
def test_retired_binding_replay(graph, status, replace):
    record = {"id": "x", "type": "decision", "title": "Binding",
              "status": status, "extra": {"superseded_by": "y"}}
    for outcome in ("created", "skipped"):
        counts = import_records(graph, [record], replace=replace)
        assert graph.fts_search("Binding") == []
        history = graph.fts_search("Binding", include_archived=True)
        assert [node["id"] for node in history] == ["x"]
        assert history[0]["status"] == "superseded"
        assert history[0]["extra"]["superseded_by"] == "y"
        assert counts[outcome] == 1


@pytest.mark.parametrize("status", ["deprecated", "pending"])
def test_partial_replace_retains_retirement(graph, status):
    import_records(graph, [{
        "id": "x", "type": "decision", "title": "Binding",
        "extra": {"superseded_by": "y"}, "prov_source": "minutes-1",
    }])
    import_records(graph, [{"id": "x", "status": status}], replace=True)

    history = graph.fts_search("Binding", include_archived=True)
    assert [node["id"] for node in history] == ["x"]
    assert history[0]["extra"]["superseded_by"] == "y"
    assert history[0]["prov_source"] == "minutes-1"
    assert graph.fts_search("Binding") == []
    assert history[0]["status"] == "superseded"


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("staged", [True, False], ids=["staged", "batch"])
def test_binding_revisions(graph, seed, staged):
    rng = random.Random(seed)
    revisions = [
        {"id": key, "title": "Binding", "type": "decision",
         "created_at": f"2025-01-0{day}T00:00:00Z", "prov_source": f"minutes-{day}"}
        for day, key in enumerate("xyz", 1)
    ]
    revisions[0]["extra"] = {"superseded_by": "y"}
    revisions[1]["extra"] = {"superseded_by": "z"}
    batch = rng.sample(revisions, len(revisions))
    observed, expected = {}, {}

    def check(step, ids):
        history = graph.fts_search("Binding", include_archived=True)
        assert {node["id"] for node in history} == set(ids), step
        for node in history:
            source = revisions["xyz".index(node["id"])]
            for field in ("created_at", "prov_source"):
                assert node[field] == source[field], step
            if "extra" in source:
                assert node["extra"]["superseded_by"] == source["extra"]["superseded_by"]
        observed[step] = {node["id"] for node in graph.fts_search("Binding")}
        expected[step] = {"z"} if "z" in ids else set()

    if staged:
        for record, ids in zip(revisions, ("x", "xy", "xyz")):
            import_records(graph, [record])
            check(ids, ids)
    else:
        import_records(graph, batch)
        check("batch", "xyz")

    import_records(graph, [{"id": "note", "title": "Orchard"}])
    check("unrelated", "xyz")
    rng.shuffle(batch)
    assert import_records(graph, batch)["skipped"] == 3
    check("replay", "xyz")
    with pytest.raises(ValueError, match="Import conflict"):
        import_records(graph, [{"id": "pending", "title": "Binding"},
                               {"id": "z", "title": "Conflicting title"}])
    assert graph.get_node("pending") is None
    check("rollback", "xyz")
    assert observed == expected


@pytest.mark.parametrize("merge", [False, True], ids=["reopen", "partial-merge"])
def test_legacy_marker_retirement(graph, tmp_path, merge):
    # Reproduce the persisted shape written by the pre-fix importer.
    import_records(graph, [
        {"id": "x", "type": "decision", "title": "Binding", "prov_source": "minutes-1",
         "extra": {"superseded_by": "y"}},
        {"id": "y", "type": "decision", "title": "Binding"},
    ])
    graph.conn.execute("UPDATE nodes SET status = 'active' WHERE id = 'x'")
    graph.conn.commit()
    reopened = Store(Config(data_dir=str(tmp_path)))
    try:
        if merge:
            patch = [{"id": "x", "prov_why": "Recorded vote"}]
            assert import_records(reopened, patch)["updated"] == 1
            assert import_records(reopened, patch)["skipped"] == 1
        history = {n["id"]: n for n in reopened.fts_search("Binding", include_archived=True)}
        assert set(history) == {"x", "y"}
        assert history["x"]["prov_source"] == "minutes-1"
        assert history["x"]["extra"]["superseded_by"] == "y"
        if merge:
            assert history["x"]["prov_why"] == "Recorded vote"
            assert history["x"]["status"] == "superseded"
        assert [n["id"] for n in reopened.fts_search("Binding")] == ["y"]
    finally:
        reopened.close()


@pytest.mark.parametrize("reverse", [False, True])
def test_split_marker_replay(graph, reverse):
    records = [{"id": "x", "type": "decision", "title": "Binding", "status": "active"},
               {"id": "x", "extra": {"superseded_by": "y"}}]
    if reverse:
        records.reverse()
    import_records(graph, records)
    assert import_records(graph, records)["skipped"] == 2
    assert graph.fts_search("Binding") == []
    history = graph.fts_search("Binding", include_archived=True)
    assert [n["id"] for n in history] == ["x"]
    assert history[0]["type"] == "decision"
    assert history[0]["status"] == "superseded"
    assert history[0]["extra"]["superseded_by"] == "y"
    with pytest.raises(ValueError, match="cannot reactivate"):
        import_records(graph, [{"id": "x", "status": "active"}])


def test_legacy_marker_neighbor(graph):
    import_records(graph, [
        {"id": "x", "type": "decision", "title": "Earlier ruling",
         "extra": {"superseded_by": "y"}},
        {"id": "y", "type": "decision", "title": "Binding",
         "edges": [{"to": "x", "type": "relates_to"}]},
    ])
    graph.conn.execute("UPDATE nodes SET status = 'active' WHERE id = 'x'")
    graph.conn.commit()
    ordinary = hybrid_search(graph, "Binding", use_vectors=False)
    assert {n["id"] for n in ordinary} == {"y"}
    history = hybrid_search(graph, "Binding", use_vectors=False, include_archived=True)
    assert {n["id"] for n in history} == {"x", "y"}


@pytest.mark.parametrize("marker", [False, 0, "", None, [], {}, "0", "[]", "{}"])
def test_vault_successor_metadata(graph, marker):
    # Vault migration passes arbitrary frontmatter directly to add_node.
    graph.add_node(node_id="x", title="Binding", node_type="concept",
                   extra={"superseded_by": marker})
    history = graph.fts_search("Binding", include_archived=True)
    assert [node["id"] for node in history] == ["x"]
    expected = [] if isinstance(marker, str) and marker else ["x"]
    assert [node["id"] for node in graph.fts_search("Binding")] == expected


@pytest.mark.parametrize("reverse", [False, True])
def test_dated_split_marker_replay(graph, reverse):
    stamp = "2025-01-02T00:00:00Z"
    records = [
        {"id": "x", "type": "decision", "title": "Binding", "updated_at": stamp},
        {"id": "x", "extra": {"superseded_by": "y"}},
    ]
    if reverse:
        records.reverse()
    import_records(graph, records)
    assert graph.fts_search("Binding") == []
    assert graph.get_node("x")["updated_at"] == stamp
    assert import_records(graph, records)["skipped"] == 2
    history = graph.fts_search("Binding", include_archived=True)
    assert [(n["id"], n["updated_at"]) for n in history] == [("x", stamp)]


def test_legacy_marker_fence_note(graph):
    graph.add_node(node_id="x", title="Binding", node_type="decision",
                   extra={"superseded_by": "y"})
    stats = {}
    results = hybrid_search(graph, "Binding", use_vectors=False, fence_stats=stats)
    assert results == []
    note = build_fence_note(results, stats["fenced_nodes"], 10, False)
    assert "1 superseded results fenced" in note


@pytest.mark.parametrize("stamp", [None, "2025-01-02T00:00:00Z"])
def test_title_only_marker_replay(graph, stamp):
    declaration = {"id": "x", "type": "decision", "title": "Binding", "status": "active"}
    if stamp:
        declaration["updated_at"] = stamp
    records = [declaration, {"title": "Binding", "extra": {"superseded_by": "y"}}]
    assert import_records(graph, records) == dict(created=1, updated=1, edges=0, skipped=0)
    before = graph.conn.total_changes
    assert import_records(graph, records) == dict(created=0, updated=0, edges=0, skipped=2)
    assert graph.conn.total_changes == before
    assert graph.fts_search("Binding") == []
    history = graph.fts_search("Binding", include_archived=True)
    assert [n["id"] for n in history] == ["x"]
    assert history[0]["extra"]["superseded_by"] == "y"
    if stamp:
        assert history[0]["updated_at"] == stamp

    # A marker for another title cannot authorize reactivation.
    with pytest.raises(ValueError, match="cannot reactivate"):
        import_records(graph, [declaration, {"title": "Other", "extra": {"superseded_by": "z"}}])
    assert graph.fts_search("Other", include_archived=True) == []


def test_legacy_marker_repair_preserves_dated_snapshot(graph):
    snapshot = {"id": "x", "type": "decision", "title": "Binding",
                "updated_at": "2025-01-02T00:00:00Z", "extra": {"superseded_by": "y"}}
    import_records(graph, [snapshot])
    # Earlier importers kept the default active status despite the marker.
    graph.conn.execute("UPDATE nodes SET status = 'active' WHERE id = 'x'")
    graph.conn.commit()

    assert import_records(graph, [{"id": "x", "extra": {"superseded_by": "y"}}])["updated"] == 1
    assert graph.fts_search("Binding") == []
    history = graph.fts_search("Binding", include_archived=True)
    assert [(n["id"], n["status"], n["updated_at"]) for n in history] == [
        ("x", "superseded", snapshot["updated_at"])
    ]
    before = graph.conn.total_changes
    assert import_records(graph, [snapshot])["skipped"] == 1
    assert graph.conn.total_changes == before


@pytest.mark.parametrize("staged", [True, False], ids=["separate-marker", "title-after-provenance"])
def test_dated_metadata_replay(graph, staged):
    stamp = "2025-01-02T00:00:00Z"
    decision = {"id": "x", "type": "decision", "title": "Binding", "updated_at": stamp}
    marker = {"extra": {"superseded_by": "y"}}
    if staged:
        records = [decision, {"id": "x", **marker}]
        import_records(graph, [decision])
        assert [n["id"] for n in graph.fts_search("Binding")] == ["x"]
        import_records(graph, records[1:])
    else:
        records = [decision, {"id": "x", "prov_source": "minutes"}, {"title": "Binding", **marker}]
        import_records(graph, records)

    before = graph.conn.total_changes
    assert import_records(graph, records)["skipped"] == len(records)
    assert graph.conn.total_changes == before
    assert graph.fts_search("Binding") == []
    history = graph.fts_search("Binding", include_archived=True)
    assert [(n["id"], n["updated_at"], n["extra"]["superseded_by"]) for n in history] == [
        ("x", stamp, "y")
    ]
    if not staged:
        assert history[0]["prov_source"] == "minutes"
