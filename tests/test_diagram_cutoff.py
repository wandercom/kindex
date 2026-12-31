"""Regression coverage for the Understand-Anything snapshot date filter."""

import json
import os
import random
import sqlite3
import subprocess
import sys
import tempfile
from contextlib import closing
from datetime import datetime, timezone

import pytest

from kindex.adapters.understand_anything import adapter
from kindex.code_map import export_understand_anything, ingest_understand_anything
from kindex.config import Config
from kindex.locks import lock_node
from kindex.retrieve import hybrid_search
from kindex.store import Store


def write_graph(root, day, branches):
    path = root / ".understand-anything" / "knowledge-graph.json"
    path.parent.mkdir(parents=True)
    stamp = datetime(2024, 2, day, tzinfo=timezone.utc)
    graph = {
        "project": {"analyzedAt": stamp.strftime("%Y-%m-%dT%H:%M:%SZ")},
        "nodes": [
            {
                "id": f"file:{name}.py",
                "type": "file",
                "name": name,
                "filePath": f"v{day}/{name}.py",
                "summary": f"{name} version {day}",
            }
            for name in ("base", *branches)
        ],
        "edges": [
            {"source": f"file:{name}.py", "target": "file:base.py", "type": "depends_on"}
            for name in branches
        ],
    }
    path.write_text(json.dumps(graph), encoding="utf-8")
    os.utime(path, (stamp.timestamp(), stamp.timestamp()))
    return path


def assert_snapshot(store, path, day):
    nodes = store.all_nodes()
    assert sorted(n["title"] for n in nodes) == ["base", "leg", "rail"]
    for node in nodes:
        name = node["title"]
        assert node["content"] == f"{name} version {day}"
        assert node["prov_source"] == str(path.resolve())
        assert node["extra"]["relative_path"] == f"v{day}/{name}.py"
        edges = store.edges_from(node["id"])
        expected = [] if name == "base" else [("depends_on", "base")]
        assert [(e["type"], e["to_title"]) for e in edges] == expected


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("direct", [False, True])
def test_diagram_cutoff(tmp_path, seed, direct):
    branches = ["rail", "leg"]
    random.Random(seed).shuffle(branches)
    paths = {
        day: write_graph(tmp_path / str(day), day, branches if day == 3 else branches[::-1])
        for day in (1, 2, 3)
    }
    with closing(Store(Config(data_dir=str(tmp_path / "data")))) as store:
        def ingest(day, created=0):
            path = paths[day]
            before = store.conn.total_changes
            result = adapter.ingest(
                store, directory=path if direct else path.parent.parent, since="2024-02-02"
            )
            assert not result.errors
            assert (result.created, result.updated) == (created, 0)
            if not created:
                assert result.skipped == 3
                assert store.conn.total_changes == before

        for day in (1, 2):
            ingest(day)
            assert store.all_nodes() == []

        ingest(3, created=3)
        assert_snapshot(store, paths[3], 3)
        for day in (1, 2):
            ingest(day)
            assert_snapshot(store, paths[3], 3)

        result = adapter.ingest(store, directory=paths[1])
        assert not result.errors
        assert (result.created, result.updated) == (0, 3)
        assert_snapshot(store, paths[1], 1)


def test_equal_date_cannot_add_a_node_or_reverse_existing_dependencies(tmp_path):
    current = write_graph(tmp_path / "current", 3, ["rail", "leg"])
    incoming = write_graph(tmp_path / "incoming", 2, ["leg", "rail", "brace"])
    stamp = incoming.stat().st_mtime_ns
    graph = json.loads(incoming.read_text(encoding="utf-8"))
    for edge in graph["edges"]:
        edge["source"], edge["target"] = edge["target"], edge["source"]
    incoming.write_text(json.dumps(graph), encoding="utf-8")
    os.utime(incoming, ns=(stamp, stamp))

    config = Config(data_dir=str(tmp_path / "data"))
    with closing(Store(config)) as store:
        assert ingest_understand_anything(store, current).created == 3
        before = store.conn.total_changes
        result = adapter.ingest(store, directory=incoming.parent.parent, since="2024-02-02")
        assert not result.errors
        assert (result.created, result.updated, result.skipped) == (0, 0, 4)
        assert store.conn.total_changes == before
        assert_snapshot(store, current, 3)

    for name in ("base", "rail", "leg"):
        shown = subprocess.run(
            [sys.executable, "-m", "kindex.cli", "show", name, "--data-dir", config.data_dir],
            cwd=tmp_path, capture_output=True, text=True, timeout=15,
        )
        assert shown.returncode == 0, shown.stderr
        assert f"**Source:** {current.resolve()}" in shown.stdout
        assert f"{name} version 3" in shown.stdout


def test_last_nanosecond_of_cutoff_day_preserves_newer_graph(tmp_path):
    current = write_graph(tmp_path / "current", 3, ["rail", "leg"])
    incoming = write_graph(tmp_path / "incoming", 2, ["leg", "rail"])
    graph = json.loads(incoming.read_text(encoding="utf-8"))
    del graph["project"]["analyzedAt"]
    incoming.write_text(json.dumps(graph), encoding="utf-8")
    midnight = datetime(2024, 2, 3, tzinfo=timezone.utc)
    last_ns = int(midnight.timestamp()) * 1_000_000_000 - 1
    os.utime(incoming, ns=(last_ns, last_ns))
    assert incoming.stat().st_mtime_ns == last_ns

    with closing(Store(Config(data_dir=str(tmp_path / "data")))) as store:
        assert adapter.ingest(store, directory=current).created == 3
        result = adapter.ingest(store, directory=incoming, since="2024-02-02")
        assert not result.errors
        assert (result.created, result.updated, result.skipped) == (0, 0, 3)
        assert_snapshot(store, current, 3)


def test_copied_graph_prefers_analysis_date_then_falls_back_to_mtime(tmp_path):
    path = write_graph(tmp_path, 1, ["rail", "leg"])
    copied = datetime(2024, 2, 3, tzinfo=timezone.utc).timestamp()
    with closing(Store(Config(data_dir=str(tmp_path / "data")))) as store:
        os.utime(path, (copied, copied))
        result = adapter.ingest(store, directory=path, since="2024-02-02")
        assert not result.errors
        assert result.total == 0
        assert store.all_nodes() == []

        graph = json.loads(path.read_text(encoding="utf-8"))
        del graph["project"]["analyzedAt"]
        path.write_text(json.dumps(graph), encoding="utf-8")
        os.utime(path, (copied, copied))
        result = adapter.ingest(store, directory=path, since="2024-02-02")
        assert not result.errors
        assert (result.created, result.updated) == (3, 0)
        assert_snapshot(store, path, 1)


@pytest.mark.parametrize("direct", [False, True])
def test_replacement_after_decode_cannot_change_import(tmp_path, monkeypatch, direct):
    path = write_graph(tmp_path / "current", 3, ["rail", "leg"])
    older = write_graph(tmp_path / "incoming", 1, ["leg", "rail"])
    original = path.read_text(encoding="utf-8")
    loads = json.loads

    def replace_after_decode(data, *args, **kwargs):
        graph = loads(data, *args, **kwargs)
        if data == original and older.exists():
            older.replace(path)
        return graph

    with closing(Store(Config(data_dir=str(tmp_path / "data")))) as store:
        assert adapter.ingest(store, directory=path).created == 3
        with monkeypatch.context() as patch:
            patch.setattr(json, "loads", replace_after_decode)
            result = adapter.ingest(
                store, directory=path if direct else path.parent.parent, since="2024-02-02"
            )
        assert not older.exists()
        assert not result.errors
        assert (result.created, result.updated) == (0, 3)
        assert_snapshot(store, path, 3)


def test_cutoff_preserves_missing_graph_error_when_parent_is_file(tmp_path):
    (tmp_path / ".understand-anything").write_text("", encoding="utf-8")
    with closing(Store(Config(data_dir=str(tmp_path / "data")))) as store:
        baseline = adapter.ingest(store, directory=tmp_path)
        assert baseline.errors and "graph not found" in baseline.errors[0]
        filtered = adapter.ingest(store, directory=tmp_path, since="2024-02-02")
        assert filtered.errors == baseline.errors
        assert store.all_nodes() == []


@pytest.mark.parametrize(
    "analyzed, day, eligible",
    [
        ("2024-02-02t23:59:59.999999999z", 3, False),
        ("2024-02-03T00:30:00+0100", 3, False),
        ("2024-02-02T23:30:00-0100", 1, True),
        ("2024-02-02T23:30:00-00:60", 1, False),
        ("2024-02-02T24:00:00Z", 1, True),
        ("2024-02", 3, True),
        ("2024-W06", 1, False),
        ("2024-W05-6", 1, True),
        ("2024-02-03+00:00", 1, False),
        ("2024-02-01/00:00:00Z", 3, True),
        ("2024-02-03 00:30:00+01:00", 3, False),
        ("0001-01-01T00:30:00+01:00", 3, False),
        ("2024-02-01T00:00:00.123456789Z", 3, False),
        ("2024-02-02T23:59:59.999999999Z", 3, False),
        ("2024-02-02T23:30:00.1-01:00", 1, True),
        ("2024-02-03T25:00:00Z", 1, False),
        ("2024-02-01Tinvalid", 3, True),
        ("2024-02-03T00:30:00+01:00", 3, False),
        ("2024-02-02T23:30:00Z", 3, False),
        ("2024-02-02T23:30:00-01:00", 1, True),
    ],
)
def test_analysis_timestamp_uses_utc_or_file_date(tmp_path, analyzed, day, eligible):
    current = write_graph(tmp_path / "current", 3, ["rail", "leg"])
    path = write_graph(tmp_path / "incoming", day, ["leg", "rail"])
    stamp = path.stat().st_mtime
    graph = json.loads(path.read_text(encoding="utf-8"))
    graph["project"]["analyzedAt"] = analyzed
    path.write_text(json.dumps(graph), encoding="utf-8")
    os.utime(path, (stamp, stamp))
    with closing(Store(Config(data_dir=str(tmp_path / "data")))) as store:
        assert adapter.ingest(store, directory=current).created == 3
        result = adapter.ingest(store, directory=path, since="2024-02-02")
        assert not result.errors
        assert (result.created, result.updated) == (0, 3 if eligible else 0)
        assert_snapshot(store, path if eligible else current, day if eligible else 3)


def test_empty_cutoff_is_an_error(tmp_path):
    path = write_graph(tmp_path, 1, ["rail", "leg"])
    with closing(Store(Config(data_dir=str(tmp_path / "data")))) as store:
        result = adapter.ingest(store, directory=path, since="")
        assert result.errors and "--since" in result.errors[0]
        assert store.all_nodes() == []


def test_in_place_refresh_during_read(tmp_path, monkeypatch):
    path = write_graph(tmp_path / "current", 3, ["rail", "leg"])
    older = write_graph(tmp_path / "incoming", 1, ["leg", "rail"])
    graph = json.loads(older.read_text(encoding="utf-8"))
    del graph["project"]["analyzedAt"]
    stamp = older.stat().st_mtime
    fstat = os.fstat
    refreshed = False

    def refresh_after_stat(fd):
        nonlocal refreshed
        info = fstat(fd)
        if not refreshed and os.path.samestat(info, path.stat()):
            refreshed = True
            path.write_text(json.dumps(graph), encoding="utf-8")
            os.utime(path, (stamp, stamp))
        return info

    with closing(Store(Config(data_dir=str(tmp_path / "data")))) as store:
        assert adapter.ingest(store, directory=path).created == 3
        with monkeypatch.context() as patch:
            patch.setattr(os, "fstat", refresh_after_stat)
            result = adapter.ingest(store, directory=path, since="2024-02-02")
        assert refreshed
        assert not result.errors
        assert (result.created, result.updated) == (0, 0)
        assert_snapshot(store, path, 3)


@pytest.mark.parametrize("since", [None, "2024-02-02"])
def test_verbose_import_redacts_token_in_graph_path(tmp_path, capsys, since):
    path = write_graph(tmp_path, 3, ["rail", "leg"])
    path = path.rename(path.with_name("knowledge-graph.json?token=demo-only"))
    with closing(Store(Config(data_dir=str(tmp_path / "data")))) as store:
        result = adapter.ingest(store, directory=str(path), since=since, verbose=True)
        assert not result.errors
        assert result.created == 3

    output = capsys.readouterr()
    assert "demo-only" not in output.out + output.err
    assert "knowledge-graph.json?token=[REDACTED]" in output.out


def graph_facts(store):
    """Compare imported fields and directed edges independently of store clocks."""
    fields = ("title", "type", "content", "domains", "extra", "prov_source", "prov_activity")
    nodes = {}
    edges = {}
    for node in store.all_nodes():
        nodes[node["id"]] = {field: node[field] for field in fields}
        for edge in store.edges_from(node["id"]):
            key = (edge["from_id"], edge["to_id"], edge["type"])
            edges[key] = (edge["weight"], edge["provenance"])
    return nodes, edges


@pytest.mark.parametrize("since", [None, "2024-02-02"])
@pytest.mark.parametrize("file_input", [False, True])
def test_adapter_matches_direct_import_on_existing_nodes_and_edges(tmp_path, since, file_input):
    first = write_graph(tmp_path / "first", 1, ["rail", "leg"])
    path = write_graph(tmp_path / "next", 3, ["leg", "rail"])
    graph = json.loads(path.read_text(encoding="utf-8"))
    graph["project"]["name"] = "sample"
    graph["nodes"][1].update(type="class", tags=["example"], languageNotes={"kind": "class"})
    graph["nodes"].append({"name": "missing id"})
    graph["edges"][1].update(type="imports", weight=0.8)
    graph["edges"].extend([
        {"source": "file:base.py", "target": "file:leg.py", "type": "contains"},
        {"source": "file:rail.py", "target": "file:leg.py", "type": "calls"},
    ])
    path.write_text(json.dumps(graph), encoding="utf-8")

    with (
        closing(Store(Config(data_dir=str(tmp_path / "direct")))) as direct,
        closing(Store(Config(data_dir=str(tmp_path / "adapted")))) as adapted,
    ):
        for store in (direct, adapted):
            assert ingest_understand_anything(store, first, limit=2).created == 2
        expected = ingest_understand_anything(direct, path)
        source = path if file_input else path.parent.parent
        actual = adapter.ingest(adapted, directory=source, since=since)
        assert actual == expected
        assert (actual.created, actual.updated, actual.skipped) == (1, 2, 1)
        assert graph_facts(adapted) == graph_facts(direct)


@pytest.mark.parametrize("since", [None, "2024-02-02"])
@pytest.mark.parametrize("direct", [False, True])
@pytest.mark.parametrize("existing", [2, 3])
def test_reimport_with_reserved_writer(tmp_path, since, direct, existing):
    first = write_graph(tmp_path / "first", 1, ["rail", "leg"])
    incoming = write_graph(tmp_path / "next", 3, ["leg", "rail"])
    with closing(Store(Config(data_dir=str(tmp_path / "data")))) as store:
        assert ingest_understand_anything(store, first, limit=existing).created == existing
        base = store.get_node_by_title("base")["id"]
        lock = lock_node(store, base, "editor")

        store.conn.execute("BEGIN IMMEDIATE")
        result = adapter.ingest(
            store, directory=incoming if direct else incoming.parent.parent, since=since
        )
        assert not result.errors
        assert (result.created, result.updated, result.skipped) == (3 - existing, existing, 0)
        assert store.peek_node(base)["extra"]["lock"] == lock
        assert_snapshot(store, incoming, 3)


@pytest.mark.parametrize("since", [None, "2024-02-02"])
def test_reimport_preserves_lock_acquired_after_lookup(tmp_path, monkeypatch, since):
    first = write_graph(tmp_path / "first", 1, ["rail", "leg"])
    path = write_graph(tmp_path / "next", 3, ["leg", "rail"])
    config = Config(data_dir=str(tmp_path / "data"))
    with closing(Store(config)) as store, closing(Store(config)) as other:
        assert adapter.ingest(store, directory=first).created == 3
        base = store.get_node_by_title("base")["id"]
        update = store.update_node
        lock = None

        def lock_then_update(node_id, **fields):
            nonlocal lock
            if node_id == base:
                lock = lock_node(other, base, "editor")
            update(node_id, **fields)

        monkeypatch.setattr(store, "update_node", lock_then_update)
        result = adapter.ingest(store, directory=path, since=since)
        assert not result.errors
        assert (result.created, result.updated) == (0, 3)
        assert lock and store.peek_node(base)["extra"]["lock"] == lock
        assert_snapshot(store, path, 3)


@pytest.mark.parametrize(
    "zone, analyzed, eligible",
    [
        ("Asia/Tokyo", "2024-02-03T00:30:00", False),
        ("America/Los_Angeles", "2024-02-02T16:30:00", True),
        ("Asia/Tokyo", "2024-02-03", True),
    ],
)
def test_cli_cutoff_for_local_export_times(tmp_path, zone, analyzed, eligible):
    # Without a git timestamp the exporter uses Store's local, offset-free updated_at.
    current = write_graph(tmp_path / "current", 3, ["rail", "leg"])
    incoming = write_graph(tmp_path / "incoming", 2, ["leg", "rail"])
    graph = json.loads(incoming.read_text(encoding="utf-8"))
    graph["project"]["analyzedAt"] = analyzed
    for edge in graph["edges"]:
        edge["weight"] = 0.2
    incoming.write_text(json.dumps(graph), encoding="utf-8")
    copied = datetime(2024, 2, 2 if eligible else 3, tzinfo=timezone.utc).timestamp()
    os.utime(incoming, (copied, copied))
    config = Config(data_dir=str(tmp_path / "data"))
    with closing(Store(config)) as store:
        assert adapter.ingest(store, directory=current).created == 3
        base = store.get_node_by_title("base")["id"]
        lock = lock_node(store, base, "editor")
        before = graph_facts(store)

    def cli(*args):
        result = subprocess.run(
            [sys.executable, "-m", "kindex.cli", *args, "--data-dir", config.data_dir],
            cwd=tmp_path, env={**os.environ, "TZ": zone},
            capture_output=True, text=True, timeout=15,
        )
        assert result.returncode == 0, result.stderr
        return result.stdout

    output = cli("ingest", "understand-anything", "--directory", str(incoming),
                 "--since", "2024-02-02")
    assert ("3 updated" if eligible else "3 skipped") in output
    path, day = (incoming, 2) if eligible else (current, 3)
    with closing(Store(config)) as store:
        assert store.peek_node(base)["extra"]["lock"] == lock
        if not eligible:
            assert graph_facts(store) == before
        assert_snapshot(store, path, day)
    shown = cli("show", base)
    assert f"**Source:** {path.resolve()}" in shown
    assert f"base version {day}" in shown


@pytest.mark.parametrize(
    "zone, copied", [("Asia/Tokyo", False), ("America/Los_Angeles", False), ("UTC", True)]
)
def test_cli_cutoff_for_sqlite_export_times(tmp_path, zone, copied):
    # With no Git timestamp, code-map exports can carry the schema's UTC
    # datetime('now') format, distinct from Store's local ISO timestamps.
    config = Config(data_dir=str(tmp_path / "target"))
    paths = {
        3: write_graph(tmp_path / "current", 3, ["rail", "leg"]),
        2: write_graph(tmp_path / "equal", 2, ["leg", "rail"]),
    }
    for day, hour, expected in [(3, 0, "3 created"), (2, 20, "3 skipped")]:
        stamp = datetime(2024, 2, day, hour, tzinfo=timezone.utc)
        path = paths[day]
        root = path.parent.parent
        with closing(Store(Config(data_dir=str(root / "source")))) as source:
            assert ingest_understand_anything(source, path).created == 3
            with source.conn:
                source.conn.execute(
                    "UPDATE nodes SET updated_at = datetime(?)", (stamp.isoformat(),)
                )
            graph = export_understand_anything(source)
        assert graph["project"]["analyzedAt"] == stamp.strftime("%Y-%m-%d %H:%M:%S")
        if day == 2:
            for edge in graph["edges"]:
                edge["source"], edge["target"] = edge["target"], edge["source"]
        path.write_text(json.dumps(graph), encoding="utf-8")
        mtime = stamp.replace(day=4) if copied else stamp
        os.utime(path, (mtime.timestamp(), mtime.timestamp()))

        result = subprocess.run(
            [sys.executable, "-m", "kindex.cli", "ingest", "understand-anything",
             "--directory", str(path if day == 3 else root), "--since", "2024-02-02",
             "--data-dir", config.data_dir],
            cwd=tmp_path, env={**os.environ, "TZ": zone},
            capture_output=True, text=True, timeout=15,
        )
        assert result.returncode == 0, result.stderr
        assert expected in result.stdout
        with closing(Store(config)) as target:
            assert_snapshot(target, paths[3], 3)


@pytest.mark.parametrize("mode", ["shared", "unfiltered", "filtered"])
def test_overlapping_imports_keep_content_and_file_path_together(tmp_path, monkeypatch, mode):
    paths = {day: write_graph(tmp_path / str(day), day, ["rail", "leg"]) for day in (1, 3, 4)}
    config = Config(data_dir=str(tmp_path / "data"))

    def ingest(store, day):
        if mode == "shared":
            return ingest_understand_anything(store, paths[day], limit=1)
        since = "2024-02-02" if mode == "filtered" else None
        return adapter.ingest(store, directory=paths[day], limit=1, since=since)

    with closing(Store(config)) as first, closing(Store(config)) as second:
        assert ingest_understand_anything(first, paths[1], limit=1).created == 1
        base = first.get_node_by_title("base")["id"]
        update = first.update_node
        visible = None

        def update_then_reimport(node_id, **fields):
            nonlocal visible
            update(node_id, **fields)
            # The other connection can write as soon as this update commits.
            visible = second.peek_node(node_id)
            result = ingest(second, 4)
            assert not result.errors
            assert (result.created, result.updated) == (0, 1)

        monkeypatch.setattr(first, "update_node", update_then_reimport)
        result = ingest(first, 3)
        assert not result.errors
        assert (result.created, result.updated) == (0, 1)
        for node, day in [(first.peek_node(base), 4), (visible, 3)]:
            assert node["content"] == f"base version {day}"
            assert node["prov_source"] == str(paths[day].resolve())
            assert node["extra"]["relative_path"] == f"v{day}/base.py"


def test_cli_cutoff_ignores_unrelated_marked_temp_directory(tmp_path):
    path = write_graph(tmp_path / "repo", 3, ["rail", "leg"])
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    (scratch / ".kindex-no-index").touch()
    config = Config(data_dir=str(tmp_path / "data"))

    for options, counts in [([], "3 created"), (["--since", "2024-02-02"], "3 updated")]:
        result = subprocess.run(
            [sys.executable, "-m", "kindex.cli", "ingest", "understand-anything",
             "--directory", str(path.parent.parent), "--data-dir", config.data_dir, *options],
            cwd=tmp_path, env={**os.environ, "TMPDIR": str(scratch)},
            capture_output=True, text=True, timeout=15,
        )
        assert result.returncode == 0, result.stderr
        assert counts in result.stdout
        assert str(path.resolve()) in result.stdout
        with closing(Store(config)) as store:
            assert_snapshot(store, path, 3)
        assert not list(config.data_path.rglob("knowledge-graph.json"))


@pytest.mark.parametrize("marked", ["repo", "data"])
def test_cutoff_still_refuses_marked_source_or_store(tmp_path, marked):
    path = write_graph(tmp_path / "repo", 3, ["rail", "leg"])
    config = Config(data_dir=str(tmp_path / "data"))
    with closing(Store(config)) as store:
        before = store.conn.total_changes
        (tmp_path / marked / ".kindex-no-index").touch()
        result = adapter.ingest(store, directory=path, since="2024-02-02")
        assert result.errors and "Content indexing is disabled" in result.errors[0]
        assert result.total == 0
        assert store.conn.total_changes == before


@pytest.mark.parametrize("since", [None, "2024-02-02"])
def test_failed_metadata_write_rolls_back_document(tmp_path, since):
    first = write_graph(tmp_path / "first", 1, ["rail", "leg"])
    incoming = write_graph(tmp_path / "next", 3, ["leg", "rail"])
    config = Config(data_dir=str(tmp_path / "data"))
    with closing(Store(config)) as store, closing(Store(config)) as reader:
        assert adapter.ingest(store, directory=first).created == 3
        before = graph_facts(reader)
        store.conn.execute(
            "CREATE TEMP TRIGGER reject_metadata BEFORE UPDATE OF extra ON nodes "
            "BEGIN SELECT RAISE(ABORT, 'metadata rejected'); END"
        )
        with pytest.raises(sqlite3.IntegrityError, match="metadata rejected"):
            adapter.ingest(store, directory=incoming, since=since)
        assert not store.conn.in_transaction
        assert graph_facts(reader) == before
        assert graph_facts(store) == before
        assert not list(config.data_path.rglob("knowledge-graph.json"))
        store.conn.execute("DROP TRIGGER reject_metadata")
        assert adapter.ingest(store, directory=incoming, since=since).updated == 3
        assert_snapshot(reader, incoming, 3)


@pytest.mark.parametrize("direct", [False, True])
def test_malformed_graph_retains_original_path_and_error(tmp_path, direct):
    path = write_graph(tmp_path / "repo", 3, ["rail", "leg"])
    path.write_text('{"nodes": [', encoding="utf-8")
    source = path if direct else path.parent.parent
    with closing(Store(Config(data_dir=str(tmp_path / "data")))) as store:
        before = store.conn.total_changes
        expected = ingest_understand_anything(store, source)
        assert expected.errors[0].startswith(f"Invalid JSON in {path.resolve()}:")
        result = adapter.ingest(store, directory=source, since="2024-02-02")
        assert result == expected
        assert store.conn.total_changes == before


@pytest.mark.parametrize("mode", ["shared", "filtered"])
def test_eligible_import_upgrades_legacy_kin_file(tmp_path, mode):
    path = write_graph(tmp_path, 3, ["rail", "leg"])
    kin = tmp_path / ".kin"
    kin.write_text("name: sample\n", encoding="utf-8")
    config = Config(data_dir=str(kin / "local" / "kindex"))
    with closing(Store(config)) as store:
        if mode == "shared":
            result = ingest_understand_anything(store, tmp_path)
        else:
            result = adapter.ingest(store, directory=tmp_path, since="2024-02-02")
        assert not result.errors
        assert (result.created, result.updated) == (3, 0)
        assert_snapshot(store, path, 3)
        assert (kin / "config").read_text(encoding="utf-8") == "name: sample\n"
        assert "local/" in (kin / ".gitignore").read_text(encoding="utf-8").splitlines()
        assert config.active_profile is None
        assert store.get_meta("kin_profile") is None


@pytest.mark.parametrize("day", [1, 2])
def test_excluded_import_leaves_legacy_kin_file_untouched(tmp_path, day):
    path = write_graph(tmp_path, day, ["leg", "rail"])
    kin = tmp_path / ".kin"
    kin.write_text("name: sample\n", encoding="utf-8")
    with closing(Store(Config(data_dir=str(kin / "local" / "kindex")))) as store:
        result = adapter.ingest(store, directory=path, since="2024-02-02")
        assert not result.errors
        assert (result.created, result.updated, result.skipped) == (0, 0, 3)
        assert kin.read_text(encoding="utf-8") == "name: sample\n"


@pytest.mark.parametrize("mode", ["shared", "unfiltered", "filtered"])
def test_file_path_change_is_logged_on_reimport(tmp_path, mode):
    path = write_graph(tmp_path, 3, ["rail", "leg"])
    with closing(Store(Config(data_dir=str(tmp_path / "data")))) as store:
        assert ingest_understand_anything(store, path, limit=1).created == 1
        graph = json.loads(path.read_text(encoding="utf-8"))
        graph["nodes"][0]["filePath"] = "moved/base.py"
        path.write_text(json.dumps(graph), encoding="utf-8")

        if mode == "shared":
            result = ingest_understand_anything(store, path, limit=1)
        else:
            since = "2024-02-02" if mode == "filtered" else None
            result = adapter.ingest(store, directory=path, limit=1, since=since)
        assert not result.errors
        assert (result.created, result.updated) == (0, 1)
        base = store.get_node_by_title("base")
        assert base["extra"]["relative_path"] == "moved/base.py"
        updates = [e for e in store.recent_activity() if e["action"] == "update_node"]
        assert len(updates) == 1
        assert updates[0]["target_id"] == base["id"]
        assert updates[0]["details"]["fields"] == [
            "title", "content", "domains", "extra", "prov_source",
        ]


def test_same_graph_path_rechecks_snapshot_and_cutoff(tmp_path):
    path = write_graph(tmp_path / "repo", 3, ["rail", "leg"])
    replacement = write_graph(tmp_path / "replacement", 2, ["leg", "rail"])
    with closing(Store(Config(data_dir=str(tmp_path / "data")))) as store:
        assert adapter.ingest(store, directory=path, since="2024-02-02").created == 3
        replacement.replace(path)
        before = store.conn.total_changes
        result = adapter.ingest(store, directory=path, since="2024-02-02")
        assert not result.errors
        assert (result.created, result.updated, result.skipped) == (0, 0, 3)
        assert store.conn.total_changes == before
        assert_snapshot(store, path, 3)

        result = adapter.ingest(store, directory=path, since="2024-02-01")
        assert not result.errors
        assert (result.created, result.updated, result.skipped) == (0, 3, 0)
        assert_snapshot(store, path, 2)


@pytest.mark.parametrize(
    "since", [None, "2024-02-02"], ids=["unfiltered_reimport", "eligible_reimport"]
)
@pytest.mark.parametrize("reserved_writer", [False, True])
def test_reimport_restores_search_visibility_like_direct_import(tmp_path, since, reserved_writer):
    first = write_graph(tmp_path / "first", 1, ["rail", "leg"])
    incoming = write_graph(tmp_path / "next", 3, ["leg", "rail"])

    def visible_base(store):
        hits = hybrid_search(store, "base", expand_graph=False, use_vectors=False)
        return [node["content"] for node in hits if node["title"] == "base"]

    with (
        closing(Store(Config(data_dir=str(tmp_path / "direct")))) as direct,
        closing(Store(Config(data_dir=str(tmp_path / "adapted")))) as adapted,
    ):
        for store in (direct, adapted):
            assert ingest_understand_anything(store, first).created == 3
            base = store.get_node_by_title("base")
            store.edit_node(base["id"], expires="2024-02-02")
            assert visible_base(store) == []
            if reserved_writer:
                store.conn.execute("BEGIN IMMEDIATE")

        expected = ingest_understand_anything(direct, incoming)
        actual = adapter.ingest(adapted, directory=incoming, since=since)
        assert actual == expected
        assert not actual.errors
        assert (actual.created, actual.updated, actual.skipped) == (0, 3, 0)
        assert visible_base(direct) == ["base version 3"]
        assert visible_base(adapted) == ["base version 3"]
        assert graph_facts(adapted) == graph_facts(direct)
        assert_snapshot(adapted, incoming, 3)


@pytest.mark.parametrize("mode", ["shared", "unfiltered", "filtered"])
def test_refresh_replaces_summary_and_metadata_in_one_update(tmp_path, mode):
    first = write_graph(tmp_path / "first", 1, ["rail", "leg"])
    incoming = write_graph(tmp_path / "next", 3, ["leg", "rail"])
    graph = json.loads(incoming.read_text(encoding="utf-8"))
    graph["nodes"][0].update(
        summary="Reinforced footing", languageNotes={"password": "example-only"}
    )
    incoming.write_text(json.dumps(graph), encoding="utf-8")

    with closing(Store(Config(data_dir=str(tmp_path / "data")))) as store:
        assert ingest_understand_anything(store, first, limit=1).created == 1
        base = store.get_node_by_title("base")["id"]
        store.edit_node(base, content="Timber foundation", expires="2024-02-02")
        assert [n["id"] for n in store.fts_search("timber")] == [base]
        # Observe row changes, including intermediate versions inside a transaction.
        store.conn.execute("CREATE TEMP TABLE refreshes (content, extra, source)")
        store.conn.execute(
            "CREATE TEMP TRIGGER record_refresh AFTER UPDATE OF content, extra ON nodes "
            "BEGIN INSERT INTO refreshes VALUES (NEW.content, NEW.extra, NEW.prov_source); END"
        )

        if mode == "shared":
            result = ingest_understand_anything(store, incoming, limit=1)
        else:
            since = "2024-02-02" if mode == "filtered" else None
            result = adapter.ingest(store, directory=incoming, since=since, limit=1)
        assert not result.errors
        assert (result.created, result.updated, result.skipped) == (0, 1, 0)
        refreshes = store.conn.execute("SELECT * FROM refreshes").fetchall()
        assert len(refreshes) == 1
        refresh = refreshes[0]
        assert refresh["content"] == "Reinforced footing"
        assert refresh["source"] == str(incoming.resolve())
        extra = json.loads(refresh["extra"])
        assert extra["relative_path"] == "v3/base.py"
        assert extra["language_notes"] == {"password": "[REDACTED]"}
        assert "expires" not in extra
        store.check_fts_integrity()
        assert store.fts_search("timber") == []
        hits = hybrid_search(store, "footing", expand_graph=False, use_vectors=False)
        assert [(n["id"], n["content"]) for n in hits] == [(base, "Reinforced footing")]


@pytest.mark.parametrize("since", [None, "2024-02-02"])
def test_refresh_keeps_lock_committed_during_metadata_read(tmp_path, monkeypatch, since):
    first = write_graph(tmp_path / "first", 1, ["rail", "leg"])
    incoming = write_graph(tmp_path / "next", 3, ["leg", "rail"])
    config = Config(data_dir=str(tmp_path / "data"))
    with closing(Store(config)) as store, closing(Store(config)) as other:
        assert ingest_understand_anything(store, first).created == 3
        base = store.get_node_by_title("base")["id"]
        store.edit_node(base, expires="2024-02-02")
        peek = store.peek_node
        lock = None

        def read_then_lock(node_id):
            nonlocal lock
            node = peek(node_id)
            if node_id == base and lock is None:
                lock = lock_node(other, base, "editor")
            return node

        monkeypatch.setattr(store, "peek_node", read_then_lock)
        result = adapter.ingest(store, directory=incoming, since=since)
        assert not result.errors
        assert (result.created, result.updated) == (0, 3)
        extra = other.peek_node(base)["extra"]
        assert lock and extra["lock"] == lock
        assert "expires" not in extra
        updates = [entry["target_id"] for entry in other.recent_activity()
                   if entry["action"] == "update_node"]
        assert updates.count(base) == 1
        assert_snapshot(other, incoming, 3)
        assert not store.conn.in_transaction


@pytest.mark.parametrize(
    "marked_temp", [False, True], ids=["default_temp", "marked_temp_with_writable_store"]
)
@pytest.mark.parametrize("direct", [False, True])
def test_existing_writable_store_needs_no_new_directory_entries(
    tmp_path, monkeypatch, direct, marked_temp,
):
    first = write_graph(tmp_path / "first", 1, ["rail", "leg"])
    incoming = write_graph(tmp_path / "next", 3, ["leg", "rail"])
    if marked_temp:
        scratch = tmp_path / "scratch"
        scratch.mkdir()
        (scratch / ".kindex-no-index").touch()
        monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    config = Config(data_dir=str(tmp_path / "data"))
    with closing(Store(config)) as store:
        assert ingest_understand_anything(store, first).created == 3
        entries = set(config.data_path.iterdir())
        assert store.db_path.with_name(store.db_path.name + "-wal") in entries

        # Model a directory that permits writing existing files but denies
        # creation of subdirectories, without changing filesystem permissions.
        mkdir = os.mkdir

        def restricted_mkdir(path, *args, **kwargs):
            if os.path.dirname(path) == str(config.data_path):
                raise PermissionError("cannot create a directory in the data directory")
            return mkdir(path, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(os, "mkdir", restricted_mkdir)
            result = adapter.ingest(
                store, directory=incoming if direct else incoming.parent.parent, since="2024-02-02"
            )
        assert not result.errors
        assert (result.created, result.updated, result.skipped) == (0, 3, 0)
        assert set(config.data_path.iterdir()) == entries
        assert_snapshot(store, incoming, 3)


@pytest.mark.parametrize("legacy", [False, True])
def test_eligible_empty_export_does_not_initialize_store(tmp_path, legacy):
    with closing(Store(Config(data_dir=str(tmp_path / "source")))) as source:
        graph = export_understand_anything(source)
    assert graph["nodes"] == [] and graph["edges"] == []
    path = tmp_path / "knowledge-graph.json"
    path.write_text(json.dumps(graph), encoding="utf-8")
    stamp = datetime(2024, 2, 3, tzinfo=timezone.utc).timestamp()
    os.utime(path, (stamp, stamp))
    kin = tmp_path / ".kin"
    if legacy:
        kin.write_text("name: sample\n", encoding="utf-8")
    data = kin / "local" / "kindex" if legacy else tmp_path / "data"
    with closing(Store(Config(data_dir=str(data)))) as store:
        result = adapter.ingest(store, directory=path, since="2024-02-02")
        assert not result.errors
        assert (result.created, result.updated, result.skipped) == (0, 0, 0)
        assert not data.exists()
        if legacy:
            assert kin.read_text(encoding="utf-8") == "name: sample\n"


def test_interrupted_import_leaves_no_graph_copy_on_disk(tmp_path):
    path = write_graph(tmp_path / "repo", 3, ["rail", "leg"])
    config = Config(data_dir=str(tmp_path / "data"))
    with closing(Store(config)) as store:
        assert store.all_nodes() == []
        entries = set(config.data_path.rglob("*"))
        # Exit immediately after the first committed node, without unwinding
        # Python context managers, as on abrupt process termination.
        child = subprocess.run(
            [sys.executable, "-c", """
import os
import sys
from kindex.adapters.understand_anything import adapter
from kindex.config import Config
from kindex.store import Store

class InterruptedStore(Store):
    def add_node(self, **fields):
        super().add_node(**fields)
        os._exit(73)

store = InterruptedStore(Config(data_dir=sys.argv[1]))
adapter.ingest(store, directory=sys.argv[2], since="2024-02-02")
""", config.data_dir, str(path)],
            cwd=tmp_path, capture_output=True, text=True, timeout=15,
        )
        assert child.returncode == 73, child.stderr
        assert [n["title"] for n in store.all_nodes()] == ["base"]
        assert set(config.data_path.rglob("*")) == entries
        result = adapter.ingest(store, directory=path, since="2024-02-02")
        assert not result.errors
        assert (result.created, result.updated) == (2, 1)
        assert_snapshot(store, path, 3)
        assert set(config.data_path.rglob("*")) == entries


@pytest.mark.parametrize("since", [None, "2024-02-02"])
def test_document_refresh_merges_reserved_metadata_via_store(tmp_path, monkeypatch, since):
    first = write_graph(tmp_path / "first", 1, ["rail", "leg"])
    incoming = write_graph(tmp_path / "next", 3, ["leg", "rail"])
    config = Config(data_dir=str(tmp_path / "data"))
    with closing(Store(config)) as store, closing(Store(config)) as other:
        assert ingest_understand_anything(store, first).created == 3
        base = store.get_node_by_title("base")["id"]
        atomic_update = store.atomic_extra_update
        connection = store.conn
        refreshed = []

        def acquire_before_merge(node_id, mutator, *, _node_fields):
            assert store.conn is connection
            assert _node_fields["prov_source"] == str(incoming.resolve())
            if node_id == base:
                lock_node(other, base, "editor")
            merged = atomic_update(node_id, mutator, _node_fields=_node_fields)
            assert store.conn is connection
            assert merged["relative_path"].startswith("v3/")
            refreshed.append(node_id)
            return merged

        monkeypatch.setattr(store, "atomic_extra_update", acquire_before_merge)
        result = adapter.ingest(store, directory=incoming, since=since)
        assert not result.errors
        assert (result.created, result.updated) == (0, 3)
        assert sorted(refreshed) == sorted(n["id"] for n in store.all_nodes())
        assert other.peek_node(base)["extra"]["lock"]["agent"] == "editor"
        assert_snapshot(other, incoming, 3)


@pytest.mark.parametrize("since", [None, "2024-02-02"])
def test_refresh_records_access_like_the_path_importer(tmp_path, since):
    path = write_graph(tmp_path, 3, ["rail", "leg"])
    with closing(Store(Config(data_dir=str(tmp_path / "data")))) as store:
        assert ingest_understand_anything(store, path).created == 3
        old = "2000-01-01T00:00:00"
        with store.conn:
            store.conn.execute("UPDATE nodes SET last_accessed = ?", (old,))
        assert adapter.ingest(store, directory=path, since=since).updated == 3
        assert all(node["last_accessed"] > old for node in store.all_nodes())


def test_failed_refresh_preserves_an_existing_writer_transaction(tmp_path):
    first = write_graph(tmp_path / "first", 1, ["rail", "leg"])
    incoming = write_graph(tmp_path / "incoming", 3, ["leg", "rail"])
    with closing(Store(Config(data_dir=str(tmp_path / "data")))) as store:
        assert ingest_understand_anything(store, first).created == 3
        conn = store.conn
        conn.execute(
            "CREATE TEMP TRIGGER reject_refresh BEFORE UPDATE OF extra ON nodes "
            "BEGIN SELECT RAISE(ABORT, 'refresh rejected'); END"
        )
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("UPDATE nodes SET intent = 'pending' WHERE title = 'rail'")
        with pytest.raises(sqlite3.IntegrityError, match="refresh rejected"):
            adapter.ingest(store, directory=incoming, since="2024-02-02")
        assert store.conn is conn and conn.in_transaction
        assert store.get_node_by_title("rail")["intent"] == "pending"
        assert_snapshot(store, first, 1)
        conn.rollback()


@pytest.mark.parametrize("since", [None, "2024-02-02"])
def test_eligible_import_keeps_lock_if_another_writer_creates_base_first(
    tmp_path, monkeypatch, since,
):
    first = write_graph(tmp_path / "first", 1, ["rail", "leg"])
    incoming = write_graph(tmp_path / "incoming", 3, ["leg", "rail"])
    config = Config(data_dir=str(tmp_path / "data"))
    with closing(Store(config)) as store, closing(Store(config)) as other:
        peek = store.peek_node
        lock = None

        def peek_then_create(node_id):
            nonlocal lock
            node = peek(node_id)
            if lock is None:
                # A second importer commits base after the first lookup misses.
                assert node is None
                assert adapter.ingest(other, directory=first, limit=1).created == 1
                lock = lock_node(other, node_id, "editor")
            return node

        monkeypatch.setattr(store, "peek_node", peek_then_create)
        result = adapter.ingest(store, directory=incoming, since=since)
        assert not result.errors
        base = other.get_node_by_title("base")
        assert lock and base["extra"]["lock"] == lock
        assert (result.created, result.updated, result.skipped) == (2, 1, 0)
        actions = [e["action"] for e in other.recent_activity() if e["target_id"] == base["id"]]
        assert actions.count("add_node") == actions.count("update_node") == 1
        assert_snapshot(other, incoming, 3)
        assert not store.conn.in_transaction


@pytest.mark.parametrize("reserved_writer", [False, True])
def test_interrupted_creation_releases_only_its_own_writer(tmp_path, monkeypatch, reserved_writer):
    path = write_graph(tmp_path, 3, ["rail", "leg"])
    config = Config(data_dir=str(tmp_path / "data"))
    with closing(Store(config)) as store, closing(Store(config, sqlite_timeout=0)) as other:
        conn = store.conn
        assert other.all_nodes() == []
        if reserved_writer:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("INSERT INTO meta (key, value) VALUES ('caller', 'pending')")

        def interrupt_insert(**fields):
            # A second writer cannot slip in after the final absence check.
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                other.conn.execute("BEGIN IMMEDIATE")
            raise InterruptedError("before insert")

        monkeypatch.setattr(store, "add_node", interrupt_insert)
        with pytest.raises(InterruptedError, match="before insert"):
            adapter.ingest(store, directory=path, since="2024-02-02")
        assert conn.in_transaction is reserved_writer
        if reserved_writer:
            assert store.get_meta("caller") == "pending"
            assert other.get_meta("caller") is None
            conn.rollback()
        assert adapter.ingest(other, directory=path, since="2024-02-02").created == 3
        assert_snapshot(store, path, 3)


@pytest.mark.parametrize("direct", [False, True])
def test_cutoff_protects_a_partial_import_before_creating_the_missing_branch(tmp_path, direct):
    current = write_graph(tmp_path / "current", 3, ["rail", "leg"])
    with closing(Store(Config(data_dir=str(tmp_path / "data")))) as store:
        assert ingest_understand_anything(store, current, limit=2).created == 2
        before = graph_facts(store)
        changes = store.conn.total_changes

        for day in (1, 2):
            older = write_graph(tmp_path / str(day), day, ["leg", "rail"])
            result = adapter.ingest(
                store, directory=older if direct else older.parent.parent,
                since="2024-02-02", limit=2,
            )
            assert not result.errors
            assert (result.created, result.updated, result.skipped) == (0, 0, 2)
            assert store.conn.total_changes == changes
            assert graph_facts(store) == before

        result = adapter.ingest(
            store, directory=current if direct else current.parent.parent, since="2024-02-02",
        )
        assert not result.errors
        assert (result.created, result.updated, result.skipped) == (1, 2, 0)
        assert_snapshot(store, current, 3)


@pytest.mark.parametrize("since", [None, "2024-02-02"])
def test_refresh_replaces_document_metadata_but_keeps_the_live_lock(tmp_path, since):
    first = write_graph(tmp_path / "first", 1, ["rail", "leg"])
    incoming = write_graph(tmp_path / "incoming", 3, ["leg", "rail"])
    with (
        closing(Store(Config(data_dir=str(tmp_path / "direct")))) as direct,
        closing(Store(Config(data_dir=str(tmp_path / "adapted")))) as adapted,
    ):
        for store in (direct, adapted):
            assert ingest_understand_anything(store, first).created == 3
            base = store.get_node_by_title("base")["id"]
            store.edit_node(base, expires="2024-02-02")
            store.atomic_extra_update(base, lambda extra: extra.update({"old_annotation": "v1"}))

        direct_lock = lock_node(direct, base, "editor")
        lock = lock_node(adapted, base, "editor")
        expected = ingest_understand_anything(direct, incoming)
        result = adapter.ingest(adapted, directory=incoming, since=since)
        assert not result.errors
        assert result == expected
        assert (result.created, result.updated, result.skipped) == (0, 3, 0)
        for store, held_lock in ((direct, direct_lock), (adapted, lock)):
            document = store.peek_node(base)["extra"]
            assert "expires" not in document and "old_annotation" not in document
            assert document == {
                "source": "understand-anything",
                "source_id": "file:base.py",
                "source_type": "file",
                "relative_path": "v3/base.py",
                "complexity": 1,
                "project": "",
                "language_notes": {},
                "lock": held_lock,
            }
        hits = hybrid_search(adapted, "base", expand_graph=False, use_vectors=False)
        assert [(n["id"], n["content"]) for n in hits] == [(base, "base version 3")]
        assert_snapshot(adapted, incoming, 3)


@pytest.mark.parametrize("marked_temp", [False, True])
def test_only_admitted_snapshots_reach_the_shared_importer(tmp_path, monkeypatch, marked_temp):
    from kindex import code_map

    scratch = tmp_path / "scratch"
    scratch.mkdir()
    if marked_temp:
        (scratch / ".kindex-no-index").touch()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    old = write_graph(tmp_path / "old", 2, ["leg", "rail"])
    current = write_graph(tmp_path / "new", 3, ["rail", "leg"])
    calls = []

    def record_import(writer, source, **kwargs):
        assert writer is store
        calls.append(source)
        return ingest_understand_anything(writer, source, **kwargs)

    monkeypatch.setattr(code_map, "ingest_understand_anything", record_import)
    with closing(Store(Config(data_dir=str(tmp_path / "data")))) as store:
        peek = store.peek_node

        def check_before_lookup(node_id):
            # Both imports must use the actual source path for provenance.
            assert calls
            assert calls[-1] in (old, current.resolve())
            return peek(node_id)

        monkeypatch.setattr(store, "peek_node", check_before_lookup)
        assert adapter.ingest(store, directory=old, since="2024-02-02").skipped == 3
        assert not calls
        assert adapter.ingest(store, directory=old).created == 3
        assert calls == [old]
        result = adapter.ingest(store, directory=current.parent.parent, since="2024-02-02")
        assert not result.errors
        assert (result.created, result.updated, result.skipped) == (0, 3, 0)
        assert calls == [old, current.resolve()]
        assert old.exists() and current.exists()
        assert_snapshot(store, current, 3)


@pytest.mark.parametrize("marked_temp", [False, True])
def test_exit_before_first_node_lookup_leaves_no_graph_copy(tmp_path, marked_temp):
    path = write_graph(tmp_path / "repo", 3, ["rail", "leg"])
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    if marked_temp:
        (scratch / ".kindex-no-index").touch()
    config = Config(data_dir=str(tmp_path / "data"))
    with closing(Store(config)) as store:
        assert store.all_nodes() == []
        entries = set(scratch.rglob("*")) | set(config.data_path.rglob("*"))
        child = subprocess.run(
            [sys.executable, "-c", """
import os
import sys
from kindex import code_map
from kindex.adapters.understand_anything import adapter
from kindex.config import Config
from kindex.store import Store

# Stop during projection, before the first lookup can run any cleanup.
code_map._ua_kindex_id = lambda source_id: os._exit(73)
store = Store(Config(data_dir=sys.argv[1]))
adapter.ingest(store, directory=sys.argv[2], since="2024-02-02")
""", config.data_dir, str(path)],
            cwd=tmp_path, env={**os.environ, "TMPDIR": str(scratch)},
            capture_output=True, text=True, timeout=15,
        )
        assert child.returncode == 73, child.stderr
        assert set(scratch.rglob("*")) | set(config.data_path.rglob("*")) == entries
        assert store.all_nodes() == []
        assert adapter.ingest(store, directory=path, since="2024-02-02").created == 3
        assert_snapshot(store, path, 3)
