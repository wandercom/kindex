"""Regression coverage for the Understand-Anything snapshot date filter."""

import json
import os
import random
from contextlib import closing
from datetime import datetime, timezone

import pytest

from kindex.adapters.understand_anything import adapter
from kindex.config import Config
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
            result = adapter.ingest(
                store, directory=path if direct else path.parent.parent, since="2024-02-02"
            )
            assert not result.errors
            assert (result.created, result.updated) == (created, 0)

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
