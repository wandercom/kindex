"""CSV bibliography membership must survive ID collisions and retries."""

import random
import runpy
import shutil
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Barrier

import pytest

from kindex.archive import archive_dir, archive_nodes, restore_node
from kindex.config import Config
from kindex.store import Store


PAIRS = (
    ("Ink Map", "Ink-Map"),
    ("The Hollow Library Beneath the Quiet Sea I", "The Hollow Library Beneath the Quiet Sea II"),
    ("Ink Map", "Ink Maps"),
)


def check_rows(store, expected):
    nodes = store.all_nodes(limit=len(expected) + 1)
    rows = sorted((node["title"], node["content"]) for node in nodes)
    assert rows == sorted(expected.items())


def exercise_bibliography(tmp_path, seed):
    adapter = load_adapter()
    rng = random.Random(seed)
    actions = rng.choices(("pair", "single", "read", "reopen"), weights=(4, 3, 2, 1), k=50)

    for index, pair in enumerate(PAIRS):
        # Split the 50 actions across three independent pairs of stores.
        sequence = actions[index::len(PAIRS)]
        for reverse in (False, True):
            directory = tmp_path / f"{index}-{reverse}"
            store = Store(Config(data_dir=str(directory)))
            expected = {}
            path = tmp_path / "books.csv"
            try:
                for step, action in enumerate(["pair", "pair", *sequence, "reopen"]):
                    if action == "reopen":
                        store.close()
                        copy = tmp_path / f"{index}-{reverse}-{step}"
                        shutil.copytree(directory, copy)
                        directory = copy
                        store = Store(Config(data_dir=str(directory)))
                    elif action != "read":
                        titles = pair[::-1] if reverse else pair
                        if action == "single":
                            titles = titles[:1]
                        contents = {
                            t: f"leaf {pair.index(t)}" if action == "pair" else "revised"
                            for t in titles
                        }
                        path.write_text(
                            "title,content\n" + "".join(f"{t},{contents[t]}\n" for t in titles),
                            encoding="utf-8",
                        )
                        result = adapter.ingest(store, path=str(path))
                        created = sum(t not in expected for t in titles)
                        assert not result.errors
                        assert (result.created, result.updated, result.skipped) == (
                            created, 0, len(titles) - created
                        )
                        for title in titles:
                            expected.setdefault(title, contents[title])
                    check_rows(store, expected)
                    check_rows(store, expected)
            finally:
                store.close()


def test_csv_bibliography(tmp_path):
    for seed in range(10):
        directory = tmp_path / str(seed)
        directory.mkdir()
        exercise_bibliography(directory, seed)


def load_adapter():
    template = Path(__file__).resolve().parents[1] / "examples" / "adapter-template"
    return runpy.run_path(str(template / "kindex_adapter_csv.py"))["adapter"]


def test_graph_backup_in_archive_directory(tmp_path):
    adapter = load_adapter()
    config = Config(data_dir=str(tmp_path))
    path = tmp_path / "books.csv"
    path.write_text("title,content\nInk Map,leaf\nInk Maps,leaf\n", encoding="utf-8")
    with closing(Store(config)) as store:
        with closing(sqlite3.connect(archive_dir(config) / "graph-backup.db")) as backup:
            store.conn.backup(backup)
        for counts in [(2, 0, 0), (0, 0, 2)]:
            result = adapter.ingest(store, path=str(path))
            assert not result.errors
            assert (result.created, result.updated, result.skipped) == counts
            check_rows(store, {"Ink Map": "leaf", "Ink Maps": "leaf"})


def test_retry_after_archive(tmp_path):
    adapter = load_adapter()
    config = Config(data_dir=str(tmp_path))
    store = Store(config)
    path = tmp_path / "books.csv"
    try:
        path.write_text("title,content\nInk Map,first\nInk-Map,second\n")
        assert adapter.ingest(store, path=str(path)).created == 2
        assert archive_nodes(config, store, ["csv-ink-map"]) == 1
        path.write_text("title,content\nInk-Map,revised\n")
        result = adapter.ingest(store, path=str(path))
        assert (result.created, result.updated, result.skipped) == (0, 0, 1)
        assert restore_node(config, store, "csv-ink-map")
        check_rows(store, {"Ink Map": "first", "Ink-Map": "second"})
    finally:
        store.close()


@pytest.mark.parametrize("first,second", [
    ("fictionalA", "fictionalB"),
    ("[REDACTED]", "fictionalA"),
    ("fictionalA", "[REDACTED]"),
])
def test_redacted_titles_retry(tmp_path, first, second):
    adapter = load_adapter()
    store = Store(Config(data_dir=str(tmp_path)))
    path = tmp_path / "books.csv"
    prefix = "Notes on the history of imaginary waterways password="
    path.write_text(f"title,content\n{prefix}{first},one\n{prefix}{second},two\n")
    try:
        for counts in [(2, 0, 0), (0, 0, 2)]:
            result = adapter.ingest(store, path=str(path))
            assert not result.errors
            assert (result.created, result.updated, result.skipped) == counts
            nodes = store.all_nodes()
            assert sorted(n["content"] for n in nodes) == ["one", "two"]
            assert all(n["title"] == prefix + "[REDACTED]" for n in nodes)
            assert all("fictional" not in n["id"] for n in nodes)
    finally:
        store.close()


def test_retry_legacy_redacted_title(tmp_path):
    prefix = "Notes on the history of imaginary waterways password="
    title = prefix + "fictionalA"
    path = tmp_path / "books.csv"
    path.write_text(f"title,content\n{title},leaf\n", encoding="utf-8")
    store = Store(Config(data_dir=str(tmp_path)))
    try:
        # The original adapter supplied a truncated ID and Store redacted the title.
        legacy_id = "csv-" + title.lower().replace(" ", "-")[:40]
        store.add_node(title, "leaf", node_id=legacy_id,
                       prov_activity="csv-ingest", prov_source=str(path))
        result = load_adapter().ingest(store, path=str(path))
        assert not result.errors
        assert (result.created, result.updated, result.skipped) == (0, 0, 1)
        check_rows(store, {prefix + "[REDACTED]": "leaf"})
    finally:
        store.close()


def test_concurrent_csv_imports(tmp_path):
    adapter = load_adapter()
    config = Config(data_dir=str(tmp_path))
    store = Store(config)
    store.add_node("Ink Map", "first", node_id="csv-ink-map")
    ready = Barrier(2)

    def ingest(title):
        path = tmp_path / f"{title}.csv"
        path.write_text(f"title,content\n{title},{title}\n")
        writer = Store(config)
        try:
            writer.conn.execute("SELECT 1")
            ready.wait(timeout=5)
            return adapter.ingest(writer, path=str(path))
        finally:
            writer.close()

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(ingest, ["Ink-Map", "Ink Map 2"]))
        assert [r.created for r in results] == [1, 1]
        check_rows(store, {"Ink Map": "first", "Ink-Map": "Ink-Map", "Ink Map 2": "Ink Map 2"})
    finally:
        store.close()


def test_shared_prefix_lookup_count(tmp_path):
    adapter = load_adapter()
    store = Store(Config(data_dir=str(tmp_path)))
    path = tmp_path / "books.csv"
    titles = ["The Hollow Library Beneath the Quiet Sea " + str(i) for i in range(750)]
    path.write_text("title,content\n" + "".join(f"{t},{i}\n" for i, t in enumerate(titles)))
    queries = []

    def trace(sql):
        if sql.lstrip().upper().startswith("SELECT") and "FROM NODES" in sql.upper():
            queries.append(sql)

    try:
        store.conn.set_trace_callback(trace)
        for counts in [(750, 0, 0), (0, 0, 750)]:
            queries.clear()
            result = adapter.ingest(store, path=str(path), limit=750)
            assert (result.created, result.updated, result.skipped) == counts
            assert len(queries) <= 4 * len(titles)
            check_rows(store, {t: str(i) for i, t in enumerate(titles)})
    finally:
        store.close()


def test_retry_across_legacy_suffix_gap(tmp_path):
    store = Store(Config(data_dir=str(tmp_path)))
    path = tmp_path / "books.csv"
    path.write_text("title,content\nInk-Map,revised\n")
    try:
        store.add_node("Ink-Map", "second", node_id="csv-ink-map-2", prov_activity="csv-ingest")
        result = load_adapter().ingest(store, path=str(path))
        assert (result.created, result.updated, result.skipped) == (0, 0, 1)
        check_rows(store, {"Ink-Map": "second"})
    finally:
        store.close()


def test_retry_after_collision_title_edit(tmp_path):
    adapter = load_adapter()
    path = tmp_path / "books.csv"
    path.write_text("title,content\nInk Map,first\nInk-Map,second\n", encoding="utf-8")
    with closing(Store(Config(data_dir=str(tmp_path)))) as store:
        assert adapter.ingest(store, path=str(path)).created == 2
        node_id = next(n["id"] for n in store.all_nodes() if n["title"] == "Ink-Map")
        store.edit_node(node_id, title="Revised")

        path.write_text("title,content\nInk-Map,second\nNext,third\n", encoding="utf-8")
        for counts in [(1, 0, 1), (0, 0, 2)]:
            result = adapter.ingest(store, path=str(path))
            assert not result.errors
            assert (result.created, result.updated, result.skipped) == counts
            check_rows(store, {"Ink Map": "first", "Revised": "second", "Next": "third"})


@pytest.mark.parametrize("revised", ["Revised", "INK MAP"])
def test_retry_after_slug_owner_edit(tmp_path, revised):
    adapter = load_adapter()
    config = Config(data_dir=str(tmp_path))
    path = tmp_path / "books.csv"
    path.write_text("title,content\nInk Map,first\nInk-Map,second\n", encoding="utf-8")
    with closing(Store(config)) as store:
        assert adapter.ingest(store, path=str(path)).created == 2
        store.edit_node("csv-ink-map", title=revised)

    with closing(Store(config)) as store:
        result = adapter.ingest(store, path=str(path))
        assert not result.errors
        assert (result.created, result.updated, result.skipped) == (0, 0, 2)
        check_rows(store, {revised: "first", "Ink-Map": "second"})
        assert archive_nodes(config, store, ["csv-ink-map"]) == 1
        result = adapter.ingest(store, path=str(path))
        assert (result.created, result.updated, result.skipped) == (0, 0, 2)
        assert restore_node(config, store, "csv-ink-map")
        check_rows(store, {revised: "first", "Ink-Map": "second"})


def test_retry_after_legacy_slug_owner_edit(tmp_path):
    path = tmp_path / "books.csv"
    path.write_text("title,content\nInk Map,first\nInk-Map,second\n", encoding="utf-8")
    with closing(Store(Config(data_dir=str(tmp_path)))) as store:
        store.add_node("Ink Map", "first", node_id="csv-ink-map", prov_activity="csv-ingest")
        store.edit_node("csv-ink-map", title="Revised")
        result = load_adapter().ingest(store, path=str(path))
        assert (result.created, result.updated, result.skipped) == (1, 0, 1)
        check_rows(store, {"Revised": "first", "Ink-Map": "second"})


@pytest.mark.parametrize("archived", [False, True])
@pytest.mark.parametrize("owner", ["current", "csv-ink-map", "csv-ink-map-2"])
@pytest.mark.parametrize("expired", [False, True])
def test_renamed_owner_cannot_hide_new_csv_title(tmp_path, archived, owner, expired):
    adapter = load_adapter()
    config = Config(data_dir=str(tmp_path))
    path = tmp_path / "books.csv"
    path.write_text("title,content\nInk Map,first\n", encoding="utf-8")
    with closing(Store(config)) as store:
        if owner == "current":
            assert adapter.ingest(store, path=str(path)).created == 1
            node_id = "csv-ink-map"
        else:
            # Legacy imports stored the source and activity without a title digest.
            node_id = owner
            store.add_node("Ink Map", "first", node_id=node_id,
                           prov_activity="csv-ingest", prov_source=str(path))
        store.edit_node(node_id, title="Ink-Map")
        if expired:
            assert store.prune_activity(older_than_days=-1) > 0
        if archived:
            assert archive_nodes(config, store, [node_id]) == 1

    path.write_text("title,content\nInk Map,revised\nInk-Map,second\n", encoding="utf-8")
    with closing(Store(config)) as store:
        for counts in [(1, 0, 1), (0, 0, 2)]:
            result = adapter.ingest(store, path=str(path))
            assert not result.errors
            assert (result.created, result.updated, result.skipped) == counts
        if archived:
            assert restore_node(config, store, node_id)
        assert sorted((n["title"], n["content"]) for n in store.all_nodes()) == [
            ("Ink-Map", "first"), ("Ink-Map", "second")
        ]


def test_retry_renamed_legacy_suffix(tmp_path):
    config = Config(data_dir=str(tmp_path))
    path = tmp_path / "books.csv"
    path.write_text("title,content\nInk-Map,revised\n", encoding="utf-8")
    with closing(Store(config)) as store:
        store.add_node("Ink-Map", "second", node_id="csv-ink-map-2", prov_activity="csv-ingest")
        store.edit_node("csv-ink-map-2", title="Revised")

    with closing(Store(config)) as store:
        result = load_adapter().ingest(store, path=str(path))
        assert not result.errors
        assert (result.created, result.updated, result.skipped) == (0, 0, 1)
        check_rows(store, {"Revised": "second"})


@pytest.mark.parametrize("node_id", ["csv-ink-map", "csv-ink-map-2"])
def test_retry_archived_renamed_legacy_import(tmp_path, node_id):
    config = Config(data_dir=str(tmp_path))
    path = tmp_path / "books.csv"
    path.write_text("title,content\nInk Map,leaf\n", encoding="utf-8")
    with closing(Store(config)) as store:
        store.add_node("Ink Map", "leaf", node_id=node_id, prov_activity="csv-ingest")
        store.edit_node(node_id, title="Revised")
        assert archive_nodes(config, store, [node_id]) == 1

    with closing(Store(config)) as store:
        result = load_adapter().ingest(store, path=str(path))
        assert not result.errors
        assert (result.created, result.updated, result.skipped) == (0, 0, 1)
        check_rows(store, {})
        assert restore_node(config, store, node_id)
        check_rows(store, {"Revised": "leaf"})


def test_retry_preserves_pending_transaction(tmp_path):
    adapter = load_adapter()
    path = tmp_path / "books.csv"
    path.write_text("title,content\nInk Map,leaf\n", encoding="utf-8")
    with closing(Store(Config(data_dir=str(tmp_path)))) as store:
        assert adapter.ingest(store, path=str(path)).created == 1
        store.conn.execute("UPDATE nodes SET content = 'pending' WHERE id = 'csv-ink-map'")
        result = adapter.ingest(store, path=str(path))
        assert not result.errors
        assert (result.created, result.updated, result.skipped) == (0, 0, 1)
        assert store.conn.in_transaction
        check_rows(store, {"Ink Map": "pending"})

        path.write_text("title,content\nInk-Map,second\n", encoding="utf-8")
        result = adapter.ingest(store, path=str(path))
        assert result.errors
        assert (result.created, result.updated, result.skipped) == (0, 0, 0)
        assert store.conn.in_transaction
        check_rows(store, {"Ink Map": "pending"})
        store.conn.rollback()
        check_rows(store, {"Ink Map": "leaf"})


def test_interrupt_after_begin_releases_csv_transaction(tmp_path, monkeypatch):
    adapter = load_adapter()
    path = tmp_path / "books.csv"
    path.write_text("title,content\nInk Map,leaf\n", encoding="utf-8")

    class InterruptedConnection(sqlite3.Connection):
        def execute(self, sql, *args):
            cursor = super().execute(sql, *args)
            if sql == "BEGIN IMMEDIATE":
                assert self.in_transaction
                raise KeyboardInterrupt
            return cursor

    with closing(Store(Config(data_dir=str(tmp_path)))) as store:
        check_rows(store, {})
        with closing(sqlite3.connect(store.db_path, factory=InterruptedConnection)) as conn:
            with monkeypatch.context() as patch:
                patch.setattr(store, "_conn", conn)
                with pytest.raises(KeyboardInterrupt):
                    adapter.ingest(store, path=str(path))
            assert not conn.in_transaction
            assert adapter.ingest(store, path=str(path)).created == 1
