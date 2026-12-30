"""Reading logs with long, nearly identical titles must survive CSV import."""

import csv
import random
import runpy
from collections import Counter
from contextlib import closing
from pathlib import Path

import pytest

from kindex.config import Config
from kindex.store import Store

ADAPTER = Path(__file__).resolve().parents[1] / "examples/adapter-template/kindex_adapter_csv.py"


@pytest.mark.parametrize("seed", range(10))
def test_fold_log_import(tmp_path, seed):
    rng = random.Random(seed)
    config = Config(data_dir=str(tmp_path))
    adapter = runpy.run_path(str(ADAPTER))["adapter"]
    ledger = {}
    sources = []
    for length in (39, 40):
        path = tmp_path / f"log-{length}.csv"
        sources.append(str(path))
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("title", "content"))
            for suffix, color in (("1", "Blue"), ("2", "Gold")):
                title = "A" * length + suffix
                content = f"Fold flat. {color}."
                writer.writerow((title, content))
                ledger[title] = (content, str(path))

    def recall(store, title):
        node = store.get_node_by_title(title)
        assert node is not None, f"Missing reading log {title!r}"
        assert node["title"] == title
        assert (node["content"], node["prov_source"]) == ledger[title]
        assert node["prov_activity"] == "csv-ingest"
        return node

    def verify(store):
        for title in ledger:
            recall(store, title)
        counts = Counter(node["prov_source"] for node in store.all_nodes())
        assert counts == Counter(source for _, source in ledger.values())

    # 50 actions per seed, excluding verification reads. Open a fresh
    # connection for each checkpoint so uncommitted writes cannot mask loss.
    with closing(Store(config)) as store:
        imports = [adapter.ingest(store, path=source) for source in sources]

    with closing(Store(config)) as store:
        verify(store)
        for result in imports:
            assert not result.errors
            assert (result.created, result.skipped) == (2, 0)

        pair = ["A" * 40 + suffix for suffix in ("1", "2")]
        rng.shuffle(pair)

        def repeated_reads(repetitions):
            reads = [pair[0]] * (repetitions - 3) + [pair[1]] * 3
            rng.shuffle(reads)
            for title in reads:
                recall(store, title)

        repeated_reads(20)
        for title in pair:
            node = recall(store, title)
            content, source = ledger[title]
            corrected = content.replace("flat", "twice")
            store.update_node(node["id"], content=corrected)
            ledger[title] = (corrected, source)
            with closing(Store(config)) as reader:
                verify(reader)
            verify(store)

        for source in sources:
            replay = adapter.ingest(store, path=source)
            assert not replay.errors
            assert (replay.created, replay.updated, replay.skipped) == (0, 0, 2)
            verify(store)

        repeated_reads(22)

    with closing(Store(config)) as store:
        verify(store)


def test_fold_log_across_csv_files(tmp_path):
    config = Config(data_dir=str(tmp_path))
    ledger = {}
    for suffix, color in (("1", "Blue"), ("2", "Gold")):
        path = tmp_path / f"log-{suffix}.csv"
        title = "A" * 40 + suffix
        content = f"Fold flat. {color}."
        ledger[title] = (content, str(path))
        with path.open("w", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerows([("title", "content"), (title, content)])

        # Each file may arrive in a separate invocation.
        adapter = runpy.run_path(str(ADAPTER))["adapter"]
        with closing(Store(config)) as store:
            result = adapter.ingest(store, path=str(path))
            assert not result.errors

        with closing(Store(config)) as reader:
            for expected_title, expected in ledger.items():
                node = reader.get_node_by_title(expected_title)
                assert node is not None, f"Missing reading log {expected_title!r}"
                assert node["title"] == expected_title
                assert (node["content"], node["prov_source"]) == expected
                assert node["prov_activity"] == "csv-ingest"
            assert (result.created, result.skipped) == (1, 0)


def test_replay_after_deleting_first_colliding_log(tmp_path):
    config = Config(data_dir=str(tmp_path))
    adapter = runpy.run_path(str(ADAPTER))["adapter"]
    prefix = "A" * 40
    blue = tmp_path / "blue.csv"
    gold = tmp_path / "gold.csv"
    blue.write_text(f"title,content\n{prefix}1,Fold flat. Blue.\n", encoding="utf-8")
    gold.write_text(f"title,content\n{prefix}2,Fold flat. Gold.\n", encoding="utf-8")

    with closing(Store(config)) as store:
        for path in (blue, gold):
            result = adapter.ingest(store, path=str(path))
            assert not result.errors
            assert (result.created, result.skipped) == (1, 0)
        gold_id = store.get_node_by_title(prefix + "2")["id"]
        store.delete_node(store.get_node_by_title(prefix + "1")["id"])

    with closing(Store(config)) as store:
        replay = adapter.ingest(store, path=str(gold))
        assert not replay.errors
        assert (replay.created, replay.updated, replay.skipped) == (0, 0, 1)

    with closing(Store(config)) as store:
        survivor, = store.all_nodes()
        assert survivor["id"] == gold_id
        assert survivor["title"] == prefix + "2"
        assert survivor["content"] == "Fold flat. Gold."
        assert survivor["prov_source"] == str(gold)
        assert survivor["prov_activity"] == "csv-ingest"


@pytest.mark.parametrize("legacy", [False, True])
def test_replay_after_renaming_log(tmp_path, legacy):
    config = Config(data_dir=str(tmp_path))
    adapter = runpy.run_path(str(ADAPTER))["adapter"]
    path = tmp_path / "blue.csv"
    title = "A" * 40 + "1"
    path.write_text(f"title,content\n{title},blue\n", encoding="utf-8")
    with closing(Store(config)) as store:
        if legacy:
            store.add_node(title, "blue", node_id="csv-" + "a" * 40,
                           prov_activity="csv-ingest", prov_source=str(path))
        else:
            assert adapter.ingest(store, path=str(path)).created == 1
        node_id = store.get_node_by_title(title)["id"]
        store.update_node(node_id, title="Corrected", content="Edited")

    with closing(Store(config)) as store:
        replay = adapter.ingest(store, path=str(path))

    with closing(Store(config)) as store:
        survivor, = store.all_nodes()
        assert (survivor["id"], survivor["title"], survivor["content"]) == (
            node_id, "Corrected", "Edited"
        )
        assert survivor["prov_source"] == str(path)
        assert not replay.errors
        assert (replay.created, replay.updated, replay.skipped) == (0, 0, 1)


def test_simultaneous_colliding_imports(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    config = Config(data_dir=str(tmp_path))
    with closing(Store(config)) as store:
        # Store opens SQLite lazily. Initialize WAL before starting both writers.
        assert store.all_nodes() == []
    ready = Barrier(2, timeout=5)

    class ConcurrentStore(Store):
        def add_node(self, *args, **kwargs):
            # Both imports have chosen their IDs before either upsert runs.
            ready.wait()
            return super().add_node(*args, **kwargs)

    def ingest(color):
        path = tmp_path / f"{color}.csv"
        adapter = runpy.run_path(str(ADAPTER))["adapter"]
        with closing(ConcurrentStore(config)) as store:
            return adapter.ingest(store, path=str(path))

    ledger = {"A" * 40 + "1": "blue", "A" * 40 + "2": "gold"}
    for title, color in ledger.items():
        (tmp_path / f"{color}.csv").write_text(
            f"title,content\n{title},{color}\n", encoding="utf-8"
        )
    with ThreadPoolExecutor(max_workers=2) as pool:
        for result in pool.map(ingest, ledger.values()):
            assert not result.errors
            assert (result.created, result.skipped) == (1, 0)

    with closing(Store(config)) as store:
        assert {node["title"]: node["content"] for node in store.all_nodes()} == ledger


@pytest.mark.parametrize("title", ["Reading log", "A" * 40 + "1"])
def test_legacy_replay_after_activity_pruning(tmp_path, title):
    config = Config(data_dir=str(tmp_path))
    adapter = runpy.run_path(str(ADAPTER))["adapter"]
    path = tmp_path / "log.csv"
    path.write_text(f"title,content\n{title},blue\n", encoding="utf-8")
    legacy_id = "csv-" + title.lower().replace(" ", "-")[:40]
    with closing(Store(config)) as store:
        store.add_node(title, "blue", node_id=legacy_id,
                       prov_activity="csv-ingest", prov_source=str(path))
        store.update_node(legacy_id, title="Corrected", content="Edited")
        store.conn.execute("UPDATE activity_log SET timestamp = '2000-01-01 00:00:00'")
        assert store.prune_activity() > 0

    with closing(Store(config)) as store:
        replay = adapter.ingest(store, path=str(path))
        assert not replay.errors
        assert (replay.created, replay.skipped) == (0, 1)
        survivor, = store.all_nodes()
        assert (survivor["id"], survivor["title"], survivor["content"]) == (
            legacy_id, "Corrected", "Edited"
        )

    if len(title) > 40:
        other = "A" * 40 + "2"
        with path.open("a", encoding="utf-8") as stream:
            stream.write(f"{other},gold\n")
        for expected in [(1, 1), (0, 2)]:
            with closing(Store(config)) as store:
                result = adapter.ingest(store, path=str(path))
                assert not result.errors
                assert (result.created, result.skipped) == expected
                assert store.get_node_by_title(other)["content"] == "gold"


@pytest.mark.parametrize("prepend", [False, True])
def test_pruned_legacy_title_correction(tmp_path, prepend):
    config = Config(data_dir=str(tmp_path))
    adapter = runpy.run_path(str(ADAPTER))["adapter"]
    path = tmp_path / "log.csv"
    prefix = "A" * 40
    legacy_id = "csv-" + prefix.lower()
    corrected = "Corrected" if prepend else prefix + "corrected"
    blue = (prefix + "1", "Fold flat. Blue.")
    gold = (prefix + "2", "Fold flat. Gold.")
    with closing(Store(config)) as store:
        store.add_node(*blue, node_id=legacy_id, prov_activity="csv-ingest",
                       prov_source=str(path))
        store.update_node(legacy_id, title=corrected)
        store.conn.execute("UPDATE activity_log SET timestamp = '2000-01-01 00:00:00'")
        assert store.prune_activity() > 0

    rows = [gold, blue] if prepend else [blue]
    with path.open("w", newline="", encoding="utf-8") as stream:
        csv.writer(stream).writerows([("title", "content"), *rows])

    expected = {corrected: blue[1]}
    if prepend:
        expected[gold[0]] = gold[1]
    for created in (len(rows) - 1, 0):
        with closing(Store(config)) as store:
            result = adapter.ingest(store, path=str(path))
            assert not result.errors
            assert (result.created, result.skipped) == (created, len(rows) - created)
        with closing(Store(config)) as store:
            nodes = store.all_nodes()
            assert len(nodes) == len(expected)
            assert {node["title"]: node["content"] for node in nodes} == expected
            assert store.peek_node(legacy_id)["title"] == corrected
            for node in nodes:
                assert node["prov_source"] == str(path)
                assert node["prov_activity"] == "csv-ingest"
