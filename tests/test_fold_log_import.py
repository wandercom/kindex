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
