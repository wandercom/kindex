"""CSV bibliography membership must survive ID collisions and retries."""

import random
import runpy
import shutil
from pathlib import Path

from kindex.config import Config
from kindex.store import Store


PAIRS = (
    ("Ink Map", "Ink-Map"),
    ("The Hollow Library Beneath the Quiet Sea I", "The Hollow Library Beneath the Quiet Sea II"),
    ("Ink Map", "Ink Maps"),
)


def check_rows(store, expected):
    rows = sorted((node["title"], node["content"]) for node in store.all_nodes())
    assert rows == sorted(expected.items())


def exercise_bibliography(tmp_path, seed):
    template = Path(__file__).resolve().parents[1] / "examples" / "adapter-template"
    adapter = runpy.run_path(str(template / "kindex_adapter_csv.py"))["adapter"]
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
                        content = "leaf" if action == "pair" else "revised"
                        path.write_text(
                            "title,content\n" + "".join(f"{t},{content}\n" for t in titles),
                            encoding="utf-8",
                        )
                        result = adapter.ingest(store, path=str(path))
                        created = sum(t not in expected for t in titles)
                        assert not result.errors
                        assert (result.created, result.updated, result.skipped) == (
                            created, 0, len(titles) - created
                        )
                        for title in titles:
                            expected.setdefault(title, content)
                    check_rows(store, expected)
                    check_rows(store, expected)
            finally:
                store.close()


def test_csv_bibliography(tmp_path):
    for seed in range(10):
        directory = tmp_path / str(seed)
        directory.mkdir()
        exercise_bibliography(directory, seed)
