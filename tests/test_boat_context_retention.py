"""Full context should preserve model-boat descriptions that fit together."""

import random
from copy import deepcopy

import pytest

from kindex.config import Config
from kindex.retrieve import _estimate_tokens, format_context_block
from kindex.store import Store


@pytest.fixture
def store(tmp_path):
    graph = Store(Config(data_dir=str(tmp_path)))
    yield graph
    graph.close()


def boats(length):
    line = "model boat\nkeel and rudder\n"
    prefix = (line * (length // len(line) + 1))[:length - 1]
    return [
        {"id": "port", "title": "Port hull", "content": prefix + "A"},
        {"id": "starboard", "title": "Starboard hull", "content": prefix + "B"},
    ]


def check_pair(store, records):
    expected = deepcopy(records)
    block = format_context_block(store, records, level="full")
    assert records == expected
    lines = block.splitlines()
    for row in expected:
        assert block.count(row["title"]) == 1
        assert block.split(row["title"], 1)[1].split("\n", 1)[1].startswith(row["content"] + "\n")
        assert block.count(row["content"] + "\n") == 1
        assert sum(line.endswith(row["content"][-1]) for line in lines) == 1
    assert block.index(expected[0]["title"]) < block.index(expected[1]["title"])


@pytest.mark.parametrize("length", [599, 600, 601])
def test_description_boundary(store, length):
    check_pair(store, boats(length))


@pytest.mark.parametrize("seed", range(10))
def test_sequential_renders(store, seed):
    rng = random.Random(seed)
    records = boats(601)
    for _ in range(50):
        action = rng.choice(["reverse", "repeat", "resize"])
        if action == "reverse":
            records.reverse()
        elif action == "resize":
            records = boats(rng.choice([8, 42, 599, 600, 601, 900]))
        check_pair(store, records)


def test_full_budget(store):
    records = boats(601)
    expected = deepcopy(records)
    one = format_context_block(store, records, level="full", max_tokens_approx=250)
    assert len(one) <= 250 * 4
    assert expected[0]["content"] in one
    assert expected[1]["title"] not in one

    clipped = format_context_block(store, records, level="full", max_tokens_approx=100)
    assert len(clipped) <= 100 * 4
    assert expected[0]["title"] in clipped
    assert clipped.endswith("*[truncated to fit token budget]*")
    assert records == expected


def test_dense_description_respects_default_budget(store):
    records = [{"id": "port", "title": "Port hull", "content": "1 2 3 4\n" * 1000}]
    expected = deepcopy(records)
    block = format_context_block(store, records, level="full")
    assert _estimate_tokens(block) <= 4000
    assert expected[0]["content"][:601] in block
    assert block.endswith("*[truncated to fit token budget]*")
    assert records == expected
