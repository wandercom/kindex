"""Operation times must be validated before trusted recall checks eligibility."""

from contextlib import closing
from random import Random

import pytest

from kindex.config import Config
from kindex.store import InvalidIntervalError, Store
from kindex.trust import filter_trusted_nodes


@pytest.fixture
def store(tmp_path):
    with closing(Store(Config(data_dir=str(tmp_path)))) as local:
        yield local


@pytest.mark.parametrize("seed", range(10))
def test_trusted_recall_offset_minutes(store, seed):
    rng = Random(seed)
    source = f"2024-03-{rng.randint(1, 31):02d}T09:00:00Z"
    description = "" if seed % 2 == 0 else "Historical decision. " * 512
    hour = 1 if seed == 0 else rng.randint(0, 10)
    # Both :59 offsets represent 12:01 UTC. Carrying :60 into the hour
    # would silently move the positive case before the validity window.
    clocks = [
        f"2025-04-10T{13 + hour:02d}:00:00+{hour:02d}",
        f"2025-04-10T{11 - hour:02d}:02:00-{hour:02d}",
    ]
    for clock in clocks:
        with pytest.raises(InvalidIntervalError):
            filter_trusted_nodes(store, [], at=clock + ":60")

    key = store.add_node(
        "Backfilled decision", node_type="decision", content=description,
        prov_when=source, queue_embedding=False,
    )
    store.verify_node(
        key, verified_by="reviewer", prov_method="fixture inspection",
        verified_at="2025-04-10T12:00:00Z",
        valid_at="2025-04-10T12:00:30Z", invalid_at="2025-04-10T12:02:00Z",
    )
    nodes = [store.peek_node(key)]
    for clock in clocks:
        with pytest.raises(InvalidIntervalError):
            filter_trusted_nodes(store, nodes, at=clock + ":60")
        admitted, counts = filter_trusted_nodes(store, nodes, at=clock + ":59")
        assert admitted == nodes
        assert sum(counts.values()) == 0

    for time, reason in [
        ("12:00:29.999999Z", "not_yet_valid"),
        ("12:00:30Z", None),
        ("12:01:59.999999+00:00", None),
        ("12:02:00Z", "invalidated"),
    ]:
        admitted, counts = filter_trusted_nodes(store, nodes, at="2025-04-10T" + time)
        assert admitted == (nodes if reason is None else [])
        assert {k: v for k, v in counts.items() if v} == ({reason: 1} if reason else {})
    assert store.peek_node(key)["prov_when"] == source
