"""A scheduled successor must leave the effective replacement in priority."""
import random

import pytest

from kindex.graph_transfer import export_record
from . import reference_support as support


BEFORE = "2026-04-01T00:00:00Z"
BOUNDARY = "2026-04-02T00:00:00Z"


@pytest.fixture
def graph():
    fixture = support.Fixture()
    try:
        fixture.setUp()
        fixture.addCleanup(fixture.tearDown)
        yield fixture
    finally:
        fixture.doCleanups()


def native_snapshot(store):
    ids = set(store.node_ids())
    exports = [
        export_record(store.peek_node(key), store.edges_from(key), ids, public=False)
        for key in sorted(ids)
    ]
    return store.fts_search("prism"), exports


def check_read(graph, root, at, status, selected, descriptors):
    refs = [graph.ref(root)]
    result = graph.resolve(graph.resolve_request(refs, evaluation_time=at))
    (entry,) = result["entries"]
    (path,) = entry["claim_paths"]
    assert entry["status"] == "current"
    assert {row["assertion_id"]: row["status"] for row in result["assertions"]} == descriptors
    assert result["priority_refs"][0] == graph.ref(selected)
    evidence = graph.expand(graph.expand_request(refs, evaluation_time=at))
    assert graph.source_ids(evidence) == [selected]
    assert path["status"] == status


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("mode", ["staged", "batch"])
@pytest.mark.parametrize("reverse", [False, True], ids=["forward", "reverse"])
def test_scheduled_successor(graph, seed, mode, reverse):
    keys = ["A", "B", "C"]
    random.Random(seed).shuffle(keys)
    for key in keys:
        graph.add(key, f"Prism {seed} observation {key}", verified=False)
        graph.store.verify_node(key, verified_by="fixture", prov_method="invented-input",
                                verified_at="2026-03-31T00:00:00Z")
    baseline = native_snapshot(graph.store)
    assert {row["id"] for row in baseline[0]} == set(keys)
    immediate = graph.assertion("B", "A")
    scheduled = graph.assertion("C", "B", start=BOUNDARY)
    declarations = [scheduled, immediate] if reverse else [immediate, scheduled]
    writer = graph.write_context(at=BEFORE)
    if mode == "batch":
        graph.store.conn.execute("BEGIN")
    first = graph.record(declarations[0], writer=writer)
    if mode == "staged":
        if reverse:
            check_read(graph, "B", BEFORE, "uncorrected_current", "B", {first["id"]: "future"})
            check_read(graph, "B", BOUNDARY, "resolved_chain", "C", {first["id"]: "active"})
        else:
            check_read(graph, "A", BEFORE, "resolved_chain", "B", {first["id"]: "active"})
    second = graph.record(declarations[1], writer=writer)
    if mode == "batch":
        graph.store.conn.commit()
    active, future = (second, first) if reverse else (first, second)
    check_read(graph, "A", BEFORE, "resolved_chain", "B",
               {active["id"]: "active", future["id"]: "future"})
    check_read(graph, "A", BOUNDARY, "resolved_chain", "C",
               {active["id"]: "active", future["id"]: "active"})
    assert native_snapshot(graph.store) == baseline
