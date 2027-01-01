"""A link the model got wrong costs that link: never the notes it joins, and
never a made-up relation in the graph."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from kindex.config import Config, read_degraded_events
from kindex.schema import EDGE_TYPES, normalize_edge_type
from kindex.store import Store

LINK = {"from_title": "Alpha service", "to_title": "Beta cache",
        "type": "relates_to", "why": "reason"}
GOOD = {"from_title": "Beta cache", "to_title": "Gamma queue",
        "type": "depends_on", "why": "needs it"}
TITLES = ["Alpha service", "Beta cache", "Gamma queue"]
TEXT = "The Alpha service reads through the Beta cache, which needs the Gamma queue."


@pytest.fixture
def graph(tmp_path):
    cfg = Config(data_dir=str(tmp_path / "data"))
    store = Store(cfg)
    yield store, cfg
    store.close()


@pytest.fixture
def model(monkeypatch):
    """A model that replies with the given links; returns the prompts it was sent."""
    def replies(connections):
        prompts = []
        text = json.dumps({
            "concepts": [{"title": t, "content": f"{t} is a distinct part of the system.",
                          "domains": ["demo"], "type": "concept"} for t in TITLES],
            "decisions": [], "questions": [], "connections": connections,
            "bridge_opportunities": []})

        def create(**kwargs):
            prompts.append(kwargs["messages"][0]["content"])
            return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)],
                                   usage=SimpleNamespace(input_tokens=1, output_tokens=1))
        client = SimpleNamespace(messages=SimpleNamespace(create=create))
        monkeypatch.setattr("kindex.extract._get_client", lambda *a, **k: client)
        return prompts
    return replies


def _extract(cfg):
    from kindex.budget import BudgetLedger
    from kindex.extract import extract
    return extract(TEXT, [], cfg, BudgetLedger(cfg.ledger_path, cfg.budget))


@pytest.mark.parametrize("value, expected", [
    *((name, name) for name in EDGE_TYPES),
    (" Relates_To\n", "relates_to"), ("depends on", "depends_on"), ("Context-Of", "context_of"),
    ("part_of", None), ("", None), (None, None), (3, None), (["blocks"], None),
])
def test_normalize_edge_type(value, expected):
    assert normalize_edge_type(value) == expected


@pytest.mark.parametrize("link, saved_type", [
    (LINK, "relates_to"),
    ({k: v for k, v in LINK.items() if k != "type"}, "relates_to"),
    (dict(LINK, type="Depends On"), "depends_on"),
    (dict(LINK, type="part_of"), None),
    (dict(LINK, type=None), None),
    (dict(LINK, to_title=""), None),
    (dict(LINK, from_title=None), None),
    (dict(LINK, to_title="Beta\x07cache"), None),
    ("Alpha -> Beta", None),
    (dict(LINK, why=None), "relates_to"),
    (dict(LINK, why="two\nlines"), "relates_to"),
    (dict(LINK, why="w" * 5000), "relates_to"),
])
def test_compact_hook_saves_every_note_whatever_the_link(graph, model, link, saved_type):
    from kindex.cli import _captured_notes, _stage_captured
    store, cfg = graph
    model([link, GOOD])

    notes = [dict(note, id=str(i), source_digest="0" * 64)
             for i, note in enumerate(_captured_notes(_extract(cfg)))]
    assert _stage_captured(store, cfg, "", notes) == len(TITLES)

    links = {(c["from_title"], c["to_title"], c["type"])
             for row in store.list_capture_candidates(limit=10)
             for c in store.get_capture_candidate(row["id"])["connections"]}
    expected = {("Beta cache", "Gamma queue", "depends_on")}
    if saved_type:
        expected.add(("Alpha service", "Beta cache", saved_type))
    assert links == expected


@pytest.mark.parametrize("connections", [None, {}, "none"])
def test_links_that_are_not_a_list_leave_the_notes(graph, model, connections):
    model(connections)
    extraction = _extract(graph[1])
    assert [c["title"] for c in extraction["concepts"]] == TITLES
    assert extraction["connections"] == []


@pytest.mark.parametrize("proposed, saved", [("part_of", None), ("Depends On", "depends_on")])
def test_learn_saves_only_defined_link_types(graph, model, monkeypatch, proposed, saved):
    import kindex.mcp_server as server
    store, cfg = graph
    monkeypatch.setattr(server, "_store", store)
    monkeypatch.setattr(server, "_config", cfg)
    model([dict(LINK, type=proposed), GOOD])

    server.learn(TEXT)

    assert set(TITLES) <= {n["title"] for n in store.all_nodes(limit=20)}
    alpha = store.get_node_by_title("Alpha service")
    beta = store.get_node_by_title("Beta cache")
    between = [e["type"] for e in store.edges_from(alpha["id"]) if e["to_id"] == beta["id"]]
    assert between == ([saved] if saved else [])
    types = {row[0] for row in store.conn.execute("SELECT type FROM edges")}
    assert "depends_on" in types and types <= set(EDGE_TYPES)


def test_a_dropped_link_is_recorded_with_what_the_model_proposed(graph, model):
    _, cfg = graph
    model([dict(LINK, type="part_of"), dict(LINK, type="part_of"), GOOD])
    _extract(cfg)
    [event] = read_degraded_events(cfg)
    assert event["cmd"] == "extract-connections"
    assert event["msg"] == "left out 2 extracted link(s): unknown type 'part_of'"


def test_usable_links_record_nothing(graph, model):
    _, cfg = graph
    model([LINK, GOOD])
    _extract(cfg)
    assert read_degraded_events(cfg) == []


def test_the_prompt_names_every_link_type(graph, model):
    prompts = model([])
    _extract(graph[1])
    assert f"exactly one of: {', '.join(EDGE_TYPES)}." in prompts[0]
