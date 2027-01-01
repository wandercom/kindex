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


# ── The notes' own fields ─────────────────────────────────────────────

BAD_FIELDS = [
    ({"type": "pattern"}, "concept", ["demo"]),
    ({"type": None}, "concept", ["demo"]),
    ({"type": ["concept"]}, "concept", ["demo"]),
    ({"type": " Constraint "}, "constraint", ["demo"]),
    ({"domains": "caching, storage"}, "concept", ["caching", "storage"]),
    ({"domains": None}, "concept", []),
    ({"domains": {"a": 1}}, "concept", []),
    ({"domains": ["ok", "", 3, None, "x" * 500, "a\x07b"]}, "concept", ["ok"]),
]


@pytest.fixture
def one_note(model, monkeypatch):
    """The model replies with one concept, changed as given."""
    def replies(**fields):
        import kindex.extract as extract_module
        model([])
        create = extract_module._get_client().messages.create
        reply = json.loads(create(messages=[{"content": ""}]).content[0].text)
        reply["concepts"] = [dict(reply["concepts"][0], **fields)]
        client = SimpleNamespace(messages=SimpleNamespace(create=lambda **k: SimpleNamespace(
            content=[SimpleNamespace(type="text", text=json.dumps(reply))],
            usage=SimpleNamespace(input_tokens=1, output_tokens=1))))
        monkeypatch.setattr("kindex.extract._get_client", lambda *a, **k: client)
    return replies


def _capture(store, cfg):
    from kindex.cli import _captured_notes, _stage_captured
    notes = [dict(note, id=str(i), source_digest="0" * 64)
             for i, note in enumerate(_captured_notes(_extract(cfg)))]
    _stage_captured(store, cfg, "", notes)
    return [store.get_capture_candidate(row["id"]) for row in store.list_capture_candidates(limit=10)]


@pytest.mark.parametrize("fields, node_type, domains", BAD_FIELDS)
def test_compact_hook_saves_a_note_with_a_bad_field(graph, one_note, fields, node_type, domains):
    one_note(**fields)
    [note] = _capture(*graph)
    assert (note["node_type"], note["domains"]) == (node_type, domains)


def test_compact_hook_takes_control_characters_out_of_a_note(graph, one_note):
    one_note(title="Alpha\x07service", content="\x1b[31mred\x1b[0m\nline two")
    [note] = _capture(*graph)
    assert note["title"] == "Alpha service"
    assert "red" in note["content"] and "\nline two" in note["content"]
    assert "\x1b" not in note["content"]


def test_an_item_without_a_title_does_not_cost_the_others():
    from kindex.extract import _usable_notes
    assert [n["title"] for n in _usable_notes(
        [{"content": "x"}, {"title": " "}, {"title": 3}, "text", {"title": "Kept"}], "title")] == ["Kept"]
    assert _usable_notes(None, "title") == _usable_notes("text", "title") == []


@pytest.mark.parametrize("asked, saved", [(None, "concept"), ("skill", "skill")])
def test_kin_add_survives_an_invented_note_type(tmp_path, one_note, monkeypatch, asked, saved):
    from kindex import cli
    one_note(type="pattern")
    argv = ["kin", "add", TEXT, "--data-dir", str(tmp_path / "data")]
    monkeypatch.setattr("sys.argv", argv + (["--type", asked] if asked else []))
    cli.main()
    store = Store(Config(data_dir=str(tmp_path / "data")))
    try:
        assert store.get_node_by_title("Alpha service")["type"] == saved
    finally:
        store.close()
