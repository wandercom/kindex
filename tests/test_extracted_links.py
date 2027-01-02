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
    (dict(LINK, to_title="Beta\x07cache"), "relates_to"),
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
    assert event["cmd"] == "extract"
    assert event["msg"] == "link of unknown type 'part_of' left out (x2)"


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
    ({"type": " Task "}, "concept", ["demo"]),
    ({"type": "session"}, "concept", ["demo"]),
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
    problems = []
    notes = _usable_notes([{"content": "x"}, {"title": " "}, "text", {"title": "Kept"}], "title", problems)
    assert [note["title"] for note in notes] == ["Kept"]
    assert problems == ["note without a title left out"] * 3


@pytest.mark.parametrize("asked, saved", [(None, "concept"), ("skill", "skill")])
@pytest.mark.parametrize("proposed", ["pattern", " Task "])
def test_kin_add_survives_a_note_type_it_cannot_create(tmp_path, one_note, monkeypatch, asked, saved, proposed):
    from kindex import cli
    one_note(type=proposed)
    argv = ["kin", "add", TEXT, "--data-dir", str(tmp_path / "data")]
    monkeypatch.setattr("sys.argv", argv + (["--type", asked] if asked else []))
    cli.main()
    store = Store(Config(data_dir=str(tmp_path / "data")))
    try:
        assert store.get_node_by_title("Alpha service")["type"] == saved
    finally:
        store.close()


# ── What was dropped or changed is said, and nothing private with it ──

@pytest.mark.parametrize("fields, said", [
    ({"type": "pattern"}, "note type 'pattern' not used"),
    ({"type": "Dana leaves in March"}, "note type (not shown) not used"),
    ({"domains": ["ok", 3]}, "unusable domains left out"),
    ({"content": ["a"]}, "content that is not text kept as JSON"),
    ({"type": None, "domains": None}, None),
])
def test_a_changed_note_is_recorded(graph, one_note, fields, said):
    _, cfg = graph
    one_note(**fields)
    _extract(cfg)
    assert [event["msg"] for event in read_degraded_events(cfg)] == ([said] if said else [])


@pytest.mark.parametrize("link, said", [
    (dict(LINK, type="Dana leaves in March"), "link of unknown type (not shown) left out"),
    (dict(LINK, to_title="", type="part_of"), "link of type 'part_of' without two titles left out"),
    (dict(LINK, why=3), "link reason that is not text left out"),
])
def test_a_changed_link_is_recorded(graph, model, link, said):
    _, cfg = graph
    model([link, GOOD])
    _extract(cfg)
    assert [event["msg"] for event in read_degraded_events(cfg)] == [said]


# ── A reply we cannot read is not an empty one ────────────────────────

UNREADABLE = [
    [], {}, {"error": "busy"}, {"concepts": {"title": "A"}}, {"concepts": "none"},
    {"concepts": [{"content": "no title"}]}, {"questions": [{"title": "not under question"}]},
    {"connections": "none"}, {"connections": [dict(LINK, type="part_of")]}, {"bridge_opportunities": ["a"]},
]


@pytest.fixture
def raw_reply(monkeypatch):
    def replies(reply):
        client = SimpleNamespace(messages=SimpleNamespace(create=lambda **k: SimpleNamespace(
            content=[SimpleNamespace(type="text", text=json.dumps(reply))],
            usage=SimpleNamespace(input_tokens=1, output_tokens=1))))
        monkeypatch.setattr("kindex.extract._get_client", lambda *a, **k: client)
    return replies


@pytest.mark.parametrize("reply", UNREADABLE)
def test_an_unreadable_reply_falls_back_and_is_recorded(graph, raw_reply, reply):
    from kindex.extract import keyword_extract
    _, cfg = graph
    raw_reply(reply)
    assert _extract(cfg) == keyword_extract(TEXT, existing_titles=[])
    assert read_degraded_events(cfg)


@pytest.mark.parametrize("broken", ["none", [{"title": "not under question"}], {"question": "Why?"}])
def test_one_unreadable_kind_does_not_cost_the_others(graph, raw_reply, broken):
    from kindex.extract import keyword_extract
    _, cfg = graph
    concept = {"title": "Alpha service", "content": "Reads through the cache.", "domains": ["demo"]}
    raw_reply({"concepts": [concept], "questions": broken, "connections": [LINK]})
    extraction = _extract(cfg)
    assert extraction["concepts"] == [concept]
    assert extraction["questions"] == keyword_extract(TEXT, existing_titles=[])["questions"]
    assert [link["type"] for link in extraction["connections"]] == ["relates_to"]
    assert "questions that cannot be read" in read_degraded_events(cfg)[0]["msg"]


def test_a_reply_with_only_bridges_is_used(graph, raw_reply):
    _, cfg = graph
    bridge = {"concept_a": "A", "concept_b": "B", "potential_link": "both cache"}
    raw_reply({"bridge_opportunities": [bridge]})
    extraction = _extract(cfg)
    assert extraction["bridge_opportunities"] == [bridge] and extraction["concepts"] == []
    assert read_degraded_events(cfg) == []


def test_every_problem_is_recorded_however_many(graph, model):
    _, cfg = graph
    model([dict(LINK, type=f"made_up_{n}") for n in range(20)] + [GOOD])
    _extract(cfg)
    messages = [event["msg"] for event in read_degraded_events(cfg)]
    assert len(messages) > 1 and all(len(message) < 200 for message in messages)
    assert all(message.startswith("20 problems, part ") for message in messages)
    assert all(any(f"'made_up_{n}' left out" in message for message in messages) for n in range(20))


def test_a_reply_that_found_nothing_is_believed(graph, raw_reply):
    _, cfg = graph
    raw_reply({"concepts": [], "decisions": None, "questions": [], "connections": []})
    assert _extract(cfg)["concepts"] == [] and read_degraded_events(cfg) == []


@pytest.mark.parametrize("reply", [
    {"concepts": {"title": "A"}}, {"connections": "none"},
    {"concepts": "none", "questions": [{"question": "Why was it stale?"}]},
])
def test_an_unreadable_reply_does_not_empty_the_inbox(tmp_path, raw_reply, monkeypatch, reply):
    """The item is marked processed, so what it says has to be extracted first."""
    from kindex import cli
    raw_reply(reply)
    config = Config(data_dir=str(tmp_path / "data"))
    config.inbox_dir.mkdir(parents=True)
    (config.inbox_dir / "item.md").write_text(
        "We learned that the cache invalidation bug was caused by a stale TTL configuration.")
    monkeypatch.setattr("sys.argv", ["kin", "learn", "--from-inbox", "--data-dir", config.data_dir])
    cli.main()
    store = Store(config)
    try:
        assert store.all_nodes(limit=10), "processed with nothing kept"
    finally:
        store.close()


# ── The review queue's limits stay in the review queue ────────────────

def _learn(graph, monkeypatch):
    import kindex.mcp_server as server
    monkeypatch.setattr(server, "_store", graph[0])
    monkeypatch.setattr(server, "_config", graph[1])
    return server.learn(TEXT)


def test_learn_keeps_what_only_the_review_queue_limits(graph, one_note, model, monkeypatch):
    store, _ = graph
    one_note(content="", domains=["d" * 200])
    _learn(graph, monkeypatch)
    assert store.get_node_by_title("Alpha service")["domains"] == ["d" * 200]

    model([dict(LINK, why="w" * 5000)])
    _learn(graph, monkeypatch)
    alpha = store.get_node_by_title("Alpha service")
    assert [e["provenance"] for e in store.edges_from(alpha["id"]) if e["type"] == "relates_to"] == ["w" * 5000]


def test_the_hook_says_what_it_cut_to_fit_the_queue(graph, model):
    from kindex.cli import _captured_notes
    model([dict(LINK, why="w" * 5000)])
    problems = []
    notes = _captured_notes(_extract(graph[1]), problems)
    assert len(notes[0]["connections"][0]["why"]) == 2000
    assert problems == ["link reason cut to 2000 characters"]


def test_content_over_the_limit_is_refused_whatever_it_ends_with(graph, one_note, capsys):
    one_note(content="w" * 4000 + "\x07\x07")
    assert _capture(*graph) == []
    assert "1 captured note(s) were not saved" in capsys.readouterr().out


@pytest.mark.parametrize("proposed", ["depends_on", "Depends On"])
@pytest.mark.parametrize("entry", ["learn", "kin add"])
def test_a_proposed_link_does_not_overwrite_the_one_already_there(
        graph, model, monkeypatch, capsys, proposed, entry):
    from kindex import cli
    store, cfg = graph
    a, b = (store.add_node(title, "Described by hand.") for title in TITLES[:2])
    store.add_edge(a, b, edge_type="depends_on", weight=0.9, provenance="checked by a person")
    model([dict(LINK, type=proposed)])
    logged = "SELECT COUNT(*) FROM activity_log WHERE action = 'add_edge' AND target_id = ?"
    before = store.conn.execute(logged, (f"{a}->{b}",)).fetchone()[0]
    if entry == "learn":
        assert "1 link(s) (1 already there, not changed)" in _learn(graph, monkeypatch)
    else:
        monkeypatch.setattr("sys.argv", ["kin", "add", TEXT, "--data-dir", cfg.data_dir])
        cli.main()
        assert "Already linked: Alpha service" in capsys.readouterr().out
    assert store.conn.execute(logged, (f"{a}->{b}",)).fetchone()[0] == before
    [edge] = [e for e in store.edges_from(a) if e["to_id"] == b and e["type"] == "depends_on"]
    assert (edge["weight"], edge["provenance"]) == (0.9, "checked by a person")


# ── The count is printed when it is zero (#124) ───────────────────────

NOTHING = {"concepts": [], "decisions": [], "questions": [], "connections": []}
ZERO = "# Kindex: staged 0 capture candidate(s) for review."


def _hook(tmp_path, monkeypatch, text):
    from kindex import cli
    monkeypatch.setattr("sys.stdin", SimpleNamespace(isatty=lambda: False, read=lambda: text))
    monkeypatch.setattr("sys.argv", ["kin", "compact-hook", "--data-dir", str(tmp_path / "data")])
    cli.main()


@pytest.mark.parametrize("text", [TEXT, "short"])
def test_a_run_that_finds_nothing_says_so(tmp_path, raw_reply, monkeypatch, capsys, text):
    raw_reply(NOTHING)
    _hook(tmp_path, monkeypatch, text)
    assert capsys.readouterr().out.splitlines() == [ZERO]


def test_an_agents_own_hook_stays_quiet_when_nothing_was_found(tmp_path, raw_reply, monkeypatch, capsys):
    raw_reply(NOTHING)
    transcript = tmp_path / "session.jsonl"
    transcript.write_text(json.dumps({"type": "assistant", "message": {
        "role": "assistant", "content": [{"type": "text", "text": TEXT}]}}) + "\n")
    for event in ("PreCompact", "Stop"):
        _hook(tmp_path, monkeypatch, json.dumps({
            "hook_event_name": event, "session_id": event, "transcript_path": str(transcript)}))
        assert capsys.readouterr().out == ""


def test_a_failed_extraction_does_not_claim_to_have_found_nothing(tmp_path, monkeypatch, capsys):
    def fail(*args, **kwargs):
        raise RuntimeError("no")
    monkeypatch.setattr("kindex.extract.extract", fail)
    _hook(tmp_path, monkeypatch, TEXT)
    assert "staged" not in capsys.readouterr().out


def test_a_refused_note_is_not_reported_as_nothing_found(tmp_path, one_note, monkeypatch, capsys):
    one_note(content="w" * 9000)
    _hook(tmp_path, monkeypatch, TEXT)
    out = capsys.readouterr().out
    assert "were not saved" in out and "staged" not in out


def test_the_review_worker_stays_silent(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("KINDEX_REVIEW_WORKER", "1")
    _hook(tmp_path, monkeypatch, TEXT)
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("fields", [{"title": "\x07\x07"}, {"content": "\x07\x07"}])
def test_a_note_with_no_text_left_is_reported(tmp_path, one_note, monkeypatch, capsys, fields):
    one_note(**fields)
    _hook(tmp_path, monkeypatch, TEXT)
    out = capsys.readouterr().out
    assert "1 captured note(s) were not saved" in out and "staged" not in out
    [event] = read_degraded_events(Config(data_dir=str(tmp_path / "data")))
    assert event["msg"] == "note of only control characters left out"


@pytest.mark.parametrize("reply", [{"concepts": "none"}, {"error": "busy"}])
def test_an_unreadable_reply_is_not_reported_as_nothing_found(tmp_path, raw_reply, monkeypatch, capsys, reply):
    raw_reply(reply)
    _hook(tmp_path, monkeypatch, TEXT)
    assert "staged 0" not in capsys.readouterr().out


# ── Found by an independent review ────────────────────────────────────

@pytest.mark.parametrize("bridges", [1, "none", {"concept_a": "A"}, ["a"], [{"concept_a": "A"}]])
def test_a_malformed_bridge_does_not_cost_the_notes(graph, raw_reply, bridges):
    _, cfg = graph
    raw_reply({"concepts": [{"title": "Kept", "content": "Body."}], "bridge_opportunities": bridges})
    extraction = _extract(cfg)
    assert [c["title"] for c in extraction["concepts"]] == ["Kept"]
    assert extraction["bridge_opportunities"] == []
    assert [e["msg"] for e in read_degraded_events(cfg)] == ["unusable bridge left out"]


@pytest.mark.parametrize("reply, processed", [({"concepts": "broken"}, False), (NOTHING, True)])
def test_an_inbox_item_waits_when_nothing_could_be_read(tmp_path, raw_reply, monkeypatch, reply, processed):
    """Text that keyword extraction finds nothing in either."""
    from kindex import cli
    from kindex.vault import parse_frontmatter
    raw_reply(reply)
    config = Config(data_dir=str(tmp_path / "data"))
    config.inbox_dir.mkdir(parents=True)
    item = config.inbox_dir / "item.md"
    item.write_text("the lamp is on and the door is open")
    monkeypatch.setattr("sys.argv", ["kin", "learn", "--from-inbox", "--data-dir", config.data_dir])
    cli.main()
    assert bool(parse_frontmatter(item)[0].get("processed")) is processed


def test_content_that_is_not_text_is_kept(graph, one_note):
    one_note(content=["reads the cache", "then the queue"])
    [note] = _capture(*graph)
    assert "reads the cache" in note["content"] and "then the queue" in note["content"]


def test_half_a_character_does_not_cost_a_note(graph, model):
    store, cfg = graph
    model([dict(LINK, why="\ud800 reason")])
    assert {note["title"] for note in _capture(store, cfg)} == set(TITLES)


def test_learn_finds_the_ends_of_a_link_with_stray_spaces(graph, model, monkeypatch):
    model([dict(LINK, from_title=" Alpha service ", to_title="Beta cache\n")])
    assert "1 link(s)" in _learn(graph, monkeypatch)


def test_a_reply_that_is_not_json_is_recorded(graph, monkeypatch):
    _, cfg = graph
    client = SimpleNamespace(messages=SimpleNamespace(create=lambda **k: SimpleNamespace(
        content=[SimpleNamespace(type="text", text="{bad, and Dana leaves in March")],
        usage=SimpleNamespace(input_tokens=1, output_tokens=1))))
    monkeypatch.setattr("kindex.extract._get_client", lambda *a, **k: client)
    _extract(cfg)
    assert [e["msg"] for e in read_degraded_events(cfg)] == ["reply that is not JSON"]


def test_session_end_capture_keeps_a_link_that_is_there(graph, model):
    from kindex.budget import BudgetLedger
    from kindex.hooks import capture_session_end
    store, cfg = graph
    a, b = (store.add_node(title, "Described by hand.") for title in TITLES[:2])
    store.add_edge(a, b, edge_type="depends_on", weight=0.9, provenance="checked by a person")
    model([dict(LINK, type="depends_on")])
    capture_session_end(store, cfg, BudgetLedger(cfg.ledger_path, cfg.budget), session_text=TEXT)
    [edge] = [e for e in store.edges_from(a) if e["to_id"] == b and e["type"] == "depends_on"]
    assert (edge["weight"], edge["provenance"]) == (0.9, "checked by a person")


@pytest.mark.parametrize("value, kept", [(0, "0"), (False, "false"), ([], None), ({}, None)])
def test_content_that_is_zero_or_false_is_kept(graph, one_note, value, kept):
    one_note(content=value)
    assert [note["content"] for note in _capture(*graph)] == ([kept] if kept else [])


def test_a_link_goes_to_the_node_with_exactly_its_title(graph, model, monkeypatch):
    store, _ = graph
    exact = store.add_node(" Alpha service ", "With spaces.")
    store.add_node("Alpha service", "Without.")
    beta = store.add_node("Beta cache", "Described by hand.")
    model([dict(LINK, from_title=" Alpha service ", type="blocks")])
    _learn(graph, monkeypatch)
    assert [e["from_id"] for e in store.edges_to(beta) if e["type"] == "blocks"] == [exact]


def test_a_missing_reverse_link_is_written_and_counted(graph, model, monkeypatch):
    store, _ = graph
    a, b = (store.add_node(title, "Described by hand.") for title in TITLES[:2])
    store.add_edge(a, b, edge_type="blocks", weight=0.9, provenance="by hand", bidirectional=False)
    assert store.add_edge(a, b, edge_type="blocks", keep_existing=True) is True
    assert store.add_edge(a, b, edge_type="blocks", keep_existing=True) is False
    logged = store.conn.execute(
        "SELECT COUNT(*) FROM activity_log WHERE action = 'add_edge' AND target_id = ?", (f"{b}->{a}",))
    assert logged.fetchone()[0] == 1
    [edge] = [e for e in store.edges_from(a) if e["to_id"] == b and e["type"] == "blocks"]
    assert (edge["weight"], edge["provenance"]) == (0.9, "by hand")


@pytest.mark.parametrize("found", [
    {"decisions": [{"title": "Keep the old queue", "rationale": "Replay is cheap"}]},
    {"questions": [{"question": "Who owns the retry limit?"}]},
    {"bridge_opportunities": [{"concept_a": "A", "concept_b": "B"}]},
])
def test_an_inbox_item_without_concepts_is_kept_whole(tmp_path, raw_reply, monkeypatch, found):
    from kindex import cli
    from kindex.vault import parse_frontmatter
    raw_reply(dict(NOTHING, **found))
    config = Config(data_dir=str(tmp_path / "data"))
    config.inbox_dir.mkdir(parents=True)
    item = config.inbox_dir / "item.md"
    item.write_text(TEXT)
    monkeypatch.setattr("sys.argv", ["kin", "learn", "--from-inbox", "--data-dir", config.data_dir])
    cli.main()
    store = Store(config)
    try:
        assert [n["content"].strip() for n in store.all_nodes(limit=5)] == [TEXT]
    finally:
        store.close()
    assert parse_frontmatter(item)[0]["processed"]


def test_a_padded_title_that_several_nodes_share_links_to_none(graph, model, monkeypatch):
    store, cfg = graph
    twins = [store.add_node("Alpha service", body) for body in ("One.", "Another.")]
    beta = store.add_node("Beta cache", "Described by hand.")
    model([dict(LINK, from_title=" Alpha service ", type="blocks")])
    _learn(graph, monkeypatch)
    assert not [e for e in store.edges_to(beta) if e["from_id"] in twins and e["type"] == "blocks"]
    messages = [e["msg"] for e in read_degraded_events(cfg)]
    assert any("several nodes" in msg for msg in messages)
    assert not any("Alpha" in msg for msg in messages)


def test_inbox_items_that_begin_alike_get_their_own_titles(tmp_path, raw_reply, monkeypatch):
    from kindex import cli
    raw_reply(dict(NOTHING, decisions=[{"title": "Keep the old queue"}]))
    config = Config(data_dir=str(tmp_path / "data"))
    config.inbox_dir.mkdir(parents=True)
    start = "The same opening words for every item in this inbox, well past sixty characters, then "
    bodies = [start + end for end in ("one", "two", "three", "two")]
    for number, body in enumerate(bodies):
        (config.inbox_dir / f"{number}.md").write_text(body)
    monkeypatch.setattr("sys.argv", ["kin", "learn", "--from-inbox", "--data-dir", config.data_dir])
    cli.main()
    store = Store(config)
    try:
        nodes = store.all_nodes(limit=10)
    finally:
        store.close()
    assert sorted(n["content"].strip() for n in nodes) == sorted(set(bodies))
    assert len({n["title"] for n in nodes}) == 3


def test_a_padded_title_is_not_taken_for_a_node_id(graph, model, monkeypatch):
    store, _ = graph
    other = store.add_node("Something else", "Unrelated.")
    beta = store.add_node("Beta cache", "Described by hand.")
    model([dict(LINK, from_title=f" {other} ", type="blocks")])
    _learn(graph, monkeypatch)
    assert not [e for e in store.edges_to(beta) if e["from_id"] == other]


def test_an_inbox_item_seen_before_is_not_added_again_after_a_rename(tmp_path, raw_reply, monkeypatch):
    from kindex import cli
    raw_reply(dict(NOTHING, decisions=[{"title": "Keep the old queue"}]))
    config = Config(data_dir=str(tmp_path / "data"))
    config.inbox_dir.mkdir(parents=True)
    start = "The same opening words for every item in this inbox, well past sixty characters, then "
    # A secret is stored redacted, and must still be recognised.
    second = start + "two, api_key=sk-ant-api03-" + "a1B2" * 12
    monkeypatch.setattr("sys.argv", ["kin", "learn", "--from-inbox", "--data-dir", config.data_dir])
    for name, body in (("0", start + "one"), ("1", second)):
        (config.inbox_dir / f"{name}.md").write_text(body)
    cli.main()
    store = Store(config)
    try:
        [first] = [n for n in store.all_nodes(limit=10) if n["content"].strip().endswith("one")]
        store.update_node(first["id"], title="Renamed")
        (config.inbox_dir / "2.md").write_text(second)
        cli.main()
        assert len(store.all_nodes(limit=10)) == 2
    finally:
        store.close()


@pytest.fixture
def inbox(tmp_path, monkeypatch):
    """Runs the inbox over the given texts; returns the notes and what is done."""
    from kindex import cli
    from kindex.vault import parse_frontmatter
    config = Config(data_dir=str(tmp_path / "data"))
    config.inbox_dir.mkdir(parents=True)
    monkeypatch.setattr("sys.argv", ["kin", "learn", "--from-inbox", "--data-dir", config.data_dir])

    def run(**items):
        for name, text in items.items():
            (config.inbox_dir / f"{name}.md").write_text(text)
        cli.main()
        store = Store(config)
        try:
            notes = store.all_nodes(limit=20)
        finally:
            store.close()
        return notes, {f.stem: bool(parse_frontmatter(f)[0].get("processed"))
                       for f in config.inbox_dir.glob("*.md")}
    return run


def test_a_bare_phrase_does_not_stand_in_for_an_inbox_item(inbox, raw_reply):
    """Keywords find "Billing Service" and no text for it."""
    raw_reply({"concepts": "broken"})
    text = "For the Billing Service we decided to keep the old queue because replay is cheap."
    notes, done = inbox(a=text)
    assert text in [n["content"].strip() for n in notes]
    assert done == {"a": True}


def test_an_inbox_item_about_a_known_concept_is_not_lost(inbox, raw_reply):
    raw_reply(dict(NOTHING, concepts=[{"title": "Queue", "content": "First."}]))
    inbox(a="The first text about it")
    raw_reply(dict(NOTHING, concepts=[{"title": "Queue", "content": "Second."}]))
    notes, done = inbox(b="The second text about it")
    assert [n["content"].strip() for n in notes if n["title"] != "Queue"] == ["The second text about it"]
    assert done == {"a": True, "b": True}


@pytest.mark.parametrize("line", [
    "api_key={} is what the old queue was using until",
    "We moved the old queue off the shared account, api_key={} then",
    "Cookie: session={}",
])
def test_inbox_titles_differ_when_only_a_secret_did(inbox, raw_reply, line):
    raw_reply(dict(NOTHING, decisions=[{"title": "Keep the old queue"}]))
    notes, _ = inbox(**{name: f"{line.format(name * 24)}\nitem {name}" for name in "abc"})
    assert len(notes) == len({n["title"] for n in notes}) == 3
    assert not any(name * 24 in n["title"] + n["content"] for n in notes for name in "abc")


def test_an_inbox_item_already_saved_is_done_when_the_reply_is_partly_unreadable(inbox, raw_reply):
    text = "the lamp is on and the door is open"
    raw_reply(dict(NOTHING, decisions=[{"title": "Keep the lamp"}]))
    inbox(a=text)
    raw_reply({"concepts": "broken", "decisions": [{"title": "Keep the lamp"}]})
    notes, done = inbox(b=text)
    assert len(notes) == 1 and done == {"a": True, "b": True}


def test_one_new_concept_does_not_hide_one_that_could_not_be_added(inbox, raw_reply):
    raw_reply(dict(NOTHING, concepts=[{"title": "Queue", "content": "First."}]))
    inbox(a="The first text about it")
    raw_reply(dict(NOTHING, concepts=[{"title": "Queue", "content": "Second."},
                                      {"title": "Ledger", "content": "New."}]))
    notes, done = inbox(b="The second text about it")
    assert {n["content"].strip() for n in notes} == {"First.", "New.", "The second text about it"}
    assert done == {"a": True, "b": True}


def test_an_inbox_item_already_saved_needs_no_model(inbox, raw_reply, monkeypatch):
    text = "the lamp is on and the door is open"
    raw_reply(dict(NOTHING, decisions=[{"title": "Keep the lamp"}]))
    inbox(a=text)
    asked = []
    monkeypatch.setattr("kindex.extract._get_client", lambda *a, **k: asked.append(1))
    notes, done = inbox(b=text)
    assert len(notes) == 1 and done == {"a": True, "b": True} and not asked


def test_concepts_that_were_all_added_need_no_copy_of_the_item(inbox, raw_reply):
    raw_reply(dict(NOTHING, concepts=[{"title": "Queue", "content": "One."}, {"title": "Ledger", "content": "Two."}]))
    notes, _ = inbox(a="A text about both")
    assert {n["content"] for n in notes} == {"One.", "Two."}


def test_a_keyword_fragment_does_not_stand_in_for_an_unreadable_reply(inbox, raw_reply):
    raw_reply({"concepts": "broken"})
    text = "We learned that replay is cheap. We decided to keep the old queue until March."
    notes, done = inbox(a=text)
    assert text in [n["content"].strip() for n in notes] and done == {"a": True}


def _inbox_replies():
    """Every pair of things a reply can say about one fact, FACT-1 and FACT-2."""
    def says(n):
        fact = f"FACT-{n} holds."
        return {
            "new": {"title": f"New {n}", "content": fact},
            "known": {"title": f"Known {n}", "content": fact},
            "untitled": {"content": fact},
            "empty title": {"title": " ", "content": fact},
            "title not text": {"title": [n], "content": fact},
            "content as list": {"title": f"Listed {n}", "content": [fact]},
            "bad type": {"title": f"Typed {n}", "content": fact, "type": "pattern"},
        }
    for first in says(1):
        for second in says(2):
            yield pytest.param([says(1)[first], says(2)[second]], id=f"{first} + {second}")


@pytest.mark.parametrize("concepts", _inbox_replies())
def test_no_fact_is_lost_from_an_inbox_item_that_is_done(inbox, raw_reply, concepts):
    raw_reply(dict(NOTHING, concepts=[{"title": f"Known {n}", "content": "Older."} for n in (1, 2)]))
    inbox(seed="something older about both")
    raw_reply(dict(NOTHING, concepts=concepts))
    notes, done = inbox(item="the item says that FACT-1 holds. it also says that FACT-2 holds.")
    graph_text = " ".join(n["content"] for n in notes)
    # A reply in which nothing has a title is unusable, and keywords find nothing
    # here either: that item waits for the next run. Any other is saved and done.
    unusable = not any(isinstance(c.get("title"), str) and c["title"].strip() for c in concepts)
    assert done["item"] is not unusable
    assert unusable or ("FACT-1" in graph_text and "FACT-2" in graph_text)


def test_an_item_saved_word_for_word_by_a_concept_is_not_added_twice(inbox, raw_reply):
    text = "the lamp is on and the door is open"
    raw_reply({"concepts": [{"title": "Lamp", "content": text}], "questions": "broken"})
    notes, done = inbox(a=text)
    assert [n["content"].strip() for n in notes] == [text] and done == {"a": True}
