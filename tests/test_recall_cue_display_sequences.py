"""Compare stored cues and recall eligibility with independent source snapshots."""

import json
import random

import pytest
from pydantic import BaseModel

from kindex.config import Config
from kindex.recall_cues import build_cues, cue_candidates
from kindex.store import Store


class Source(BaseModel, frozen=True):
    title: str
    content: str
    intent: str
    alias: str = "Context: Lift curtain"


@pytest.fixture
def store(tmp_path, monkeypatch):
    for key in ("KIN_PROFILE", "KIN_PROJECT", "KIN_PROJECT_PATH"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.chdir(tmp_path)
    db = Store(Config(data_dir=str(tmp_path / "data")))
    try:
        yield db
    finally:
        db.close()


def prepare(store, sources):
    for key, source in sources.items():
        store.add_node(source.title, node_id=key, content=source.content,
                       aka=[source.alias], intent=source.intent)
    assert build_cues(store, node_ids=list(sources))["built"] == len(sources)


def control_snapshot(store):
    return (store.peek_node("control"), tuple(store.conn.execute(
        "SELECT * FROM recall_cue_sets WHERE source_id = 'control'"
    ).fetchone()))


def check_state(store, sources, built, control):
    assert control_snapshot(store) == control
    # All passages contain "curtain", including those covered by the alias.
    matches = [key for key, _ in cue_candidates(store, "curtain")]
    assert sorted(matches) == sorted(k for k in sources if sources[k] == built[k])
    for key, source in sources.items():
        node = store.peek_node(key)
        assert (node["title"], node["content"], node["intent"], node["aka"]) == (
            source.title, source.content, source.intent, [source.alias]
        )
        saved = built[key]
        expected = [
            ("alias", "source_alias", saved.alias, "aka", 0, len(saved.alias)),
            ("problem", "generated", "Problem: " + saved.title, "title", 0, len(saved.title)),
        ]
        spans = [saved.alias, saved.title]
        if saved.alias != "Context: " + saved.content:
            expected.append(("context", "generated", "Context: " + saved.content,
                             "content", 0, len(saved.content)))
            spans.append(saved.content)
        raw, = store.conn.execute(
            "SELECT cues_json FROM recall_cue_sets WHERE source_id = ?", (key,)
        ).fetchone()
        cues = json.loads(raw)
        assert len({cue["text"] for cue in cues}) == len(cues)
        assert [(c["kind"], c["origin"], c["text"], c["support_field"],
                 c["support_start"], c["support_end"]) for c in cues] == expected
        indexed = store.conn.execute(
            "SELECT text FROM recall_cues_fts WHERE source_id = ?", (key,)
        )
        assert [row[0] for row in indexed] == ["\n".join(spans)]


def pair():
    return {
        "first": Source(title="D\u00e9cor", content="Lift curtain slowly", intent="Opening"),
        "control": Source(title="De\u0301cor", content="Lift curtain slowly.", intent="Rehearsal"),
    }


def test_correct_passage_then_rebuild(store):
    sources = pair()
    prepare(store, sources)
    built = sources.copy()
    control = control_snapshot(store)
    check_state(store, sources, built, control)
    sources["first"] = sources["first"].model_copy(update={"content": "Lift curtain"})
    store.update_node("first", content="Lift curtain")
    check_state(store, sources, built, control)
    assert build_cues(store, node_ids=["first"])["built"] == 1
    check_state(store, sources, sources, control)


def test_rebuild_repairs_existing_duplicate_without_source_edit(store):
    sources = pair()
    sources["first"] = sources["first"].model_copy(update={"content": "Lift curtain"})
    prepare(store, sources)
    control = control_snapshot(store)

    # Recreate the old sidecar while keeping the current source fingerprint.
    raw, = store.conn.execute(
        "SELECT cues_json FROM recall_cue_sets WHERE source_id = 'first'"
    ).fetchone()
    legacy = json.loads(raw)
    legacy.append({
        "kind": "context", "origin": "generated", "text": "Context: Lift curtain",
        "support_field": "content", "support_start": 0, "support_end": len("Lift curtain"),
    })
    with store.conn:
        store.conn.execute(
            "UPDATE recall_cue_sets SET cues_json = ? WHERE source_id = 'first'",
            (json.dumps(legacy, ensure_ascii=False, sort_keys=True, separators=(",", ":")),),
        )
        store.conn.execute(
            "UPDATE recall_cues_fts SET text = ? WHERE source_id = 'first'",
            ("Context: Lift curtain\nDécor\nLift curtain",),
        )

    assert build_cues(store, node_ids=["first"])["built"] == 1
    check_state(store, sources, sources, control)
    assert build_cues(store, node_ids=["first"])["unchanged"] == 1


@pytest.mark.parametrize("seed", range(10))
def test_display_sequences(store, seed):
    rng = random.Random(seed)
    sources = pair()
    sources["plain"] = Source(
        title="Decor", content="Lift curtain", intent="Closing", alias="Stage directions"
    )
    prepare(store, sources)
    built = sources.copy()
    control = control_snapshot(store)
    check_state(store, sources, built, control)
    for action in rng.choices(["edit", "alias", "bounded", "both"], [4, 2, 3, 2], k=50):
        key, other = rng.sample(["first", "plain"], 2)
        if action == "edit":
            passage = rng.choice(["Lift curtain", "Lift curtain slowly", "Lower curtain."])
            store.update_node(key, content=passage)
            sources[key] = sources[key].model_copy(update={"content": passage})
        elif action == "alias":
            alias = rng.choice(["Context: Lift curtain", "Stage directions"])
            store.update_node(key, aka=[alias])
            sources[key] = sources[key].model_copy(update={"alias": alias})
        else:
            selected = [key] if action == "bounded" else [key, other]
            counts = build_cues(store, node_ids=[key, key, other], limit=len(selected))
            assert counts["selected"] == len(selected)
            assert counts["built"] == sum(sources[k] != built[k] for k in selected)
            for k in selected:
                built[k] = sources[k]
        check_state(store, sources, built, control)


def test_alias_covering_title_preserves_context_and_reserves_title_span():
    from kindex.recall_cues import generate_cues

    node = {
        "aka": ["Problem: Stage lights"],
        "title": "Stage lights",
        "content": "Lift curtain\nSTAGE   LIGHTS!\nDim lamps",
    }
    cues = generate_cues(node)
    assert [(cue.kind, cue.text, cue.support_field) for cue in cues] == [
        ("alias", "Problem: Stage lights", "aka"),
        ("context", "Context: Lift curtain", "content"),
        ("context", "Context: Dim lamps", "content"),
    ]
    for cue in cues[1:]:
        span = node["content"][cue.support_start:cue.support_end]
        assert cue.text == "Context: " + span
