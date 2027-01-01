"""Exact source wording and freshness in the recall cue index."""

import json
import random

import pytest

from kindex.config import Config
from kindex.recall_cues import build_cues, cue_candidates
from kindex.store import Store


WORDS = {"ﬁnishing": "finishing", "ﬂatten": "flatten"}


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


def ids(store, query, **kwargs):
    return [key for key, _ in cue_candidates(store, query, **kwargs)]


@pytest.mark.parametrize("word", WORDS)
def test_exact_before_plain(store, word):
    store.add_node("Binding", content=word, node_id="leaf")
    build_cues(store)
    assert ids(store, word) == ["leaf"]
    store.add_node("Binding", content=WORDS[word], node_id="competitor")
    build_cues(store)
    assert ids(store, word, limit=1) == ["leaf"]
    assert ids(store, WORDS[word]) == ["competitor"]
    store.update_node("leaf", title="Revised binding")
    assert ids(store, word) == ["competitor"]
    build_cues(store, node_ids=["leaf"])
    assert ids(store, word) == ["leaf", "competitor"]


def check_index(store, current, indexed):
    for query in (*WORDS, *WORDS.values()):
        exact = {key for key, word in current.items()
                 if word == query and indexed[key] == word}
        fallback = {key for key, word in current.items()
                    if word == WORDS.get(query) and indexed[key] == word}
        hits = ids(store, query)
        assert len(hits) == len(exact | fallback)
        assert set(hits[:len(exact)]) == exact
        assert set(hits[len(exact):]) == fallback

    rows = store.conn.execute(
        "SELECT source_id, cues_json FROM recall_cue_sets ORDER BY source_id"
    )
    snippets = {}
    for key, encoded in rows:
        snippet, = [c for c in json.loads(encoded) if c["support_field"] == "content"]
        word = indexed[key]
        assert (snippet["support_start"], snippet["support_end"]) == (0, len(word))
        assert snippet["text"] == "Context: " + word
        snippets[key] = word
    assert snippets == indexed


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("reverse", [False, True])
def test_refresh_order_and_rebuild(store, seed, reverse):
    rng = random.Random(seed)
    words = [*WORDS, *WORDS.values()]
    current = dict(zip(("leaf", "page", "cover", "spine"), words))
    for key, word in current.items():
        store.add_node("Binding", content=word, node_id=key)
    build_cues(store)
    indexed = current.copy()

    for _ in range(25):
        pair = rng.sample(list(current), 2)
        for key in pair:
            word = rng.choice([w for w in words if w != current[key]])
            store.update_node(key, content=word)
            current[key] = word
            check_index(store, current, indexed)
        for key in reversed(pair) if reverse else pair:
            build_cues(store, node_ids=[key])
            indexed[key] = current[key]
            check_index(store, current, indexed)
        assert build_cues(store, node_ids=pair)["unchanged"] == 2
        check_index(store, current, indexed)

    # Reconstruct only the derived index in this disposable fixture.
    with store.conn:
        store.conn.execute("DELETE FROM recall_cues_fts")
        store.conn.execute("DELETE FROM recall_cue_sets")
    assert build_cues(store)["built"] == len(current)
    check_index(store, current, current)


def test_nonligature_folding_and_token_budget(store):
    for key, word in (("script", "ᏣᎳᎩ"), ("unit", "MASS"), ("last", "needle")):
        store.add_node("Binding", content=word, node_id=key)
    build_cues(store)
    assert ids(store, "ᏣᎳᎩ") == ["script"]
    assert ids(store, "Maß") == ["unit"]
    terms = " ".join(f"unused{i}" for i in range(30))
    assert ids(store, f"µm μm {terms} needle") == ["last"]


@pytest.mark.parametrize("word", WORDS)
def test_ligature_case_variants_share_one_token_slot(store, word):
    store.add_node("Binding", content="needle", node_id="last")
    build_cues(store)
    variant = word[0] + word[1:].upper()
    terms = " ".join(f"unused{i}" for i in range(30))
    assert ids(store, f"{word} {variant} {terms} needle") == ["last"]
    assert ids(store, f"{word} {variant} {terms} extra needle") == []


@pytest.mark.parametrize("word", ["ﬁance\u0301e", "ﬁnishing Straße", "ﬁni\ue000shing"])
def test_intact_ligature_support_before_folded_competitor(store, word):
    store.add_node("Binding", content=word, node_id="leaf")
    store.add_node("Binding", content=word.casefold(), node_id="competitor")
    store.add_node("Binding", content="e", node_id="fragment")
    build_cues(store)
    assert ids(store, word) == ["leaf", "competitor"]

    store.update_node("leaf", title="Updated binding")
    assert ids(store, word) == ["competitor"]
    build_cues(store, node_ids=["leaf"])
    assert ids(store, word, limit=1) == ["leaf"]

    with store.conn:
        store.conn.execute("DELETE FROM recall_cues_fts")
        store.conn.execute("DELETE FROM recall_cue_sets")
    build_cues(store)
    assert ids(store, word) == ["leaf", "competitor"]


def test_mixed_query_deduplicates_equivalent_terms(store):
    store.add_node("Binding", content="needle", node_id="last")
    build_cues(store)
    terms = " ".join(f"unused{i}" for i in range(29))
    assert ids(store, f"ﬁnishing µm μm {terms} needle") == ["last"]


@pytest.mark.parametrize("phrase", [
    "ﬁnishing work",
    "ﬁnishing\x00 work",
    " ".join(["ﬁnishing", *(f"a{i}" for i in range(31)), "a0"]),
    " ".join(["ﬁnishing", *(f"a{i}" for i in range(32))]),
    " ".join([*(f"a{i}" for i in range(32)), "ﬂatten"]),
])
def test_exact_phrase_survives_short_plain_competitor(store, phrase):
    store.add_node("Binding " * 29, content=phrase, node_id="leaf")
    store.add_node("Binding", content=phrase.casefold(), node_id="competitor")
    build_cues(store)
    assert ids(store, phrase, limit=1) == ["leaf"]
    store.update_node("leaf", title="Revised " * 29)
    assert ids(store, phrase) == ["competitor"]
    build_cues(store, node_ids=["leaf"])
    assert ids(store, phrase) == ["leaf", "competitor"]
    with store.conn:
        store.conn.execute("DELETE FROM recall_cues_fts")
        store.conn.execute("DELETE FROM recall_cue_sets")
    build_cues(store)
    assert ids(store, phrase, limit=1) == ["leaf"]


@pytest.mark.parametrize("query", ["pump\u0338valve", "ﬁnishing\u0338valve"])
def test_combining_separator_preserves_or_recall(store, query):
    left, right = query.split("\u0338")
    store.add_node("Binding", content=left, node_id="left")
    store.add_node("Binding", content=right, node_id="right")
    build_cues(store)
    assert set(ids(store, query)) == {"left", "right"}


@pytest.mark.parametrize("query", ["\uf0b7pump", "pump\ue000valve", "pump\u0301valve"])
def test_plain_query_keeps_word_boundaries(store, query):
    store.add_node("Binding", content="pump", node_id="source")
    build_cues(store)
    assert ids(store, query) == ["source"]


@pytest.mark.parametrize("term", ["\uf0b7pump", "pump\ue000valve", "pump\u0301valve"])
def test_unrelated_ligature_keeps_plain_or_terms(store, term):
    store.add_node("Binding", content="pump", node_id="source")
    build_cues(store)
    assert ids(store, f"ﬁnishing {term}") == ["source"]
    assert ids(store, f"{term} ﬂatten") == ["source"]
