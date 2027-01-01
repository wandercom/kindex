"""Offline grounding regressions discovered by the CI test job's pytest step."""

import random
import sqlite3
from types import SimpleNamespace

import pytest

from kindex import extract_eval, extractors
from kindex.extractors import ExtractionResult


@pytest.fixture
def store():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("CREATE TABLE nodes (id TEXT PRIMARY KEY, title, content, type, status)")
        yield SimpleNamespace(conn=conn)
    finally:
        conn.close()


INSERT = "INSERT INTO nodes VALUES (?, ?, ?, 'concept', 'active')"


def stub_engines(monkeypatch, results):
    def factory(name, **kwargs):
        return SimpleNamespace(extract=lambda text, existing: results[name])

    monkeypatch.setattr(extractors, "get_extractor", factory)


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("staged", [False, True], ids=["batch", "staged"])
def test_grounding_pairs(store, monkeypatch, seed, staged):
    cases = [
        ("“Amber”, nonetheless.", 0),
        ("“Amber”, finish: none.", 3),
        ("“Amber”, finish: “NONE”.", 3),
        ("Amber\nnone", 3),
        ("Amber\nnonetheless", 0),
        ("Amber stone_none2", 0),
        ("Amber xnone", 0),
    ]
    rows = [(str(i), "Amber", source) for i, (source, _) in enumerate(cases)]
    random.Random(seed).shuffle(rows)
    conn = store.conn
    if staged:
        for row in rows:
            with conn:
                conn.execute(INSERT, row)
    else:
        with conn:
            conn.executemany(INSERT, rows)

    sample = extract_eval.build_sample(store, min_content_chars=1)
    assert [row["content"] for row in sample] == [source for source, _ in cases]
    result = ExtractionResult(
        concepts=[{}, {"title": None}, {"title": "none"}],
        decisions=[{"title": " "}, {"title": "Amber\nnone"}],
        questions=[{}, {"question": "none"}],
    )
    stub_engines(monkeypatch, {"trial": result})
    for row, (_, expected) in zip(sample, cases):
        score = extract_eval.score_engine("trial", [row])
        assert score.errors == 0
        assert score.items_proposed == 3
        assert score.items_grounded == expected, row["content"]


@pytest.mark.parametrize("word, passes", [("Mossy", False), ("Moss", True)])
def test_gate_requires_grounding(store, monkeypatch, word, passes):
    source = f"Amber and “{word}”. " * 20
    store.conn.execute(INSERT, ("a", "Moss", source))
    stub_engines(monkeypatch, {
        "keyword": ExtractionResult(concepts=[{"title": "Amber"}]),
        "trial": ExtractionResult(concepts=[{"title": "Moss"}]),
    })
    report = extract_eval.run_eval(store, None, engines=("keyword", "trial"))
    assert report["baseline_grounding"] == 1
    assert report["gate"]["trial"]["beats_title_recall"]
    assert report["gate"]["trial"]["clears_grounding_floor"] is passes
    assert report["passes_gate"] is passes


def test_keyword_recall_uses_original_decision_title():
    decision = "adopt " + "x" * 80
    source = "We decided to " + decision + ". " + "More details. " * 20
    title = extractors.KeywordExtractor().extract(source, []).decisions[0]["title"]
    assert title == decision[:60]

    sample = [{"id": "a", "title": title, "content": source}]
    score = extract_eval.score_engine("keyword", sample)
    assert score.per_doc_best == [1.0]
    assert score.recall == 1.0
    assert score.items_proposed == 1
    assert score.items_grounded == 0


@pytest.mark.parametrize("ending, expected", [("nonetheless", 0), ("none", 1)])
def test_keyword_cut_requires_whole_word(ending, expected):
    decision = "use " * 14 + ending
    source = "We decided to " + decision + ". " + "More details. " * 20
    title = extractors.KeywordExtractor().extract(source, []).decisions[0]["title"]
    assert title == "use " * 14 + "none"

    sample = [{"id": "a", "title": title, "content": source}]
    score = extract_eval.score_engine("keyword", sample)
    assert score.errors == 0
    assert score.items_proposed == 1
    assert score.items_grounded == expected
