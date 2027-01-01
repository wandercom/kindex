"""Offline noun phrases retain the head noun from each occurrence."""

import hashlib
import json
import random
from contextlib import closing
from time import process_time

import pytest

from kindex.config import Config
from kindex.daemon import _process_inbox
from kindex.extract import keyword_extract
from kindex.extractors import KeywordExtractor, stage_candidates
from kindex.store import Store


@pytest.mark.parametrize(("text", "expected"), [
    ("rain band model. rain band pattern", ["rain band model", "rain band pattern"]),
    ("rain band pattern. rain band model", ["rain band pattern", "rain band model"]),
    ("rain band model", ["rain band model"]),
    ("rain band pattern", ["rain band pattern"]),
    ("rain band model. rain band model", ["rain band model"]),
    ("rain band model. wind speed pattern", ["rain band model", "wind speed pattern"]),
    ("rain band model. Rain Band  Pattern", ["Rain Band  Pattern", "rain band model"]),
    ('rain band pattern. "rain  band pattern"', ["rain band pattern"]),
    ("rain band data. rain band  model", ["rain band model"]),
    ("", []),
])
def test_noun_phrase_titles(text, expected):
    assert [item["title"] for item in keyword_extract(text)["concepts"]] == expected


@pytest.mark.parametrize("wrap", ["", "\n"])
def test_long_inbox_spacing_is_scanned_once(wrap):
    padding = " " * 40_000
    text = f"rain{padding}{wrap}band model"
    start = process_time()
    concepts = keyword_extract(text)["concepts"]
    elapsed = process_time() - start
    assert [item["title"] for item in concepts] == ["rain band model" if wrap else text]
    assert concepts[0]["context"] == text
    # CPU time excludes scheduling delays on shared CI runners.
    assert elapsed < 2


def test_quoted_noun_regexes_preserve_significant_spaces():
    result = keyword_extract('Compare regexes "rain band model" and "rain band  model".')
    assert [item["title"] for item in result["concepts"]] == [
        "rain band model", "rain band  model",
    ]


@pytest.mark.parametrize("literal", ["rain\tband model", "rain band\tmodel"])
def test_quoted_regexes_preserve_literal_tabs(literal):
    result = keyword_extract(f'Compare regexes "{literal}" and "rain band model".')
    assert [item["title"] for item in result["concepts"]] == [literal, "rain band model"]


def test_quoted_regexes_preserve_significant_spaces():
    result = keyword_extract('Compare regexes "^a b$" and "^a  b$".')
    assert [item["title"] for item in result["concepts"]] == ["^a b$", "^a  b$"]


@pytest.mark.parametrize("seed", range(10))
def test_reviewed_phrases_survive_reopen(tmp_path, seed):
    clauses = ["rain band model", "rain band pattern", "rain band model", "wind speed theory"]
    random.Random(seed).shuffle(clauses)
    expected = ["rain band model", "rain band pattern", "wind speed theory"]
    check_reviewed_phrases(tmp_path, ". ".join(clauses), expected)


@pytest.mark.parametrize("text", [
    "rain band model. rain band pattern",
    "rain band pattern. rain band model",
])
def test_exact_input_survives_reopen(tmp_path, text):
    check_reviewed_phrases(tmp_path, text, ["rain band model", "rain band pattern"])


@pytest.mark.parametrize(("text", "model_source"), [
    ("rain\nband model. rain band pattern. rain band model", "rain\nband model"),
    ("rain band model. rain band pattern. rain\nband model", "rain band model"),
    ("rain band\r\nmodel. rain band pattern. rain band model", "rain band\nmodel"),
    ("rain band model. rain band pattern. rain band\r\nmodel", "rain band model"),
    ("rain\r\nband model. rain band pattern", "rain\nband model"),
])
def test_wrapped_prefix_survives_reopen(tmp_path, text, model_source):
    check_reviewed_phrases(
        tmp_path, text, ["rain band model", "rain band pattern"],
        sources={"rain band model": model_source},
    )


def check_reviewed_phrases(tmp_path, text, expected, *, sources=None):
    result = KeywordExtractor().extract(text, existing_titles=[])
    assert sorted(concept["title"] for concept in result.concepts) == expected
    config = Config(data_dir=str(tmp_path))
    with closing(Store(config)) as store:
        accepted = []
        for candidate in stage_candidates(store, result):
            receipt = store.accept_capture_candidate(
                candidate,
                review_token=store.candidate_review_token(candidate),
                reviewed_by="fixture reviewer",
                prov_method="phrase comparison",
            )
            assert receipt["status"] == "accepted"
            accepted.append(receipt["created_node_id"])

    with closing(Store(config)) as store:
        nodes = [store.get_node(node_id) for node_id in accepted]
        assert sorted(node["title"] for node in nodes) == expected
        for node in nodes:
            title = node["title"]
            source = (sources or {}).get(title, title)
            assert node["content"] == source
            payload = json.dumps(["keyword", title, source]).encode()
            assert node["prov_source"] == hashlib.sha256(payload).hexdigest()
            hits = store.fts_search(title)
            assert hits[0]["id"] == node["id"]
            assert sorted(hit["title"] for hit in hits) == [
                other for other in expected if set(title.split()).intersection(other.split())
            ]
            head = title.split()[-1]
            assert [hit["id"] for hit in store.fts_search(head)] == [node["id"]]


def test_inbox_preserves_learned_content(tmp_path):
    config = Config(data_dir=str(tmp_path))
    config.inbox_dir.mkdir(exist_ok=True)
    note = config.inbox_dir / "weather.md"
    note.write_text(
        "rain band model. rain band pattern. learned that rain band pattern.",
        encoding="utf-8",
    )
    with closing(Store(config)) as store:
        _process_inbox(config, store)
    assert (config.inbox_dir / ".processed" / note.name).is_file()
    with closing(Store(config)) as store:
        assert store.get_node_by_title("rain band pattern")["content"] == "rain band pattern"
