"""Canonical spelling alone must not earn a recall win over keyword extraction."""

from copy import deepcopy
from itertools import product
from random import Random
from unicodedata import normalize
from unittest.mock import Mock

import pytest

from kindex import extract_eval, extractors


def _composed_copy(text):
    term, _, description = text.partition(" ")
    return extractors.ExtractionResult(
        engine="copy",
        concepts=[{"title": normalize("NFC", term.strip('"')), "content": description}],
    )


@pytest.mark.parametrize("seed", range(10))
def test_paper_wing_recall(monkeypatch, seed):
    orders = (("keyword", "copy"), ("copy", "keyword"))
    titles = (("wing", "쌍날개"), ("star", "별접이"))
    forms = ("NFC", "NFD")
    cases = []
    for order, (key, title), known, source, folds in product(
        orders, titles, forms, forms, (0, 34, 512)
    ):
        row = {
            "id": key,
            "title": normalize(known, title),
            "content": f'"{normalize(source, title)}"' + " fold." * folds,
        }
        cases.append((order, [row], False))

    # Both engines need lowercase and trim for the first match. On the second
    # row keyword finds only 볕점잎. It shares no NFC syllables with 별접이,
    # but six matching Jamo in NFD would score 12/17, above the 0.62 threshold.
    for order in orders:
        sample = [
            {"id": "wing", "title": "   Wing   ", "content": '"WING"' + " fold." * 34},
            {"id": "star", "title": "별접이", "content": '별접이 "볕점잎"' + " fold." * 34},
        ]
        cases.append((order, sample, True))
    assert len(cases) == 50
    Random(seed).shuffle(cases)

    build_sample = Mock()
    trial = Mock()
    engines = {"keyword": extractors.KeywordExtractor(), "copy": trial}
    monkeypatch.setattr(extract_eval, "build_sample", build_sample)
    monkeypatch.setattr(extractors, "get_extractor", lambda name, **kwargs: engines[name])

    for order, sample, gain in cases:
        build_sample.return_value = sample
        copies = {row["content"]: _composed_copy(row["content"]) for row in sample}
        trial.extract.side_effect = lambda text, existing, results=copies: results[text]
        before = deepcopy((sample, copies))
        report = extract_eval.run_eval(None, None, engines=order)
        assert (sample, copies) == before
        for name in order:
            score = report["scores"][name]
            expected = 0.5 if gain and name == "keyword" else 1.0
            assert score["errors"] == 0
            assert score["grounding_precision"] == 1.0
            assert score["recall"] == expected, (order, sample[0]["title"], name)
            assert score["mean_best_similarity"] == expected
        gate = report["gate"]["copy"]
        assert gate["clears_grounding_floor"] is True
        assert gate["recall_delta"] == (0.5 if gain else 0.0)
        assert gate["beats_title_recall"] is gain
        assert report["passes_gate"] is gain
