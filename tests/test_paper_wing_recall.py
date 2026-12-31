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

    def check(order, sample, copies, *, gain):
        build_sample.return_value = sample
        trial.extract.side_effect = lambda text, existing: copies[text]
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
        assert gate["beats_baseline"] is gain
        assert report["passes_gate"] is gain

    for order, sample, gain in cases:
        copies = {row["content"]: _composed_copy(row["content"]) for row in sample}
        check(order, sample, copies, gain=gain)

    # Python 3.12 can compose the macron but lacks these Unicode 16 pairs.
    # Supply the NFC copy independently and include it verbatim for grounding.
    for split, nfc in (
        # Gurung Khema vowel sign OO, fully and partially decomposed.
        ("\U00016100\U0001611e\U00016129\U0001611f", "\U00016100\U00016127"),
        ("\U00016100\U0001611e\U00016124", "\U00016100\U00016127"),
        # Overlapping Tulu-Tigalari and Kirat Rai compositions.
        ("\U0001138b\U000113c7", "\U0001138e\U000113b8"),
        ("\U00016d63\U00016d68", "\U00016d6a"),
        # A dot below does not block the Todhri dot above.
        ("\U000105d2\u0323\u0307", "\U000105c9\u0323"),
        # The same holds for Ol Onal ikir, a Unicode 16 mark of class 220.
        ("\U000105d2\U0001e5ef\u0307" * 2, "\U000105c9\U0001e5ef" * 2),
        # A class-9 Tulu-Tigalari virama also permits a native composition.
        ("e\U000113ce\u0301", "\u00e9\U000113ce"),
    ):
        known = "o\u0304=" + nfc
        quoted = "o\u0304=" + split
        composed = "\u014d=" + nfc
        content = f'"{quoted}" {composed}' + " fold." * 34
        copy = extractors.ExtractionResult(engine="copy", concepts=[{"title": composed}])
        for order, title in product(orders, (known, quoted)):
            sample = [{"id": "vowel", "title": title, "content": content}]
            check(order, sample, {content: copy}, gain=False)

    # U+0897 (Arabic pepet) shares the madda's class. The hamza below
    # must move ahead of both and compose with the alef.
    composed = "\u0628\u0625\u0653\u0897"
    split = "\u0628\u0627\u0653\u0897\u0655"
    copy = extractors.ExtractionResult(engine="copy", concepts=[{"title": composed}])
    for order, quoted in product(orders, (split, composed)):
        content = f'"{quoted}" {composed}' + " fold." * 34
        sample = [{"id": "wing", "title": composed, "content": content}]
        check(order, sample, {content: copy}, gain=False)

    # Both the acute accent and Garay vowel sign E share class 230 with
    # the dot above, so either one blocks composition.
    assert extract_eval._similar("\U000105d2\u0301\u0307", "\U000105c9\u0301") == 0.4
    assert extract_eval._similar("\U000105d2\U00010d69\u0307", "\U000105c9\U00010d69") == 0.4
    # Gurung Khema O and OO remain distinct even though two parts match.
    assert extract_eval._similar(
        "\U00016100\U0001611e\U0001611e\U0001611f", "\U00016100\U00016127"
    ) == 0.5
