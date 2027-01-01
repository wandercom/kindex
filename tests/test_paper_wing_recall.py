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

    def check(order, sample, copies, *, gain, copy_recall=1.0):
        build_sample.return_value = sample
        trial.extract.side_effect = lambda text, existing: copies[text]
        before = deepcopy((sample, copies))
        report = extract_eval.run_eval(None, None, engines=order)
        assert (sample, copies) == before
        for name in order:
            score = report["scores"][name]
            expected = 0.5 if gain and name == "keyword" else copy_recall
            assert score["errors"] == 0
            assert score["documents"] == len(sample)
            assert score["documents_recalled"] == expected * len(sample)
            assert score["items_proposed"] == score["items_grounded"] == len(sample)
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

    # Reclassifying a project as a document preserves a YAML !!binary title
    # as a SQLite BLOB. Decoding it would give a false match, and even
    # str(b"wing") would cross the similarity threshold for "wing".
    for order, source in product(orders, ("쌍날개", normalize("NFD", "쌍날개"), "wing")):
        title = normalize("NFC", source)
        content = f'"{source}"' + " fold." * 34
        sample = [
            {"id": "binary", "title": title.encode("utf-8"), "content": content},
            {"id": "wing", "title": title, "content": content},
        ]
        check(order, sample, {content: _composed_copy(content)}, gain=False, copy_recall=0.5)

    for known, quoted, similarity, recalled in (
        # Binary titles can also be empty or invalid UTF-8.
        (b"", "wing", 0.0, 0),
        (b"\xffwing", "wing", 0.0, 0),
        # NFC preserves the ffi ligature, keeping this below threshold.
        ("office", "o\ufb03ce", 0.60, 0),
        # Exactly 31 matching characters out of 50 still count as recall.
        ("a" * 31 + "b" * 19, "a" * 31 + "c" * 19, 0.62, 1),
    ):
        row = {"id": "boundary", "title": known, "content": f'"{quoted}"' + " fold." * 34}
        score = extract_eval.score_engine("keyword", [row])
        assert score.errors == 0
        assert score.items_proposed == score.items_grounded == 1
        assert score.per_doc_best == [similarity]
        assert score.documents_recalled == recalled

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

    # Use explicit NFC expectations even on runtimes that predate these marks.
    for composed, split in (
        # U+0897 (Arabic pepet) shares the madda's class. The hamza below
        # must move ahead of both and compose with the alef.
        ("\u0628\u0625\u0653\u0897", "\u0628\u0627\u0653\u0897\u0655"),
        # U+1ADD (class 220) lets the acute compose across it. Composing
        # only the lowercase j with caron would put recall below threshold.
        ("J\u030c\u00e9\u1add", "J\u030ce\u1add\u0301"),
        # The dot below moves before classes 234 and 230, which also swap.
        ("\u1eb9\u1af0\u1aeb", "e\u1aeb\u1af0\u0323"),
        # Unicode 18 marks in descending order (220, 216, 21, 10, 1).
        ("\u00e9\U0001d25b\u05c8\u05c9\U0001d250\u1aee",
         "e\u1aee\U0001d250\u05c9\u05c8\U0001d25b\u0301"),
    ):
        copy = extractors.ExtractionResult(engine="copy", concepts=[{"title": composed}])
        for order, quoted in product(orders, (split, composed)):
            content = f'"{quoted}" {composed}' + " fold." * 34
            sample = [{"id": "wing", "title": composed, "content": content}]
            check(order, sample, {content: copy}, gain=False)

    # Sweep all 68 nonzero-class marks added in Unicode 17 and 18. None
    # shares the cedilla's class (202), so e + cedilla always composes.
    for codepoint in (
        0x05C8, 0x05C9, *range(0x1ACF, 0x1AF1), *range(0x10ECB, 0x10ED0),
        *range(0x10EF0, 0x10EFC), 0x1D127, 0x1D128, 0x1D250, 0x1D251, 0x1D252,
        0x1D25B, 0x1D25C, 0x1D25F, 0x1D280, 0x1D281,
        0x1E6E3, 0x1E6E6, 0x1E6EE, 0x1E6EF, 0x1E6F5,
    ):
        mark = chr(codepoint)
        assert extract_eval._similar(f"e{mark}\u0327", f"\u0229{mark}") == 1.0, hex(codepoint)

    # U+1AF0 has the same class as the acute, so it blocks composition.
    assert extract_eval._similar("e\u1af0\u0301", "\u00e9\u1af0") == 0.4

    # Both the acute accent and Garay vowel sign E share class 230 with
    # the dot above, so either one blocks composition.
    assert extract_eval._similar("\U000105d2\u0301\u0307", "\U000105c9\u0301") == 0.4
    assert extract_eval._similar("\U000105d2\U00010d69\u0307", "\U000105c9\U00010d69") == 0.4
    # Gurung Khema O and OO remain distinct even though two parts match.
    assert extract_eval._similar(
        "\U00016100\U0001611e\U0001611e\U0001611f", "\U00016100\U00016127"
    ) == 0.5
