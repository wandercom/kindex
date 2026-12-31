"""Whole-word relevance and atomic packing of invented herbarium sheets."""

from copy import deepcopy
from hashlib import sha256
from random import Random

import pytest

from kindex.evidence_organizer import decode, organize


def _sheet(key, text, *, kind="fact", link=None):
    raw = text.encode("utf-8")
    return {
        "id": key, "kind": kind, "text": text,
        "source": {
            "node_id": key, "source_sha256": sha256(raw).hexdigest(),
            "start_byte": 0, "end_byte": len(raw),
            "valid_from": "2032-02-29T00:00:00Z", "valid_until": None,
        },
        "roles": {role: [] for role in (
            "actor", "scope", "conditions", "exceptions", "event_time", "report_time"
        )},
        "links": [] if link is None else [{"to": link[0], "relation": link[1]}],
    }


def _check(query, records, groups, *, budget=16384, omit="", protected="", order="relevance"):
    """Each group is a string of one-letter IDs in expected delivery order."""
    request = {
        "query": query, "records": records, "protected_ids": list(protected),
        "budget_bytes": budget, "order": order,
    }
    original = deepcopy(request)
    result = organize(request)
    assert request == original
    assert result["order"] == order
    assert result["components"] == [
        {"ids": list(group), "protected": bool(set(group) & set(protected)),
         "included": group[0] not in omit}
        for group in groups
    ]
    assert result["protected_complete"] is True
    assert result["omissions"] == [
        {"id": key, "reason": "component_budget"} for key in sorted(omit)
    ]
    ids = [key for group in groups for key in group if key not in omit]
    assert result["included_ids"] == ids
    by_id = {sheet["id"]: sheet for sheet in records}
    delivered = [by_id[key] for key in ids]
    payload = result["model_text"].encode("utf-8")
    assert result["utf8_bytes"] == len(payload) <= budget
    assert result["text_sha256"] == sha256(payload).hexdigest()
    assert result["body_bytes"] == sum(len(sheet["text"].encode()) for sheet in delivered)
    assert decode(result["model_text"]) == {"query": query, "records": delivered}


@pytest.mark.parametrize("seed", range(10))
def test_herbarium_word_order(seed):
    rng = Random(seed)
    # Five rounds, two arrival orders, five organize calls per order.
    # É is the same UTF-8 width as İ and ǰ but folds without a combining mark.
    for index, prefix in enumerate(("İ", "É", "ǰ", "İ", "ǰ")):
        word = "moss" if index < 3 else rng.choice(("sage", "pine", "reed", "aloe"))
        other, note, spare = rng.sample(("fern", "leaf", "root", "stem", "seed"), 3)
        for reverse in (False, True):
            step = -1 if reverse else 1
            pair = [_sheet("a", prefix + word), _sheet("b", word)][::step]
            _check(word, pair, ["b", "a"], budget=747, omit="a")

            # The first word of the query must not contribute its suffix.
            query = f"{prefix}{word}_{other.upper()}"
            choices = [_sheet("a", word), _sheet("b", other)][::step]
            _check(query, choices, ["b", "a"])

            # b matches both words. Repeating grass in the query and in a
            # leaves a and c tied on one distinct word each, in arrival order.
            repeats = [
                _sheet("a", "Graß GRASS grass"),
                _sheet("b", f"grass_{word}"),
                _sheet("c", word),
            ][::step]
            tied = ["a", "c"][::step]
            _check(f"GRASS Graß grass {word}", repeats, ["b", *tied])

            # Either pair fits alone. Only the pair containing b matches.
            c = _sheet("c", note, link=("a", "contradicts"))
            d = _sheet("d", note, link=("b", "supersedes"))
            e = _sheet("e", spare)
            decoy, match = ("ca", "db") if reverse else ("ac", "bd")
            sheets = [d, pair[0], c, pair[1], e] if reverse else [pair[0], c, pair[1], d, e]
            ranked = [match, decoy, "e"]
            _check(word, sheets, ranked, budget=940, omit="ace")

            if index == 0:
                native = ranked if reverse else [decoy, match, "e"]
                _check(word, sheets, native, order="native")
            elif index == 1:
                kinds = [_sheet("a", prefix + word), _sheet("b", word, kind="principle")]
                _check(word, kinds[::step], ["a", "b"])
            elif index == 2:
                _check(word, sheets, [decoy, match, "e"], protected="c", budget=940, omit="bde")
            elif index == 3:
                _check(word, sheets, ranked, budget=1100, omit="ac")
            else:
                _check(prefix + word.upper(), pair, ["a", "b"])
