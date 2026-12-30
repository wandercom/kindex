"""Offline round trips using a recorded fictional weaving extraction."""

import json
import random
from copy import deepcopy

import pytest

from kindex.mode_primer import (
    ModeFingerprint,
    build_extraction_input,
    parse_extraction_output,
)

STYLE = "Café / Cafe\u0301"
SECTIONS = {
    "primer": "Compare the woven samples.",
    "boundary": "Keep the warp tension even.",
    "permissions": "Try a different shuttle.",
}


def prepare(fingerprint, order):
    raw = "\n".join(f"## {key.title()}\n{SECTIONS[key]}" for key in order)
    return parse_extraction_output(raw, "weaving", fingerprint)


def test_supply_style_then_save():
    fingerprint = ModeFingerprint(style_observations=STYLE)
    saved = prepare(fingerprint, SECTIONS).to_json()
    restored = ModeFingerprint(**json.loads(saved)["fingerprint"])
    assert build_extraction_input("weaving", restored) == (
        "Mode name: weaving\n\nCommunication style: Café / Cafe\u0301"
    )


@pytest.mark.parametrize("seed", [0, 1, 2, 4, 5, 6, 7, 8, 9, 10])
def test_weaving_roundtrip(seed):
    rng = random.Random(seed)
    expected = {
        "concepts": ["plain", "plain"],
        "decisions": ["Use linen"],
        "questions": ["Which reed?"],
        "constraints": ["Fixed width"],
        "watches": ["Fraying"],
    }
    fingerprint = ModeFingerprint(**deepcopy(expected))
    order = list(SECTIONS)
    actions = rng.choices(
        ["supply", "omit", "reorder", "prepare", "interrupt", "save", "export"],
        weights=[5, 2, 3, 3, 2, 6, 3],
        k=50,
    )
    for step, action in enumerate(actions):
        if action == "supply":
            style = rng.choice([STYLE, "Café", "Cafe\u0301"])
            expected["style_observations"] = style
            fingerprint.style_observations = style
        elif action == "omit":
            expected.pop("style_observations", None)
            fingerprint.style_observations = None
        elif action == "reorder":
            rng.shuffle(order)

        before = build_extraction_input("weaving", fingerprint)
        primer = prepare(fingerprint, order)
        if action == "prepare":
            assert prepare(fingerprint, order) == primer
        if action == "export":
            assert primer.to_export() == {"name": "weaving", **SECTIONS, "version": 1}
        if action == "interrupt":
            with pytest.raises(json.JSONDecodeError):
                json.loads(primer.to_json()[:-1])

        if action in ("save", "interrupt") or step == len(actions) - 1:
            record = json.loads(primer.to_json())
            fields = record.pop("fingerprint")
            assert record == {"name": "weaving", **SECTIONS, "version": 1}
            fingerprint = ModeFingerprint(**fields)
            assert vars(fingerprint) == {"style_observations": None, **expected}
            assert build_extraction_input("weaving", fingerprint) == before
