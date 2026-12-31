"""Offline cue sheet replays with independent local source notes."""

import json
import random
from copy import deepcopy
from dataclasses import asdict

import pytest

from kindex.mode_primer import ModeFingerprint, build_extraction_input, parse_extraction_output

SECTIONS = {
    "primer": "We compare lighting cues.",
    "boundary": "Each change has a clear signal.",
    "permissions": "We can revisit the opening.",
}
HEADINGS = {
    "concepts": "Concepts (what was understood):",
    "decisions": "Decisions (what was resolved):",
    "questions": "Open questions (what's still unresolved):",
    "constraints": "Constraints (what must hold):",
    "watches": "Watches (what needs monitoring):",
}
FIELDS = tuple(HEADINGS)
WATCH = "Check the amber fade"


def replay(name, fingerprint, sources, order):
    expected = {field: sources.get(field, []) for field in FIELDS}
    expected["style_observations"] = sources.get("style_observations")
    portable = {
        "name": name,
        "version": 1,
        **{key: text if key in order else "" for key, text in SECTIONS.items()},
    }
    raw = "\n".join(f"## {key.title()}\n{SECTIONS[key]}" for key in order)
    preparation = build_extraction_input(name, fingerprint)
    lines = [f"Mode name: {name}", ""]
    for field, heading in HEADINGS.items():
        if expected[field]:
            lines.append(heading)
            lines.extend(f"  - {note}" for note in expected[field])
            lines.append("")
    if expected["style_observations"]:
        lines.append(f"Communication style: {expected['style_observations']}")
    assert preparation == "\n".join(lines)

    primer = parse_extraction_output(raw, name, fingerprint)
    assert asdict(primer.fingerprint) == expected
    record = json.loads(primer.to_json())
    assert record == {**portable, "fingerprint": expected}
    assert primer.to_export() == portable

    restored = ModeFingerprint(**record["fingerprint"])
    assert asdict(restored) == expected
    assert build_extraction_input(name, restored) == preparation
    return restored


@pytest.mark.parametrize("sources", [
    {"watches": [WATCH]},
    {"watches": [WATCH], "style_observations": None},
    {"watches": [WATCH], "style_observations": ""},
    {"watches": [WATCH], "style_observations": "Brief cues"},
    {"style_observations": "Brief cues"},
    {},
])
def test_watch_and_style_are_independent(sources):
    first = replay("Opening", ModeFingerprint(**deepcopy(sources)), sources, list(SECTIONS))
    other = {"watches": ["Check the curtain"], "style_observations": "Quiet"}
    replay("Finale", ModeFingerprint(**deepcopy(other)), other, ["boundary"])
    replay("Opening", first, sources, list(reversed(SECTIONS)))


@pytest.mark.parametrize("seed", range(10))
def test_interleaved_cue_sheets(seed):
    rng = random.Random(seed)
    for scene in range(10):
        # Keep one view across interruptions while the other has different notes.
        left = {"watches": [WATCH]} if scene == 0 else {
            field: [f"{field} {scene}a", f"{field} {scene}b"]
            for field in FIELDS
            if scene == 1 or rng.choice([True, False])
        }
        right = {} if scene == 0 else {
            **{field: [f"Balcony {scene} {field}"] for field in FIELDS},
            "style_observations": rng.choice(["", "Soft | bright\nHold "]),
        }
        sources = {"Stage": left, "Balcony": right}
        views = {name: ModeFingerprint(**deepcopy(notes)) for name, notes in sources.items()}
        for step, name in enumerate(("Stage", "Balcony", "Stage", "Balcony", "Stage")):
            order = rng.sample(list(SECTIONS), 3)
            if step in (1, 2):
                order = order[:rng.randint(1, 2)]
            views[name] = replay(name, views[name], sources[name], order)
