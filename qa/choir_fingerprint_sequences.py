"""Offline seating guides retain the notes used for each preparation."""

import json
import random
from copy import copy
from dataclasses import asdict, dataclass

import pytest

from kindex.mode_primer import (
    ExtractionRequest,
    ModeFingerprint,
    build_extraction_input,
    parse_extraction_output,
)

FULL = "## Primer\nSeat the choir.\n## Boundary\nKeep aisles clear.\n## Permissions\nSwap seats."
REVERSED = "## Permissions\nSwap seats.\n## Boundary\nKeep aisles clear.\n## Primer\nSeat the choir."
TRUNCATED = "## Primer\nSeat the choir.\n## Boundary\nKeep aisles clear."


@pytest.mark.parametrize("edit", ["decision", "style"])
def test_reused_notes(edit):
    notes = ModeFingerprint(decisions=["Front row"], style_observations="Brief")
    guide = parse_extraction_output(FULL, "Choir", notes)
    if edit == "decision":
        notes.decisions[0] = "Rear row"
    else:
        notes.style_observations = None
    saved = json.loads(guide.to_json())["fingerprint"]
    assert saved["decisions"] == ["Front row"]
    assert saved["style_observations"] == "Brief"


@pytest.mark.parametrize("seed", range(10))
def test_choir_sequence(seed):
    rng = random.Random(seed)
    notes = ModeFingerprint(decisions=["Front row"])
    guides = []
    for step in range(50):
        action = (0, 1, 3, 2, 4)[step % 5]
        if action < 3:
            raw = (FULL, REVERSED, TRUNCATED)[action]
            name = f"Choir {step}"
            expected = {
                "name": name,
                "primer": "Seat the choir.",
                "boundary": "Keep aisles clear.",
                "permissions": "" if raw == TRUNCATED else "Swap seats.",
                "version": 1,
            }
            snapshot = asdict(notes)
            preparation = build_extraction_input(name, notes)
            guide = parse_extraction_output(raw, name, notes)
            assert guide.to_export() == expected
            guides.append((guide, dict(expected, fingerprint=snapshot), preparation))
        elif action == 3:
            for field in ("concepts", "decisions", "questions", "constraints", "watches"):
                getattr(notes, field).append(f"Seat {rng.randrange(100)}")
            notes.style_observations = rng.choice([None, "Brief", "Detailed"])
        else:
            guide, expected, preparation = rng.choice(guides)
            restored = ModeFingerprint(**json.loads(guide.to_json())["fingerprint"])
            assert build_extraction_input(guide.name, restored) == preparation
            notes = restored

        for guide, expected, _ in guides:
            assert json.loads(guide.to_json()) == expected, step


@pytest.mark.parametrize("second_name", ["A", "B"])
@pytest.mark.parametrize("reverse", [False, True])
def test_overlapping_preparations(second_name, reverse):
    notes = ModeFingerprint(decisions=["Front row"], style_observations="Brief")
    first = ExtractionRequest("A", notes)
    notes.decisions[0] = "Rear row"
    notes.style_observations = None
    second = ExtractionRequest(second_name, notes)

    requests = [("A", first, ["Front row"], "Brief"), (second_name, second, ["Rear row"], None)]
    if reverse:
        requests.reverse()
    for name, request, decisions, style in requests:
        guide = request.parse(FULL)
        assert guide.name == name
        assert guide.fingerprint.decisions == decisions
        assert guide.fingerprint.style_observations == style
        restored = ModeFingerprint(**json.loads(guide.to_json())["fingerprint"])
        assert build_extraction_input(name, restored) == request.prompt

    # A standalone parse after completion must see the current notes.
    assert parse_extraction_output(FULL, "A", notes).fingerprint == notes


def test_preview_does_not_affect_standalone_parse():
    notes = ModeFingerprint(decisions=["Front row"])
    assert "Front row" in build_extraction_input("Choir", notes)
    notes.decisions[0] = "Rear row"
    assert parse_extraction_output(FULL, "Choir", notes).fingerprint.decisions == ["Rear row"]


def test_shallow_copy_has_independent_preparation():
    notes = ModeFingerprint(style_observations="Brief")
    build_extraction_input("Choir", notes)
    other = copy(notes)
    other.style_observations = None
    assert parse_extraction_output(FULL, "Choir", other).fingerprint.style_observations is None
    assert parse_extraction_output(FULL, "Choir", notes).fingerprint.style_observations == "Brief"


def test_subclass_metadata_stays_out_of_snapshot():
    @dataclass
    class AnnotatedFingerprint(ModeFingerprint):
        annotation: str = "Draft"

    notes = AnnotatedFingerprint(decisions=["Front row"])
    guide = parse_extraction_output(FULL, "Choir", notes)
    assert guide.fingerprint == ModeFingerprint(decisions=["Front row"])


@pytest.mark.parametrize("prepare", [False, True])
def test_snapshot_metadata_field(prepare):
    @dataclass
    class RecordedFingerprint(ModeFingerprint):
        snapshot: str = "2026-12-30"

    notes = RecordedFingerprint(decisions=["Front row"])
    if prepare:
        guide = ExtractionRequest("Choir", notes).parse(FULL)
    else:
        guide = parse_extraction_output(FULL, "Choir", notes)
    notes.decisions.clear()
    assert guide.fingerprint == ModeFingerprint(decisions=["Front row"])
    assert guide.to_export() == {
        "name": "Choir",
        "primer": "Seat the choir.",
        "boundary": "Keep aisles clear.",
        "permissions": "Swap seats.",
        "version": 1,
    }
