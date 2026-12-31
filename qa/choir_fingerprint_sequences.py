"""Offline seating guides retain the notes used for each preparation."""

import json
import random
from dataclasses import asdict

import pytest

from kindex.mode_primer import ModeFingerprint, build_extraction_input, parse_extraction_output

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
        action = step % 5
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
            preparation = build_extraction_input(name, notes)
            snapshot = asdict(notes)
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
