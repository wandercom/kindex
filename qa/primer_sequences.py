"""Offline round trips for recorded mode primer examples."""

import json
import random

import pytest

from kindex.mode_primer import ModeFingerprint, build_extraction_input, parse_extraction_output

STYLE = "Short entries\nfaint | bright "
SECTIONS = {
    "primer": "Compare sketches.",
    "boundary": "Keep proportions.",
    "permissions": "Ask for another angle.",
}


def test_style_round_trip():
    fingerprint = ModeFingerprint(style_observations=STYLE)
    raw = "## Primer\nCompare sketches.\n## Boundary\nKeep proportions.\n## Permissions\nAsk for another angle."
    before = build_extraction_input("Sketch", fingerprint)
    primer = parse_extraction_output(raw, "Sketch", fingerprint)
    record = json.loads(primer.to_json())
    assert record["fingerprint"]["style_observations"] == STYLE
    restored = ModeFingerprint(**record["fingerprint"])
    assert build_extraction_input("Sketch", restored) == before
    assert "fingerprint" not in primer.to_export()


@pytest.mark.parametrize("seed", range(10))
def test_primer_sequence(seed):
    rng = random.Random(seed)
    # Resume earlier examples after preparing others, including truncated records.
    examples = []
    for step in range(50):
        if step % 5 == 4:
            primer, expected, preparation = rng.choice(examples[:-1])
        else:
            name = f"Sketch {step}"
            note = (None, "", STYLE, "  Quiet | bold ")[step % 5]
            fingerprint = ModeFingerprint() if note is None else ModeFingerprint(style_observations=note)
            order = rng.sample(list(SECTIONS), 3)
            if step % 5 == 3:
                order = order[:rng.choice([1, 2])]
            raw = "\n".join(f"## {key.title()}\n{SECTIONS[key]}" for key in order)
            primer = parse_extraction_output(raw, name, fingerprint)
            expected = {
                "name": name,
                "version": 1,
                **{key: value if key in order else "" for key, value in SECTIONS.items()},
                "fingerprint": {
                    "concepts": [], "decisions": [], "questions": [],
                    "constraints": [], "watches": [], "style_observations": note,
                },
            }
            preparation = f"Mode name: {name}\n"
            if note:
                preparation += f"\nCommunication style: {note}"
            examples.append((primer, expected, preparation))

        record = json.loads(primer.to_json())
        assert record == expected
        assert primer.to_export() == {k: v for k, v in expected.items() if k != "fingerprint"}

        restored = ModeFingerprint(**record["fingerprint"])
        assert build_extraction_input(primer.name, primer.fingerprint) == preparation
        assert build_extraction_input(record["name"], restored) == preparation
        context = rng.choice([None, "", f"Layer {step}"])
        injection = "\n\n".join(["---", *(expected[key] for key in SECTIONS)])
        if context:
            injection += f"\n\n---\n\nPrior context (structural residue, not transcript):\n\n{context}"
        assert primer.to_injection(context) == injection
