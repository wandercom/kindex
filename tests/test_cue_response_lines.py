"""Offline cue responses must survive both direct parsing and text-file replay."""

import random

import pytest

from kindex.mode_primer import ModeFingerprint, parse_extraction_output


@pytest.mark.parametrize("eol", ["\r", "\n", "\r\n"], ids=["cr", "lf", "crlf"])
@pytest.mark.parametrize(("lines", "expected"), [
    ((), ""),
    (("none",), "none"),
    (('"Go"',), '"Go"'),
    (('"Light the', 'stage"'), '"Light the stage"'),
])
def test_primer_body(eol, lines, expected):
    raw = eol.join(("## Primer", *lines))
    result = parse_extraction_output(raw, "Cue", ModeFingerprint())
    assert result.to_export()["primer"] == expected


def test_mixed_endings_keep_first_line_of_wrapped_cue():
    raw = (
        '## Primer\r"Light the\nstage"\r\n'
        "## Boundary\r\nKeep the aisle clear.\n"
        "## Permissions\nAllow pauses."
    )
    result = parse_extraction_output(raw, "Cue", ModeFingerprint())
    assert result.to_export() == {
        "name": "Cue",
        "version": 1,
        "primer": '"Light the stage"',
        "boundary": "Keep the aisle clear.",
        "permissions": "Allow pauses.",
    }


@pytest.mark.parametrize("seed", range(10))
def test_cue_response_replay(seed, tmp_path):
    rng = random.Random(seed)
    saved = []
    for step in range(50):
        action = step % 5
        if action == 4:
            # Revisit an earlier response after other cues have intervened.
            path, immediate, expected, note = rng.choice(saved[:-1])
        else:
            title = ('"Go"',) if action == 0 else ('"Raise the', 'curtain"')
            description = "A soft café light fades. " * 80 + "Hold."
            bodies = {
                "primer": title if action != 2 else ("none",),
                "boundary": () if action == 0 else (description,),
                "permissions": (f"Change cue {step}.", "Allow pauses."),
            }
            order = rng.sample(list(bodies), len(bodies))
            if action == 3:
                # Interrupted just after a heading, before the remaining section.
                order = order[:2]
                bodies[order[-1]] = ()

            lines = []
            expected = {"name": "Cue", "version": 1, "primer": "", "boundary": "", "permissions": ""}
            for key in order:
                lines.extend((f"## {key.title()}", *bodies[key]))
                expected[key] = " ".join(bodies[key])

            raw = ("\r", "\n", "\r\n")[step % 3].join(lines)
            path = tmp_path / f"cue-{step}.txt"
            path.write_bytes(raw.encode("utf-8"))
            note = f"Signal {step}"
            notes = ModeFingerprint(concepts=[note])
            immediate = parse_extraction_output(raw, "Cue", notes)
            notes.concepts.clear()
            saved.append((path, immediate, expected, note))

        snapshot = ModeFingerprint(concepts=[note])
        reopened = parse_extraction_output(path.read_text(encoding="utf-8"), "Cue", snapshot)
        assert reopened.to_export() == expected
        assert immediate.to_export() == expected
        assert immediate.fingerprint == reopened.fingerprint == snapshot
