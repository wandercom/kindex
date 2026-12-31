"""Render a sketchbook after each in-memory reminder edit."""

from random import Random

import pytest

from kindex.mode_primer import ModeFingerprint, build_extraction_input
from kindex.reminders import filter_reminders_for_conversation


# Each view lists its permitted audiences independently of the scope fields.
VIEWS = {
    "fen": ("fen", {}, {"fen", "global"}),
    "dune": ("dune", {}, {"dune", "global"}),
    "legacy": (None, {"include_legacy": True}, {"legacy", "global"}),
    "fen archive": ("fen", {"include_legacy": True}, {"fen", "legacy", "global"}),
    "dune archive": ("dune", {"include_legacy": True}, {"dune", "legacy", "global"}),
    "fen only": ("fen", {"include_global": False}, {"fen"}),
}


@pytest.mark.parametrize("seed", range(10))
def test_botanic_scope(seed):
    rng = Random(seed)
    # Start with a single sketch. Only one space changes within each pair.
    pairs = [
        ({"conversation_scope": blank, "reminder_scope": marker}, audience)
        for marker, audience in (("global", "global"), ("chat", "hidden"))
        for blank in ("", " ")
    ]
    controls = [
        ({"scope": "all", "reminder_scope": "\t"}, "global"),
        ({"scope": " CHAT ", "reminder_scope": " ", "conversation_scope": "\n"}, "hidden"),
        ({"scope": "chat", "reminder_scope": " GlObAl ", "conversation_scope": " "}, "global"),
        ({"reminder_scope": "global", "conversation_scope": " Thread "}, "hidden"),
        ({"reminder_scope": "global", "conversation_scope": " Petal "}, "legacy"),
        ({"reminder_scope": "chat", "conversation_scope": " ALL "}, "global"),
        ({"conversation_scope": "\t", "reminder_scope": "", "scope": " "}, "legacy"),
        ({}, "legacy"),
        ({"conversation_id": "fen", "reminder_scope": "global"}, "fen"),
        ({"chat_id": "dune", "conversation_scope": " ", "reminder_scope": "chat"}, "dune"),
        ({"threadId": "fen edge", "scope": "global"}, "fen edge"),
    ]
    edits = pairs + controls + rng.choices(controls + pairs, k=50 - len(pairs) - len(controls))
    cards, audiences = {}, {}
    actual, expected = {}, {}
    for step, (extra, audience) in enumerate(edits):
        label = "Iris" if step < len(pairs) else rng.choice(("Iris", "Iris bud", "Iris bud tip"))
        cards[label] = {"title": label, "body": f"Sketch {label}.", "extra": extra}
        audiences[label] = audience
        for view, (group, options, allowed) in VIEWS.items():
            visible = filter_reminders_for_conversation(list(cards.values()), group, **options)
            notes = ModeFingerprint(concepts=[card["body"] for card in visible])
            actual[step, view] = build_extraction_input(view, notes)
            lines = [f"  - Sketch {key}.\n" for key, owner in audiences.items() if owner in allowed]
            text = f"Mode name: {view}\n"
            if lines:
                text += "\nConcepts (what was understood):\n" + "".join(lines)
            expected[step, view] = text

    assert actual == expected
