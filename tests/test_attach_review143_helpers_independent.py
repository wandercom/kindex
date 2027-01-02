"""Shared review 143 link fixtures and config refusal oracle."""

import os
from contextlib import contextmanager

from test_attach_review141_helpers_independent import NAMES, PARTS, put
from test_attach_review141_plan_independent import DEFAULT_COMMANDS

SURVIVORS = {("claude", "mcp"), ("claude", "instructions")}


def assert_config_plan(previous, plan, path, direct=()):
    """Only Claude MCP and instructions survive. A part's own loop wins."""
    remaining = [s for s in previous["steps"] if (s["harness"], s["part"]) in SURVIVORS]
    assert [(s["harness"], s["part"]) for s in remaining] == [
        ("claude", "mcp"), ("claude", "instructions"),
    ]
    assert remaining[1]["command"] == DEFAULT_COMMANDS[("claude", "instructions")]
    assert plan["steps"] == remaining
    expected = []
    for h in NAMES:
        for p in PARTS:
            if (h, p) in SURVIVORS:
                continue
            if (h, p) == ("muse", "hooks"):
                expected.append({"harness": h, "part": p, "why": "no-native-hooks"})
            else:
                why = "link-loop" if (h, p) in direct else "config-link-loop"
                expected.append({"harness": h, "part": p, "why": why, "path": str(path)})
    assert plan["not_planned"] == expected


@contextmanager
def cycle(root, link):
    names = [link] + [root / f"hop{i}" for i in range(1019)]
    made = []
    try:
        for source, target in zip(names, names[1:] + [link], strict=True):
            os.symlink(target, source)
            made.append(source)
        yield
    finally:
        for path in made:
            os.unlink(path)


def location(box, directory):
    if directory == "configured":
        link = box.root / "custom"
        put(box.home / ".config/kindex/kin.yaml", {"cursor_dir": str(link)})
        return link
    return box.home / directory


def dotdot(link):
    os.symlink("ring", link.with_name("ring"))
    os.symlink("missing/../ring", link)
