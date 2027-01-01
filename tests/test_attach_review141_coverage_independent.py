"""Findings 4 and 5: when a hook event counts as covered (rulings R4, R5).

Authority: normative. States are set up with the real installers
(`kindex.setup`), then one command is removed or replaced in the written file.

R4: Cursor's `sessionStart` is covered only when, beneath it, one command runs
`kin supervisor-hook` and one runs `kin prime`; the other five events need
`supervisor-hook` only.
R5: a `command` covers an event when, read as a shell command line, one of its
commands has as its program `kin` (or a path ending `/kin`) followed by the
subcommand, or a Python interpreter followed by `-m kindex.cli SUB`; a command
inside the script of `bash -lc '...'` (after `exec`, end of a pipe) counts; a
word that is only an argument of another program, or part of a longer word,
does not.

User expectation: "attached" must not be reported while the hook that primes
Cursor, or a Codex hook, is gone or is a command that only mentions kin.
Falsifiers: reporting `present` after Cursor's prime command is removed
(finding 4); reporting `present` for `echo kin prime` or for
`otherkindex.cli attention-hook` (finding 5).
"""

import json

import pytest

from kindex import setup
from kindex.config import Config

from test_attach_review141_helpers_independent import (  # noqa: F401
    box, check, expect_step, paths, part, plan, put, step)


def _edit(path, change):
    data = json.loads(path.read_text(encoding="utf-8"))
    change(data)
    path.write_text(json.dumps(data), encoding="utf-8")


# ---- finding 4: Cursor sessionStart -------------------------------------------------

def _cursor_installed(box):
    config = Config()
    setup.install_cursor_mcp(config)
    setup.install_cursor_hooks(config)
    return paths(box.home)["cursor_hooks"]


def _keep_only(entries, wanted):
    return [e for e in entries if wanted in e["command"]]


def test_full_cursor_install_is_present_and_attached(box):
    """Guard: both commands under sessionStart, supervisor-hook elsewhere, is covered."""
    _cursor_installed(box)
    data = check(box)
    assert part(data, "cursor", "hooks")["state"] == "present"
    assert next(h for h in data["harnesses"] if h["harness"] == "cursor")["attached"] is True


@pytest.mark.parametrize("keep", ["supervisor-hook", "prime"])
def test_cursor_session_start_with_only_one_of_its_two_commands_is_partial_and_repaired(box, keep):
    hooks = _cursor_installed(box)
    _edit(hooks, lambda d: d["hooks"].__setitem__(
        "sessionStart", _keep_only(d["hooks"]["sessionStart"], keep)))

    data = check(box)
    row = part(data, "cursor", "hooks")
    assert (row["state"], row["why"]) == ("partial", "")
    assert row["missing"] == ["sessionStart"]
    assert next(h for h in data["harnesses"] if h["harness"] == "cursor")["attached"] is False
    assert data["summary"]["attached"] == 0
    expect_step(box, "cursor", "hooks", ["kin", "setup-cursor-hooks"], [hooks])


def test_cursor_without_session_start_misses_only_that_event(box):
    """Guard: the other five events are covered by supervisor-hook alone."""
    hooks = _cursor_installed(box)
    _edit(hooks, lambda d: d["hooks"].pop("sessionStart"))
    row = part(check(box), "cursor", "hooks")
    assert (row["state"], row["why"], row["missing"]) == ("partial", "", ["sessionStart"])


def test_cursor_with_only_a_prime_command_on_session_start_covers_nothing(box):
    hooks = _cursor_installed(box)
    def only_prime(d):
        d["hooks"] = {"sessionStart": _keep_only(d["hooks"]["sessionStart"], "prime")}
    _edit(hooks, only_prime)
    row = part(check(box), "cursor", "hooks")
    assert (row["state"], row["why"]) == ("absent", "no-entry")
    expect_step(box, "cursor", "hooks", ["kin", "setup-cursor-hooks"], [hooks])


# ---- finding 5: what "runs kin S" means ----------------------------------------------

def _codex_with(box, event, command):
    config = Config()
    setup.install_codex_hooks(config)
    path = paths(box.home)["codex_hooks"]
    _edit(path, lambda d: d["hooks"][event][0]["hooks"][0].__setitem__("command", command))
    return path


def _bash(script):
    return "/bin/bash -lc " + json.dumps(script)


COVERING = {
    "SessionStart": [
        "kin prime",
        "/opt/bin/kin prime --for hook",
        '"/a path/kin" prime',
        "python -m kindex.cli prime",
        "/usr/bin/python3 -m kindex.cli prime --for hook --adapter codex",
        _bash("source ~/.profile >/dev/null 2>&1 || true; exec kin prime --for hook"),
        _bash("source ~/.profile >/dev/null 2>&1 || true; exec /opt/bin/kin prime"),
        _bash("cat | kin prime --for hook"),
        "/bin/bash -c 'cat | kin prime --for hook'",
        _bash("cat | python3 -m kindex.cli prime"),
    ],
    "UserPromptSubmit": [
        "kin attention-hook",
        "python -m kindex.cli attention-hook --adapter codex",
        _bash("exec kin attention-hook --adapter codex --event UserPromptSubmit"),
    ],
}
NOT_COVERING = {
    "SessionStart": [
        "echo kin prime",
        "echo kin then prime",
        "pumpkin prime",
        "kin prime-extra",
        "grep kin prime",
        _bash("source ~/.profile >/dev/null 2>&1 || true; exec echo kin prime"),
        _bash("echo kin prime"),
        _bash("cat | echo kin prime"),
    ],
    "UserPromptSubmit": [
        "otherkindex.cli attention-hook",
        "python -m otherkindex.cli attention-hook",
        "echo kin attention-hook",
        "kin attention-hook-extra",
    ],
    "PostToolUse": ["echo kin attention-hook", "python -m otherkindex.cli attention-hook"],
}


@pytest.mark.parametrize("event,command", [(e, c) for e, cs in COVERING.items() for c in cs])
def test_a_command_running_kin_or_the_module_covers_the_event(box, event, command):
    _codex_with(box, event, command)
    row = part(check(box), "codex", "hooks")
    assert (row["state"], row["why"], row["missing"]) == ("present", "", [])


@pytest.mark.parametrize("event,command", [(e, c) for e, cs in NOT_COVERING.items() for c in cs])
def test_a_command_that_only_mentions_kin_does_not_cover_the_event(box, event, command):
    path = _codex_with(box, event, command)
    row = part(check(box), "codex", "hooks")
    assert (row["state"], row["why"], row["missing"]) == ("partial", "", [event])
    expect_step(box, "codex", "hooks", ["kin", "setup-codex-hooks"], [path])


def test_every_command_the_installers_write_covers_its_events(box):
    """Guard: the shipped bash-wrapped commands all count (an installed part is present)."""
    config = Config()
    for install in (setup.install_claude_hooks, setup.install_codex_hooks,
                    setup.install_cursor_hooks, setup.install_antigravity_hooks):
        install(config)
    data = check(box)
    for harness in ("claude", "codex", "cursor", "antigravity"):
        row = part(data, harness, "hooks")
        assert (row["state"], row["missing"]) == ("present", []), harness
    assert step(plan(box), "codex", "hooks") is None
