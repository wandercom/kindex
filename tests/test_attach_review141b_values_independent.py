"""Ruling B3 (finding 2 and its neighbours): event values the installer fails on.

Authority: normative (task review-141b, rulings B3 and "How the plan learns of
it"; docs/attach.md "What the states mean" / "Plan").

What a person expects: `kin attach --plan` never offers an installer command that
the same installer, run on the same home, cannot finish. For each fault below the
home is built once, then (1) `--check` shows `hooks` as `unreadable` /
`wrong-shape`, `--plan` has no step for it and lists it in `not_planned` with that
`why`, and attach changed nothing; (2) the installer command the plan would
otherwise offer, run on that home, exits non-zero. Step 2 passes on any program:
it is what shows the state is one the installer cannot complete (observed by
running the installers on made-up homes; every fault below exits 1, every guard
exits 0). Step 1 is the fault: the unfixed plan still offers the step.

Falsifiers:
* fault tests: a program that still plans `setup-hooks` / `setup-codex-hooks`
  for a null, number or boolean event value, a Codex entry whose `hooks` is
  `true` or a non-zero number, or a handler `command` that is an array or an
  object (Claude: only with `"type": "command"`).
* guard tests: a program that refuses more than the rulings say, for example every
  null event, a Codex event the installer leaves alone, or a string/object event
  value. Each guard runs the planned installer step too: it exits 0 and leaves
  `hooks` `present`.

Installer runs are one per kind and event; the plan and check run for every
value.
"""

import json

import pytest

from test_attach_review141b_helpers_independent import (  # noqa: F401
    CLAUDE_HOOKS, CODEX_HOOKS, box, check, claude_settings, codex_hooks,
    expect_planned_and_installer_completes, expect_refused_and_installer_fails,
    drop_event, handler, install_both, installer, not_planned_entries, part, plan, put, step)

WRONG = "wrong-shape"


def _grid(events, kinds):
    """(event, value, run_installer): all values for the first event, and for the
    others one value per kind. The installer runs once per kind and event."""
    params = []
    for position, event in enumerate(events):
        for kind, values in kinds.items():
            for index, (label, value) in enumerate(values):
                if position > 0 and index > 0:
                    continue
                params.append(pytest.param(
                    event, value, index == 0, id=f"{event}-{kind}-{label}"))
    return params


def _one_entry(*handlers, **extra):
    return [{**extra, "hooks": list(handlers)}]


# ---- Claude settings: B3a ----------------------------------------------------------

# `Notification` is a Claude event Kindex does not use: the ruling says any event.
CLAUDE_EVENTS = ("SessionStart", "Stop", "Notification")

CLAUDE_FAULTS = {
    # (1) the event's value is null, a number or a boolean
    "null": [("null", None)],
    "number": [("zero", 0), ("int", 3), ("float", 1.5)],
    "boolean": [("true", True), ("false", False)],
    # (2) an entry's `hooks` array holds a `"type": "command"` handler whose command
    #     is an array or an object
    "command-array": [
        ("array", _one_entry(handler(["kin", "prime"]))),
        ("after-ordinary-handler", [
            {"hooks": [handler("echo ordinary")]},
            {"matcher": "Bash", "hooks": [handler("echo first"), handler(["second"])]}]),
    ],
    "command-object": [
        ("object", _one_entry(handler({"run": "kin prime"})))],
}


@pytest.mark.parametrize("event,value,run", _grid(CLAUDE_EVENTS, CLAUDE_FAULTS))
def test_claude_event_value_the_installer_fails_on_is_wrong_shape_and_not_planned(
    box, event, value, run,
):
    put(claude_settings(box), {"hooks": {event: value}})
    expect_refused_and_installer_fails(box, "claude", "hooks", WRONG, CLAUDE_HOOKS,
                                       run_installer=run)


def test_claude_fault_among_ordinary_settings_and_foreign_hooks(box):
    """The fault is found in a realistic file: other keys, a foreign handler on
    another event, and a null event beside it."""
    put(claude_settings(box), {
        "model": "x", "permissions": {"allow": ["Read"]},
        "hooks": {"PreToolUse": [{"matcher": "Bash", "hooks": [handler("echo foreign")]}],
                  "Notification": None}})
    expect_refused_and_installer_fails(box, "claude", "hooks", WRONG, CLAUDE_HOOKS)


# What the installer takes (exit 0), so the plan keeps offering it.
CLAUDE_GUARDS = [
    # (id, event, value, run the planned installer too)
    ("string", "SessionStart", "not-an-array", True),
    ("string-unused-event", "Notification", "not-an-array", False),
    ("object", "SessionStart", {}, True),
    ("object-nonempty", "SessionStart", {"a": 1}, False),
    ("empty-array", "SessionStart", [], False),
    ("entry-not-an-object", "SessionStart", ["x", 3, None], True),
    ("entry-hooks-null", "SessionStart", [{"hooks": None}], True),
    ("entry-hooks-zero", "SessionStart", [{"hooks": 0}], False),
    ("entry-hooks-false", "SessionStart", [{"hooks": False}], False),
    ("entry-hooks-string", "SessionStart", [{"hooks": "x"}], False),
    ("entry-hooks-object", "SessionStart", [{"hooks": {}}], False),
    # B3a lists only the two faults above for Claude; the installer takes these
    # (inferred from B3a's list, not stated as "stays").
    ("entry-hooks-true", "SessionStart", [{"hooks": True}], False),
    ("entry-hooks-one", "SessionStart", [{"hooks": 1}], False),
    ("command-null", "SessionStart", _one_entry(handler(None)), True),
    ("command-number", "SessionStart", _one_entry(handler(5)), False),
    ("command-boolean", "SessionStart", _one_entry(handler(True)), False),
    ("array-command-without-type", "SessionStart", _one_entry({"command": ["kin"]}), True),
    ("array-command-other-type", "SessionStart",
     _one_entry({"type": "prompt", "command": ["kin"]}), False),
    ("object-command-without-type", "SessionStart", _one_entry({"command": {"a": 1}}), False),
]


@pytest.mark.parametrize("event,value,run", [
    pytest.param(event, value, run, id=label) for label, event, value, run in CLAUDE_GUARDS])
def test_claude_value_the_installer_takes_stays_planned(box, event, value, run):
    """Guard: pass before and after the fix."""
    put(claude_settings(box), {"hooks": {event: value}})
    expect_planned_and_installer_completes(box, "claude", "hooks", CLAUDE_HOOKS,
                                           run_installer=run)


# ---- Codex hooks file: B3b ---------------------------------------------------------

CODEX_EVENTS = ("SessionStart", "UserPromptSubmit", "PostToolUse")

CODEX_FAULTS = {
    # (1) null, a number or a boolean
    "null": [("null", None)],
    "number": [("zero", 0), ("int", 3), ("float", 1.5)],
    "boolean": [("true", True), ("false", False)],
    # (2) an entry whose `hooks` is `true` or a number other than 0
    "entry-hooks-true-or-number": [
        ("true", [{"hooks": True}]), ("one", [{"hooks": 1}]), ("float", [{"hooks": 1.5}]),
        ("after-ordinary-entry", [{"hooks": [handler("echo ordinary")]}, {"hooks": 7}])],
    # (3) a handler whose `command` is an array or an object (the Codex ruling does
    #     not mention `type`)
    "command-array": [
        ("array", _one_entry(handler(["kin", "prime"]))),
        ("array-without-type", _one_entry({"command": ["kin"]}))],
    "command-object": [
        ("object", _one_entry(handler({"run": "kin prime"}))),
        ("object-without-type", _one_entry({"command": {"a": 1}}))],
}


@pytest.mark.parametrize("event,value,run", _grid(CODEX_EVENTS, CODEX_FAULTS))
def test_codex_event_value_the_installer_fails_on_is_wrong_shape_and_not_planned(
    box, event, value, run,
):
    put(codex_hooks(box), {"hooks": {event: value}})
    expect_refused_and_installer_fails(box, "codex", "hooks", WRONG, CODEX_HOOKS,
                                       run_installer=run)


def test_codex_fault_beside_an_event_kindex_leaves_alone(box):
    """The fault is on a Kindex event; a null on another event does not hide it."""
    put(codex_hooks(box), {"hooks": {"Stop": None, "PostToolUse": None}})
    expect_refused_and_installer_fails(box, "codex", "hooks", WRONG, CODEX_HOOKS)


CODEX_GUARDS = [
    # An event Kindex does not use is never looked at, whatever it holds.
    ("unused-event-null", "Stop", None, True),
    ("unused-event-null-other", "PreToolUse", None, False),
    ("unused-event-number", "Stop", 3, False),
    ("unused-event-true", "Stop", True, False),
    ("unused-event-entry-hooks-true", "Stop", [{"hooks": True}], False),
    ("unused-event-command-array", "Stop", _one_entry(handler(["x"])), False),
    # What the installer takes on an event it does use.
    ("string", "SessionStart", "not-an-array", True),
    ("string-other-event", "PostToolUse", "not-an-array", False),
    ("object", "SessionStart", {}, True),
    ("object-nonempty", "UserPromptSubmit", {"a": 1}, False),
    ("empty-array", "SessionStart", [], False),
    ("entry-not-an-object", "SessionStart", ["x", 3, None], True),
    ("entry-hooks-null", "SessionStart", [{"hooks": None}], True),
    ("entry-hooks-zero", "SessionStart", [{"hooks": 0}], False),
    ("entry-hooks-false", "SessionStart", [{"hooks": False}], False),
    ("entry-hooks-string", "SessionStart", [{"hooks": "x"}], False),
    ("entry-hooks-object", "SessionStart", [{"hooks": {}}], False),
    ("command-null", "SessionStart", _one_entry(handler(None)), True),
    ("command-number", "SessionStart", _one_entry(handler(5)), False),
    ("command-boolean", "SessionStart", _one_entry(handler(True)), False),
]


@pytest.mark.parametrize("event,value,run", [
    pytest.param(event, value, run, id=label) for label, event, value, run in CODEX_GUARDS])
def test_codex_value_the_installer_takes_stays_planned(box, event, value, run):
    """Guard: pass before and after the fix."""
    put(codex_hooks(box), {"hooks": {event: value}})
    expect_planned_and_installer_completes(box, "codex", "hooks", CODEX_HOOKS,
                                           run_installer=run)


# ---- `present` is decided first ----------------------------------------------------

def test_claude_full_coverage_stays_present_beside_a_value_the_installer_fails_on(box):
    """Guard: no ruling changes a `present` part."""
    install_both(box)
    data = json.loads(claude_settings(box).read_text(encoding="utf-8"))
    data["hooks"]["Notification"] = None
    put(claude_settings(box), data)
    row = part(check(box), "claude", "hooks")
    assert (row["state"], row["why"]) == ("present", "")
    data = plan(box)
    assert step(data, "claude", "hooks") is None
    assert not_planned_entries(data, "claude", "hooks") == []


def test_codex_full_coverage_stays_present_beside_a_null_on_an_unused_event(box):
    """Guard: a covered file stays present; a null on an event Kindex leaves alone changes nothing."""
    install_both(box)
    data = json.loads(codex_hooks(box).read_text(encoding="utf-8"))
    data["hooks"]["Stop"] = None
    put(codex_hooks(box), data)
    row = part(check(box), "codex", "hooks")
    assert (row["state"], row["why"]) == ("present", "")
    data = plan(box)
    assert step(data, "codex", "hooks") is None
    assert not_planned_entries(data, "codex", "hooks") == []


# ---- a value fault beside partial coverage -------------------------------------------

def test_claude_value_fault_beside_partial_coverage_is_wrong_shape(box):
    """Install, take one event out (the part would be `partial` with a step), then
    set an event Kindex does not use to null."""
    assert installer(box, CLAUDE_HOOKS).returncode == 0
    drop_event(claude_settings(box), "SessionStart")
    assert part(check(box), "claude", "hooks")["state"] == "partial"
    data = json.loads(claude_settings(box).read_text(encoding="utf-8"))
    data["hooks"]["Notification"] = None
    put(claude_settings(box), data)
    expect_refused_and_installer_fails(box, "claude", "hooks", WRONG, CLAUDE_HOOKS)


def test_codex_value_fault_beside_partial_coverage_is_wrong_shape(box):
    """Same for Codex: one event out, another of its three set to null."""
    assert installer(box, CODEX_HOOKS).returncode == 0
    drop_event(codex_hooks(box), "SessionStart")
    assert part(check(box), "codex", "hooks")["state"] == "partial"
    data = json.loads(codex_hooks(box).read_text(encoding="utf-8"))
    data["hooks"]["PostToolUse"] = None
    put(codex_hooks(box), data)
    expect_refused_and_installer_fails(box, "codex", "hooks", WRONG, CODEX_HOOKS)
