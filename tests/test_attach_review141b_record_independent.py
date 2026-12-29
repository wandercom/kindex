"""Ruling B2 (finding 1, a record that cannot be read) with Amendment 1.

Authority: normative (rulings B2, Amendment 1, "How the plan learns of it").

"The record" is the file an installer keeps beside the hooks file:
`kindex-adapter.json` in the Claude directory, `kindex-hooks.json` in the Codex
directory.
* Claude `hooks`: the record exists, is not a link, and is not a regular file that
  reads as UTF-8 JSON holding an object whose `commands`, when present, is an
  array of strings -> `unreadable` / `record-unreadable`. `kin setup-hooks` exits
  1 on each state tested below (observed on made-up homes).
* Codex `hooks`: the record exists, is not a link, and is a directory (or other
  non-regular file) or a regular file with no read permission -> the same.
  `kin setup-codex-hooks` rewrites the hooks file and only then fails on the
  record, so every test reads the plan first. What a readable Codex record holds
  does not matter: the installer replaces one it cannot parse, so those stay
  planned. (Write-only mode is left open by Amendment 1 and is not tested.)
* A record that does not exist, or is as its installer wrote it, changes nothing.
* A record that is not a regular file is never opened: a FIFO there must not make
  the command wait. Those tests give attach ten seconds and open nothing on the
  FIFO themselves; they run no installer (it would block on the FIFO).
* Left open on purpose (Claude `commands` a string, an object, or an array of
  numbers): either planned or `record-unreadable`. One test checks only that the
  plan and the installer agree, which pins neither answer.

Falsifier: a program that still plans the installer for any fault state (the
reported fault); one that refuses an absent record, an installer-written record,
a readable-but-odd Codex record, or a Claude record that is a valid object (guards,
each run through the planned installer: exit 0, `hooks` `present`).
Permission tests skip as root and give permissions back before they end.
"""

import os

import pytest

from test_attach_review141_helpers_independent import NOW, attach, ok_json
from test_attach_review141b_helpers_independent import (  # noqa: F401
    CLAUDE_HOOKS, CODEX_HOOKS, box, check, claude_record, claude_settings,
    codex_hooks, codex_record, drop_event, expect_planned_and_installer_completes,
    expect_refused_and_installer_fails, handler, install_both, installer,
    not_planned_entries, part, plan, put, snapshot, step)

WHY = "record-unreadable"
needs_permissions = pytest.mark.skipif(
    hasattr(os, "geteuid") and os.geteuid() == 0, reason="root reads any file")


def _mkdir(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.mkdir()


# ---- Claude record: faults ---------------------------------------------------------

CLAUDE_FAULT_RECORDS = [
    # (id, bytes or None for a directory, run the installer too)
    ("zero-length", b"", True),
    ("not-json", b"{not json", True),
    ("not-utf8", b"\xff\xfe{}", True),
    ("array", b"[]", True),
    ("null", b"null", False),
    ("number", b"3", False),
    ("true", b"true", False),
    ("commands-null", b'{"commands": null}', True),
    ("commands-number", b'{"commands": 3}', False),
    ("commands-array-in-array", b'{"commands": [["a"]]}', False),
    ("commands-object-in-array", b'{"commands": [{"a": 1}]}', True),
]


# With an ordinary settings file beside it, three contents show it makes no difference.
WITH_SETTINGS = {"not-json", "array", "commands-null"}


@pytest.mark.parametrize("settings,content,run", [
    pytest.param(settings, content, run, id=f"{label}-{settings}")
    for label, content, run in CLAUDE_FAULT_RECORDS
    for settings in ("no-settings-file", "ordinary-settings-file")
    if settings == "no-settings-file" or label in WITH_SETTINGS])
def test_claude_record_that_cannot_be_read_is_not_planned(box, content, run, settings):
    if settings == "ordinary-settings-file":
        put(claude_settings(box), {"model": "x"})
    put(claude_record(box), content)
    expect_refused_and_installer_fails(box, "claude", "hooks", WHY, CLAUDE_HOOKS,
                                       run_installer=run)


def test_claude_record_that_is_a_directory_is_not_planned(box):
    _mkdir(claude_record(box))
    expect_refused_and_installer_fails(box, "claude", "hooks", WHY, CLAUDE_HOOKS)


@needs_permissions
def test_claude_record_without_read_permission_is_not_planned(box):
    put(claude_record(box), {"commands": ["x"]})
    claude_record(box).chmod(0)
    try:
        expect_refused_and_installer_fails(box, "claude", "hooks", WHY, CLAUDE_HOOKS)
    finally:
        claude_record(box).chmod(0o600)


def test_claude_unreadable_record_outranks_partial_coverage(box):
    """`unreadable` is decided before `partial`: installed, one event taken out, then
    the record is damaged."""
    assert installer(box, CLAUDE_HOOKS).returncode == 0
    drop_event(claude_settings(box), "SessionStart")
    put(claude_record(box), "{not json")
    expect_refused_and_installer_fails(box, "claude", "hooks", WHY, CLAUDE_HOOKS)


def test_claude_unreadable_record_comes_before_a_wrong_shape_value(box):
    put(claude_settings(box), {"hooks": {"Notification": None}})
    put(claude_record(box), "{not json")
    expect_refused_and_installer_fails(box, "claude", "hooks", WHY, CLAUDE_HOOKS)


def test_claude_full_coverage_stays_present_beside_a_damaged_record(box):
    """Guard: `present` is decided first; no ruling changes it."""
    install_both(box)
    put(claude_record(box), "{not json")
    row = part(check(box), "claude", "hooks")
    assert (row["state"], row["why"]) == ("present", "")
    data = plan(box)
    assert step(data, "claude", "hooks") is None
    assert not_planned_entries(data, "claude", "hooks") == []


# ---- Claude record: open states and controls ---------------------------------------

@pytest.mark.parametrize("content", [
    pytest.param(b'{"commands": "abc"}', id="commands-string"),
    pytest.param(b'{"commands": {"a": 1}}', id="commands-object"),
    pytest.param(b'{"commands": [1, 2]}', id="commands-numbers"),
])
def test_claude_open_record_states_never_leave_plan_and_installer_disagreeing(box, content):
    """Either answer is accepted. If planned, the installer completes (it does on
    these); if not planned, the reason is `record-unreadable`."""
    put(claude_record(box), content)
    data = plan(box)
    found = step(data, "claude", "hooks")
    if found is not None:
        assert found["command"] == ["kin", *CLAUDE_HOOKS]
        assert installer(box, CLAUDE_HOOKS).returncode == 0
    else:
        assert not_planned_entries(data, "claude", "hooks") == [
            {"harness": "claude", "part": "hooks", "why": WHY}]


@pytest.mark.parametrize("content", [
    pytest.param(None, id="record-absent"),
    pytest.param(b"{}", id="empty-object"),
    pytest.param(b'{"commands": []}', id="no-commands"),
    pytest.param(b'{"commands": ["one", "two"]}', id="commands-are-strings"),
    pytest.param(b'{"schema": 1, "mode": "legacy", "commands": ["x"], "other": null}',
                 id="installer-shape-with-extra-keys"),
])
def test_claude_record_the_installer_takes_stays_planned(box, content):
    """Guard: pass before and after the fix."""
    if content is not None:
        put(claude_record(box), content)
    expect_planned_and_installer_completes(box, "claude", "hooks", CLAUDE_HOOKS)


def test_claude_record_as_its_installer_wrote_it_stays_planned_when_an_event_is_missing(box):
    """Guard: install, take one event out by hand, plan again."""
    assert installer(box, CLAUDE_HOOKS).returncode == 0
    drop_event(claude_settings(box), "SessionStart")
    row = part(check(box), "claude", "hooks")
    assert row["state"] == "partial"
    expect_planned_and_installer_completes(box, "claude", "hooks", CLAUDE_HOOKS)


# ---- Codex record: faults ----------------------------------------------------------

@pytest.mark.parametrize("hooks_file", ["no-hooks-file", "partial-hooks-file"])
def test_codex_record_that_is_a_directory_is_not_planned(box, hooks_file):
    if hooks_file == "partial-hooks-file":
        assert installer(box, CODEX_HOOKS).returncode == 0
        codex_record(box).unlink()
        drop_event(codex_hooks(box), "SessionStart")
    _mkdir(codex_record(box))
    expect_refused_and_installer_fails(box, "codex", "hooks", WHY, CODEX_HOOKS)


@needs_permissions
@pytest.mark.parametrize("hooks_file", ["no-hooks-file", "partial-hooks-file"])
def test_codex_record_without_any_permission_is_not_planned(box, hooks_file):
    """Mode 0 (neither read nor write); the installer fails on it after rewriting."""
    if hooks_file == "partial-hooks-file":
        assert installer(box, CODEX_HOOKS).returncode == 0
        drop_event(codex_hooks(box), "SessionStart")
    else:
        put(codex_record(box), {"commands": []})
    codex_record(box).chmod(0)
    try:
        expect_refused_and_installer_fails(box, "codex", "hooks", WHY, CODEX_HOOKS)
    finally:
        codex_record(box).chmod(0o600)


def test_codex_unreadable_record_outranks_partial_coverage(box):
    assert installer(box, CODEX_HOOKS).returncode == 0
    drop_event(codex_hooks(box), "PostToolUse")
    codex_record(box).unlink()
    _mkdir(codex_record(box))
    row = part(check(box), "codex", "hooks")
    assert (row["state"], row["why"]) == ("unreadable", WHY)


def test_codex_full_coverage_stays_present_beside_a_directory_record(box):
    """Guard: `present` is decided first."""
    assert installer(box, CODEX_HOOKS).returncode == 0
    codex_record(box).unlink()
    _mkdir(codex_record(box))
    row = part(check(box), "codex", "hooks")
    assert (row["state"], row["why"]) == ("present", "")
    data = plan(box)
    assert step(data, "codex", "hooks") is None
    assert not_planned_entries(data, "codex", "hooks") == []


# ---- Codex record: readable but odd, absent, as written (guards) --------------------

@pytest.mark.parametrize("content", [
    pytest.param(None, id="record-absent"),
    pytest.param(b"{not json", id="not-json"),
    pytest.param(b"", id="zero-length"),
    pytest.param(b"\xff\xfe", id="not-utf8"),
    pytest.param(b"[]", id="array"),
    pytest.param(b"null", id="null"),
    pytest.param(b'{"commands": 3}', id="commands-number"),
    pytest.param(b'{"commands": [["a"]]}', id="commands-nested"),
])
def test_codex_record_the_installer_replaces_stays_planned(box, content):
    """Guard: the installer ignores a record it cannot parse and replaces it."""
    if content is not None:
        put(codex_record(box), content)
    expect_planned_and_installer_completes(box, "codex", "hooks", CODEX_HOOKS)


def test_codex_record_as_its_installer_wrote_it_stays_planned_when_an_event_is_missing(box):
    """Guard: install, take one event out by hand, plan again."""
    assert installer(box, CODEX_HOOKS).returncode == 0
    drop_event(codex_hooks(box), "SessionStart")
    row = part(check(box), "codex", "hooks")
    assert row["state"] == "partial"
    expect_planned_and_installer_completes(box, "codex", "hooks", CODEX_HOOKS)


# ---- A record that is not a regular file is never opened ----------------------------

fifo_only = pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no FIFOs here")


@fifo_only
@pytest.mark.parametrize("harness,record", [
    ("claude", claude_record), ("codex", codex_record)], ids=["claude", "codex"])
def test_a_fifo_in_place_of_the_record_is_refused_without_being_opened(box, harness, record):
    """Both modes finish within ten seconds (a program that opened the FIFO would
    block and the timeout fails the test); the part is `record-unreadable`. No
    installer is run: it would open the FIFO."""
    path = record(box)
    path.parent.mkdir(parents=True, exist_ok=True)
    os.mkfifo(path)
    before = snapshot(box.home)
    checked = ok_json(attach(box, "--check", "--now", NOW, timeout=10), "check")
    planned = ok_json(attach(box, "--plan", "--now", NOW, timeout=10), "plan")
    row = part(checked, harness, "hooks")
    assert (row["state"], row["why"]) == ("unreadable", WHY)
    assert step(planned, harness, "hooks") is None
    assert not_planned_entries(planned, harness, "hooks") == [
        {"harness": harness, "part": "hooks", "why": WHY}]
    assert snapshot(box.home) == before
