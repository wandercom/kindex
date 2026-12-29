"""Ruling B1 (finding 1, a link) with the Validator's Amendment 1.

Authority: normative (rulings B1, Amendment 1, "How the plan learns of it").

Claude `hooks` only. `kin setup-hooks` refuses when the Claude settings file or
the Claude record is a symbolic link, and changes nothing. After the fix:
* the settings file as a link is judged like any other file first: if what it
  points to is not a regular file reading as a JSON object (a directory, a file
  that is not JSON) the part is `unreadable` / `not-parsed`, as before; otherwise
  (a readable JSON object that does not make the part `present`, or nothing at
  all) it is `unreadable` / `linked`;
* the record as a link is always `linked`, whatever it points to;
* a link higher up (the `.claude` directory itself) is not refused by the
  installer and stays planned.

What a person expects: the plan never offers `kin setup-hooks` when it will
refuse. Each fault test builds one home, then: `--check` / `--plan` say
`unreadable` with the ruled `why`, no step, one `not_planned` entry, and neither
mode changed any file or link; then `setup-hooks` on that home exits non-zero and
changes nothing (observed on made-up homes: it exits 1 in every state below).
Links and their targets are all inside the temporary directory.

Falsifier: a program that still plans `setup-hooks` for a linked settings file or
record (the fault); one that reports `linked` where Amendment 1 says `not-parsed`
for a link to a directory or to a file that is not JSON; one that refuses a
`.claude` directory link or an ordinary file (guards).
"""

import json

import pytest

from test_attach_review141b_helpers_independent import (  # noqa: F401
    CLAUDE_HOOKS, box, check, claude_record, claude_settings, drop_event, installer,
    expect_planned_and_installer_completes, expect_refused_and_installer_fails,
    not_planned_entries, part, plan, put, snapshot, step)


def _target(box, name="elsewhere"):
    return box.home / name


def _link(path, target):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.symlink_to(target)


# ---- the settings file is a link ---------------------------------------------------

def _to_object(box):
    put(_target(box), {"model": "x"})
    _link(claude_settings(box), _target(box))


def _to_empty_object(box):
    put(_target(box), {})
    _link(claude_settings(box), _target(box))


def _to_nothing(box):
    _link(claude_settings(box), _target(box, "no-such-file"))


def _to_object_with_events(box):
    """A link to a readable object that covers some, not all, events."""
    put(_target(box), {"hooks": {"Stop": []}})
    _link(claude_settings(box), _target(box))


LINKED = [
    pytest.param(_to_object, id="to-a-json-object"),
    pytest.param(_to_empty_object, id="to-an-empty-object"),
    pytest.param(_to_object_with_events, id="to-an-object-with-hooks"),
    pytest.param(_to_nothing, id="to-nothing"),
]


@pytest.mark.parametrize("build", LINKED)
def test_a_linked_settings_file_is_linked_and_not_planned(box, build):
    build(box)
    before = snapshot(box.home)
    expect_refused_and_installer_fails(box, "claude", "hooks", "linked", CLAUDE_HOOKS)
    assert snapshot(box.home) == before, "the installer changed something while refusing"


def _to_directory(box):
    _target(box).mkdir()
    _link(claude_settings(box), _target(box))


def _to_garbage(box):
    put(_target(box), "{not json")
    _link(claude_settings(box), _target(box))


def _to_bad_utf8(box):
    put(_target(box), b"\xff\xfe{}")
    _link(claude_settings(box), _target(box))


def _to_array(box):
    put(_target(box), [])
    _link(claude_settings(box), _target(box))


NOT_PARSED = [
    pytest.param(_to_directory, id="to-a-directory"),
    pytest.param(_to_garbage, id="to-a-file-that-is-not-json"),
    pytest.param(_to_bad_utf8, id="to-a-file-that-is-not-utf8"),
    pytest.param(_to_array, id="to-a-json-array"),
]


@pytest.mark.parametrize("build", NOT_PARSED)
def test_a_settings_link_to_something_unreadable_as_an_object_is_not_parsed(box, build):
    """Amendment 1: judged like any other file first. Not planned before either
    (a guard on the `why`: the installer refuses these too)."""
    build(box)
    before = snapshot(box.home)
    expect_refused_and_installer_fails(box, "claude", "hooks", "not-parsed", CLAUDE_HOOKS)
    assert snapshot(box.home) == before, "the installer changed something while refusing"


def test_a_settings_link_to_an_object_that_enables_the_plugin_is_present_first(box):
    """Guard: `present` (also by the plugin rule) is decided before anything here."""
    put(_target(box), {"enabledPlugins": {"kindex@kindex": True}})
    _link(claude_settings(box), _target(box))
    before = snapshot(box.home)
    data = plan(box)
    row = part(check(box), "claude", "hooks")
    assert (row["state"], row["why"]) == ("present", "plugin")
    assert step(data, "claude", "hooks") is None
    assert not_planned_entries(data, "claude", "hooks") == []
    assert snapshot(box.home) == before


# ---- the record is a link ----------------------------------------------------------

def _record_to_valid_record(box):
    put(_target(box), {"commands": ["x"]})
    _link(claude_record(box), _target(box))


def _record_to_garbage(box):
    put(_target(box), "{not json")
    _link(claude_record(box), _target(box))


def _record_to_directory(box):
    _target(box).mkdir()
    _link(claude_record(box), _target(box))


def _record_to_nothing(box):
    _link(claude_record(box), _target(box, "no-such-file"))


RECORD_LINKS = [
    pytest.param(_record_to_valid_record, id="to-a-valid-record"),
    pytest.param(_record_to_garbage, id="to-a-file-that-is-not-json"),
    pytest.param(_record_to_directory, id="to-a-directory"),
    pytest.param(_record_to_nothing, id="to-nothing"),
]


@pytest.mark.parametrize("settings", ["no-settings-file", "ordinary-settings-file"])
@pytest.mark.parametrize("build", RECORD_LINKS)
def test_a_linked_record_is_always_linked_and_not_planned(box, build, settings):
    if settings == "ordinary-settings-file":
        put(claude_settings(box), {"model": "x"})
    build(box)
    before = snapshot(box.home)
    expect_refused_and_installer_fails(box, "claude", "hooks", "linked", CLAUDE_HOOKS)
    assert snapshot(box.home) == before, "the installer changed something while refusing"


def test_a_linked_record_beside_partial_coverage_is_linked_not_partial(box):
    """`unreadable` is decided before `partial`."""
    assert installer(box, CLAUDE_HOOKS).returncode == 0
    drop_event(claude_settings(box), "SessionStart")
    record = claude_record(box)
    put(_target(box), json.loads(record.read_text(encoding="utf-8")))
    record.unlink()
    record.symlink_to(_target(box))
    row = part(check(box), "claude", "hooks")
    assert (row["state"], row["why"]) == ("unreadable", "linked")
    assert step(plan(box), "claude", "hooks") is None


# ---- order of reasons (Rulings: not-parsed, linked, record-unreadable, wrong-shape) ---

def test_linked_comes_before_wrong_shape(box):
    put(_target(box), {"hooks": []})
    _link(claude_settings(box), _target(box))
    expect_refused_and_installer_fails(box, "claude", "hooks", "linked", CLAUDE_HOOKS)


def test_a_linked_record_comes_before_a_wrong_shape_value_in_the_settings_file(box):
    put(claude_settings(box), {"hooks": {"Notification": None}})
    _record_to_valid_record(box)
    expect_refused_and_installer_fails(box, "claude", "hooks", "linked", CLAUDE_HOOKS)


# ---- guards: what is not a link, or links elsewhere --------------------------------

def test_an_ordinary_settings_file_is_still_planned_and_installable(box):
    """Guard: a plain settings file with other keys, no record yet."""
    put(claude_settings(box), {"model": "x", "permissions": {"allow": ["Read"]}})
    expect_planned_and_installer_completes(box, "claude", "hooks", CLAUDE_HOOKS)


def test_a_link_to_the_claude_directory_itself_stays_planned(box):
    """Guard: the installer does not refuse a link higher up, so neither does the plan."""
    real = box.root / "real-claude"
    real.mkdir()
    (box.home / ".claude").symlink_to(real)
    expect_planned_and_installer_completes(box, "claude", "hooks", CLAUDE_HOOKS)
    assert (real / claude_settings(box).name).is_file()
