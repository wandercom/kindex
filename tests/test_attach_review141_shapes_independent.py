"""Findings 6, 7 and 11: files the installers cannot work with (R6, R7, R11).

Authority: normative.
R6: a file that parses as a JSON object but holds, where the entry belongs, a
value the part's installer fails on or skips is `unreadable` / `wrong-shape`:
in `not_planned` with that `why`, no step. Exactly: (a) Cursor, both
Antigravity files, Muse: `mcpServers` present and not an object (the Claude
HOME file is excluded and keeps `absent` / `no-entry` with its `claude mcp add`
step; Muse's `mcp_servers` rule still comes first); (b) the hooks file of
Claude, Codex or Cursor: `hooks` present and not an object (Antigravity's
root `kindex` of the wrong kind stays `absent` / `no-entry`); (c) Cursor's
hooks file: an event that is not an array, or a `version` that is not 1. `present`
is decided first, so these only replace `partial` / `absent`.
R7: Codex text containing `[mcp_servers.kindex]` with no line that, stripped,
equals it is `absent` / `installer-skips`, in `not_planned`, no step.
R11: a file whose path cannot exist because a parent is not a directory is a
file that exists and cannot be read: `unreadable` / `not-parsed` (unless
another file makes the part `present`), in `not_planned`, no step.

User expectation: the plan never recommends an installer command that would
crash or silently do nothing. Falsifier: a `step` for such a part (the fault
the reviewer reports), or `absent` / `no-file` for an obstructed path.
"""

import pytest

from test_attach_review141_helpers_independent import (  # noqa: F401
    box, check, expect_skipped, expect_step, paths, part, plan, put, step)

BAD_CONTAINERS = [[], ["kindex"], "kindex", None, 7, True]
BAD_IDS = ["list-empty", "list", "string", "null", "number", "bool"]

WRONG = ("unreadable", "wrong-shape")


# ---- R6a: mcpServers --------------------------------------------------------------

MCP_CASES = [  # harness, path key, installer command
    ("cursor", "cursor_mcp", ["kin", "setup-cursor-mcp"]),
    ("antigravity", "agy_mcp", ["kin", "setup-antigravity-mcp"]),
    ("antigravity", "agy_cli_mcp", ["kin", "setup-antigravity-mcp"]),
    ("muse", "muse", ["kin", "setup-muse-mcp"]),
]


@pytest.mark.parametrize("value", BAD_CONTAINERS, ids=BAD_IDS)
@pytest.mark.parametrize("harness,key,command", MCP_CASES)
def test_mcp_servers_that_is_not_an_object_is_wrong_shape_and_not_planned(
    box, harness, key, command, value,
):
    put(paths(box.home)[key], {"mcpServers": value})
    expect_skipped(box, harness, "mcp", *WRONG)


@pytest.mark.parametrize("harness,key,command", MCP_CASES)
def test_a_file_without_mcp_servers_is_still_repairable(box, harness, key, command):
    """Guard: no `mcpServers` key means no entry, repairable."""
    put(paths(box.home)[key], {"other": 1})
    row = part(check(box), harness, "mcp")
    assert (row["state"], row["why"]) == ("absent", "no-entry")
    assert step(plan(box), harness, "mcp")["command"] == command


def test_muse_legacy_key_still_comes_before_wrong_shape(box):
    put(paths(box.home)["muse"], {"mcp_servers": {}, "mcpServers": []})
    expect_skipped(box, "muse", "mcp", "absent", "legacy-key")


def test_claude_home_file_with_wrong_mcp_servers_keeps_todays_behaviour(box):
    """Amendment: the Claude HOME file is outside R6a (its step is `claude mcp add`)."""
    put(paths(box.home)["claude_home"], {"mcpServers": []})
    row = part(check(box), "claude", "mcp")
    assert (row["state"], row["why"]) == ("absent", "no-entry")
    expect_step(box, "claude", "mcp",
                ["claude", "mcp", "add", "--scope", "user", "--transport", "stdio",
                 "kindex", "--", "kin-mcp"])


# ---- R6b: hooks -------------------------------------------------------------------

HOOK_CASES = [
    ("claude", "claude_settings"),
    ("codex", "codex_hooks"),
    ("cursor", "cursor_hooks"),
]


@pytest.mark.parametrize("value", BAD_CONTAINERS, ids=BAD_IDS)
@pytest.mark.parametrize("harness,key", HOOK_CASES)
def test_hooks_that_is_not_an_object_is_wrong_shape_and_not_planned(box, harness, key, value):
    put(paths(box.home)[key], {"hooks": value})
    expect_skipped(box, harness, "hooks", *WRONG)


def test_antigravity_root_key_of_the_wrong_kind_stays_repairable(box):
    put(paths(box.home)["agy_hooks"], {"kindex": []})
    row = part(check(box), "antigravity", "hooks")
    assert (row["state"], row["why"]) == ("absent", "no-entry")
    expect_step(box, "antigravity", "hooks", ["kin", "setup-antigravity-hooks"])


@pytest.mark.parametrize("harness,key,command", [
    ("claude", "claude_settings", ["kin", "setup-hooks"]),
    ("codex", "codex_hooks", ["kin", "setup-codex-hooks"]),
])
def test_claude_or_codex_event_that_is_not_an_array_stays_repairable(box, harness, key, command):
    put(paths(box.home)[key], {"hooks": {"SessionStart": "not-an-array"}})
    row = part(check(box), harness, "hooks")
    assert (row["state"], row["why"]) == ("absent", "no-entry")
    expect_step(box, harness, "hooks", command)


def test_enabled_plugin_still_makes_mcp_and_hooks_present_first(box):
    put(paths(box.home)["claude_settings"],
        {"hooks": [], "enabledPlugins": {"kindex@kindex": True}})
    data = check(box)
    for name in ("mcp", "hooks"):
        assert (part(data, "claude", name)["state"], part(data, "claude", name)["why"]) == (
            "present", "plugin")


# ---- R6c: Cursor hooks ------------------------------------------------------------

EVENTS = ("sessionStart", "beforeSubmitPrompt", "postToolUse", "afterMCPExecution",
          "afterAgentResponse", "stop")


@pytest.mark.parametrize("event", EVENTS)
@pytest.mark.parametrize("value", [{}, "kin supervisor-hook", None],
                         ids=["object", "string", "null"])
def test_cursor_event_that_is_not_an_array_is_wrong_shape(box, event, value):
    put(paths(box.home)["cursor_hooks"], {"version": 1, "hooks": {event: value}})
    expect_skipped(box, "cursor", "hooks", *WRONG)


@pytest.mark.parametrize("version", [2, "1", None, 0])
def test_cursor_version_that_is_not_one_is_wrong_shape(box, version):
    put(paths(box.home)["cursor_hooks"], {"version": version, "hooks": {}})
    expect_skipped(box, "cursor", "hooks", *WRONG)


def test_cursor_array_events_with_version_one_stay_repairable(box):
    """Guard: a well-formed but incomplete file is partial with a step."""
    put(paths(box.home)["cursor_hooks"], {"version": 1, "hooks": {
        "stop": [{"command": "kin supervisor-hook --adapter cursor"}]}})
    row = part(check(box), "cursor", "hooks")
    assert (row["state"], row["why"]) == ("partial", "")
    assert sorted(row["missing"]) == sorted(EVENTS[:-1])
    expect_step(box, "cursor", "hooks", ["kin", "setup-cursor-hooks"])


# ---- R7: Codex text that is not the entry ------------------------------------------

@pytest.mark.parametrize("text", [
    "# [mcp_servers.kindex]\n",
    'note = "[mcp_servers.kindex]"\n',
    "model = \"x\"\n  # see [mcp_servers.kindex] below\n",
])
def test_codex_text_that_only_contains_the_header_is_installer_skips(box, text):
    put(paths(box.home)["codex_toml"], text)
    expect_skipped(box, "codex", "mcp", "absent", "installer-skips")


def test_codex_whole_line_header_wins_over_commented_copy(box):
    put(paths(box.home)["codex_toml"],
        '# [mcp_servers.kindex]\n  [mcp_servers.kindex]  \ncommand = "kin-mcp"\n')
    row = part(check(box), "codex", "mcp")
    assert (row["state"], row["why"]) == ("present", "")


def test_codex_file_without_the_text_is_still_repairable(box):
    """Guard."""
    put(paths(box.home)["codex_toml"], 'model = "x"\n')
    row = part(check(box), "codex", "mcp")
    assert (row["state"], row["why"]) == ("absent", "no-entry")
    expect_step(box, "codex", "mcp", ["kin", "setup-codex-mcp"])


# ---- R11: a parent that is not a directory -----------------------------------------

def _obstruct(box, *relative):
    target = box.home.joinpath(*relative)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("not a directory", encoding="utf-8")


OBSTRUCTED = [
    # (what is a file under HOME, {harness: parts that must be unreadable})
    ((".claude",), {"claude": ("mcp", "hooks", "instructions")}),
    ((".codex",), {"codex": ("mcp", "hooks", "instructions"), "muse": ("instructions",)}),
    ((".cursor",), {"cursor": ("mcp", "hooks", "instructions")}),
    ((".cursor", "rules"), {"cursor": ("instructions",)}),
    ((".gemini",), {"antigravity": ("mcp", "hooks", "instructions")}),
    ((".config", "muse"), {"muse": ("mcp",)}),
    ((".grok",), {"grok": ("mcp", "hooks", "instructions")}),
]


@pytest.mark.parametrize("blocker,expected", OBSTRUCTED,
                         ids=["/".join(b) for b, _ in OBSTRUCTED])
def test_a_path_under_a_regular_file_is_unreadable_not_missing(box, blocker, expected):
    if blocker == (".cursor", "rules"):
        (box.home / ".cursor").mkdir()
    _obstruct(box, *blocker)
    data, checked = plan(box), check(box)
    for harness, names in expected.items():
        for name in names:
            row = part(checked, harness, name)
            assert (row["state"], row["why"]) == ("unreadable", "not-parsed"), (harness, name)
            assert step(data, harness, name) is None, (harness, name)
            assert {"harness": harness, "part": name, "why": "not-parsed"} in data["not_planned"]


def test_antigravity_with_one_obstructed_mcp_file_is_unreadable_not_partial(box):
    """The second MCP path cannot exist; unreadable outranks partial."""
    put(paths(box.home)["agy_mcp"], {"mcpServers": {"kindex": {}}})
    _obstruct(box, ".gemini", "antigravity-cli")
    expect_skipped(box, "antigravity", "mcp", "unreadable", "not-parsed")


def test_muse_instructions_borrow_a_readable_peer_even_when_the_other_is_obstructed(box):
    _obstruct(box, ".codex")
    put(box.home / ".claude" / "CLAUDE.md", "## Kindex memory\n")
    row = part(check(box), "muse", "instructions")
    assert (row["state"], row["why"]) == ("present", "shared-rules")
