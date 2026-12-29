"""O2 regression pairs and controls. Commands and check states follow docs/attach.md."""

import os
from contextlib import contextmanager, nullcontext
from stat import S_IMODE

import pytest

from test_attach_review141_helpers_independent import Box
from test_attach_review141b_helpers_independent import (
    check, claude_record, claude_settings, codex_hooks, codex_record, installer,
    not_planned_entries, part, paths, plan, put, snapshot, step,
)


def cases(box):
    """The thirteen kin steps, with their primary write and command arguments."""
    home = box.home
    p = paths(home)
    agents = home / ".codex" / "AGENTS.md"
    global_args = ["setup-agents-md", "--install", "--global"]
    return {
        ("claude", "hooks"): (p["claude_settings"], ["setup-hooks"]),
        ("claude", "instructions"): (home / ".claude" / "CLAUDE.md", ["setup-claude-md", "--install"]),
        ("codex", "mcp"): (p["codex_toml"], ["setup-codex-mcp"]),
        ("codex", "hooks"): (p["codex_hooks"], ["setup-codex-hooks"]),
        ("codex", "instructions"): (agents, global_args),
        ("cursor", "hooks"): (p["cursor_hooks"], ["setup-cursor-hooks"]),
        ("cursor", "mcp"): (p["cursor_mcp"], ["setup-cursor-mcp"]),
        ("cursor", "instructions"): (home / ".cursor" / "rules" / "kindex.mdc",
                                     ["setup-cursor-rules", "--install"]),
        ("antigravity", "hooks"): (p["agy_hooks"], ["setup-antigravity-hooks"]),
        ("antigravity", "mcp"): (p["agy_mcp"], ["setup-antigravity-mcp"]),
        ("antigravity", "instructions"): (home / ".gemini" / "GEMINI.md",
                                         ["setup-antigravity-md", "--install"]),
        ("muse", "mcp"): (p["muse"], ["setup-muse-mcp"]),
        ("muse", "instructions"): (agents, global_args),
        ("grok", "mcp"): (p["grok_toml"], ["setup-grok-mcp"]),
        ("grok", "hooks"): (p["grok_hooks"], ["setup-grok-hooks"]),
        ("grok", "instructions"): (home / ".grok" / "rules" / "kindex.md",
                                   ["setup-grok-rules", "--install"]),
    }


@contextmanager
def readonly(*paths):
    if os.geteuid() == 0:
        pytest.skip("root can bypass write restrictions")
    modes = {path: S_IMODE(path.stat().st_mode) for path in paths}
    try:
        for path, mode in modes.items():
            path.chmod(mode & ~0o222)
        yield
    finally:
        for path, mode in modes.items():
            path.chmod(mode)


def observe(box, mode):
    before = snapshot(box.root)
    data = mode(box)
    assert snapshot(box.root) == before
    return data


def reports(box, key, state="absent", why="no-file"):
    data = observe(box, check)
    row = part(data, *key)
    assert (row["state"], row["why"]) == (state, why), row
    assert "through_links" not in row and "path" not in row
    assert data["summary"]["attached"] == 0
    assert all(h["attached"] is False for h in data["harnesses"])
    return observe(box, plan)


def blocked(box, key, blocker, why="no-file"):
    data = reports(box, key, why=why)
    # Save the plan first, but exercise the failure even on an overoptimistic plan.
    result = installer(box, cases(box)[key][1])
    assert result.returncode != 0, (result.stdout, result.stderr)
    assert step(data, *key) is None
    assert not_planned_entries(data, *key) == [
        {"harness": key[0], "part": key[1], "why": "not-writable", "path": str(blocker)}
    ]


def complete(box, key, why, *, state="absent"):
    data = reports(box, key, state=state, why=why)
    offer = step(data, *key)
    assert offer and offer["command"] == ["kin", *cases(box)[key][1]]
    assert not not_planned_entries(data, *key)
    result = installer(box, offer["command"][1:])
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert part(observe(box, check), *key)["state"] == "present"
    return offer


@pytest.mark.parametrize("shape", ["readonly", "linked", "dangling"])
def test_claude_mcp_exempt(tmp_path, shape):
    """W/L control. The external command has no known write strategy. Never run it."""
    box = Box(tmp_path)
    file = paths(box.home)["claude_home"]
    if shape == "readonly":
        put(file, {})
    else:
        target = box.root / "external"
        if shape == "linked":
            put(target, {})
        file.symlink_to(target)
    key = "claude", "mcp"
    with readonly(file) if shape == "readonly" else nullcontext():
        data = reports(box, key, why="no-file" if shape == "dangling" else "no-entry")
        offer = step(data, *key)
        assert offer and offer["command"][:3] == ["claude", "mcp", "add"]
        assert offer["writes"] == [str(file)]
        assert offer["also_writes"] == []
        assert "through_links" not in offer
        assert not not_planned_entries(data, *key)


def test_partial_antigravity_ignores_complete_file(tmp_path):
    """W1 control. Checking every input would reject a writable one-file repair."""
    box = Box(tmp_path)
    p = paths(box.home)
    first, second = p["agy_mcp"], p["agy_cli_mcp"]
    put(first, {"mcpServers": {"kindex": {"command": "kin-mcp"}}})
    second.parent.mkdir(parents=True)
    with readonly(first):
        before = snapshot(first.parent)
        offer = complete(box, ("antigravity", "mcp"), "", state="partial")
        assert offer["writes"] == [str(second)]
        assert offer["also_writes"] == []
        assert snapshot(first.parent) == before
        assert second.is_file()


@pytest.mark.parametrize("harness,name", [
    (h, p) for h in ("claude", "codex", "cursor", "antigravity", "muse", "grok")
    for p in ("mcp", "hooks", "instructions")
    if (h, p) not in (("claude", "mcp"), ("muse", "hooks"))
])
def test_missing_in_readonly_directory(tmp_path, harness, name):
    """W1–3. No installer can create its missing primary here."""
    box = Box(tmp_path)
    key = harness, name
    directory = cases(box)[key][0].parent
    directory.mkdir(parents=True)
    with readonly(directory):
        blocked(box, key, directory)


@pytest.mark.parametrize("case", ["cursor-file", "codex-backup", "codex-record", "claude-swap"])
def test_existing_write_blocked(tmp_path, case):
    """W1–2. Checking just the primary file misses record, backup and swap failures."""
    box = Box(tmp_path)
    if case == "cursor-file":
        key = "cursor", "mcp"
        blocker = paths(box.home)["cursor_mcp"]
    elif case == "claude-swap":
        key = "claude", "hooks"
        blocker = claude_settings(box).parent
    else:
        key = "codex", "hooks"
        put(codex_record(box), {})  # only the backup needs creation
        blocker = codex_record(box) if case == "codex-record" else codex_hooks(box).parent
    put(cases(box)[key][0], {})
    with readonly(blocker):
        blocked(box, key, blocker, "no-entry")


@pytest.mark.parametrize("case", ["plain", "in-place", "swap"])
def test_writable_step_retained(tmp_path, case):
    """W1–2 controls and L1. Rejecting all read-only paths loses runnable steps."""
    box = Box(tmp_path)
    if case == "swap":
        files = claude_settings(box), claude_record(box)
        for file in files:
            put(file, {})
        with readonly(*files):
            offer = complete(box, ("claude", "hooks"), "no-entry")
    elif case == "in-place":
        file = paths(box.home)["cursor_mcp"]
        put(file, {})
        with readonly(file.parent):
            offer = complete(box, ("cursor", "mcp"), "no-entry")
    else:
        offer = complete(box, ("cursor", "mcp"), "no-file")
    assert "through_links" not in offer


def test_missing_intermediate_directory(tmp_path):
    """W1. The installer must first create the rules directory."""
    box = Box(tmp_path)
    parent = box.home / ".cursor"
    parent.mkdir()
    with readonly(parent):
        blocked(box, ("cursor", "instructions"), parent)


def test_existing_reason_wins(tmp_path):
    """W4 control. Write restrictions must not hide a malformed entry."""
    box = Box(tmp_path)
    file = paths(box.home)["cursor_mcp"]
    put(file, {"mcpServers": []})
    with readonly(file):
        data = reports(box, ("cursor", "mcp"), "unreadable", "wrong-shape")
        assert step(data, "cursor", "mcp") is None
        assert not_planned_entries(data, "cursor", "mcp") == [
            {"harness": "cursor", "part": "mcp", "why": "wrong-shape"}
        ]
