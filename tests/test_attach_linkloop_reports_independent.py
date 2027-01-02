"""Regression tests for attach R0–R8. Only the CLI sees the synthetic HOME."""

import os
import stat

import pytest

from test_attach_review141_helpers_independent import (
    NAMES, NOW, PARTS, Box, attach, ok_json, part, paths, put,
)
from test_attach_review141b_helpers_independent import claude_record, codex_record
from test_attach_review143_helpers_independent import assert_config_plan

ORDER = [(h, p) for h in NAMES for p in PARTS]
SHARED = ("muse", "instructions")
MUSE_HOOKS = ("muse", "hooks")


def inventory(root):
    """Include the home directory itself and never descend through a link."""
    pending = [root]
    found = {}
    while pending:
        path = pending.pop()
        info = os.lstat(path)
        content = None
        if stat.S_ISDIR(info.st_mode):
            pending.extend(path.iterdir())
        elif stat.S_ISLNK(info.st_mode):
            content = os.readlink(path)
        elif stat.S_ISREG(info.st_mode):
            content = path.read_bytes()
        found[path] = info.st_mode, info.st_mtime_ns, content
    return found


def run(box, mode, *args, env=None):
    before = inventory(box.root)
    result = attach(box, "--" + mode, "--now", NOW, *args, cwd=box.root, env=env)
    assert inventory(box.root) == before
    assert "Traceback" not in result.stderr
    return result


def reports(box, *args, both=True, env=None):
    """R4. A usage error, traceback, or flag-dependent output fails here."""
    results = []
    for mode in ("check", "plan"):
        plain = run(box, mode, *args, env=env)
        data = ok_json(plain, mode)
        if both:
            flagged = run(box, mode, *args, "--json", env=env)
            ok_json(flagged, mode)
            assert flagged.stdout == plain.stdout
        results.append(data)
    check, plan = results
    assert [row["harness"] for row in check["harnesses"]] == list(NAMES)
    return check, plan


def key(entry):
    return entry["harness"], entry["part"]


def assert_loop(before, after, directory, affected, present=None, *, config_loop=False):
    """R1–3. Reject overbroad refusal, wrong prefix, and hidden repair steps."""
    old, previous = before
    check, plan = after
    for field in ("registry", "at", "window_days", "limits", "unattributed", "summary"):
        assert check[field] == old[field]
    for field in ("at", "limits"):
        assert plan[field] == previous[field]

    for row, original in zip(check["harnesses"], old["harnesses"], strict=True):
        assert row["use"] == original["use"]
        # None of these homes has both MCP and native hooks or Muse MCP.
        assert row["attached"] is False
        for name in PARTS:
            pair = row["harness"], name
            if pair in affected:
                assert row[name] == {
                    "state": "unreadable", "why": "link-loop",
                    "paths": [str(directory)], "missing": [],
                }, pair
            elif pair == present:
                why = "shared-rules" if pair == SHARED else ""
                assert (row[name]["state"], row[name]["why"]) == ("present", why)
            else:
                assert row[name] == original[name], pair

    def unaffected(entries):
        return [e for e in entries if key(e) not in affected and key(e) != present]

    if config_loop:
        # Review 143 R1. .config also blocks configuration for kin installers.
        assert_config_plan(previous, plan, directory, affected)
        return
    assert plan["steps"] == unaffected(previous["steps"])
    refusals = unaffected(previous["not_planned"]) + [
        {"harness": h, "part": p, "why": "link-loop", "path": str(directory)}
        for h, p in affected
    ]
    assert plan["not_planned"] == sorted(refusals, key=lambda e: ORDER.index(key(e)))


def parts(harness):
    return {(harness, name) for name in PARTS}


@pytest.mark.parametrize("directory,affected", [
    (".claude", parts("claude") | {SHARED}),
    (".codex", parts("codex") | {SHARED}),
    (".cursor", parts("cursor")),
    (".grok", parts("grok")),
    (".gemini", parts("antigravity")),
    (".config/muse", {("muse", "mcp")}),
    (".config", {("muse", "mcp")}),
])
@pytest.mark.parametrize("shape", ["self", "pair"])
def test_directory_loop(tmp_path, directory, affected, shape):
    box = Box(tmp_path)
    link = box.home / directory
    link.parent.mkdir(parents=True, exist_ok=True)
    if directory == ".gemini":
        put(paths(box.home)["cursor_mcp"], {"mcpServers": {"kindex": {}}})
        put(paths(box.home)["codex_toml"], "[mcp_servers.kindex]\n")
    before = reports(box, both=False)
    if directory == ".gemini":
        for harness in ("cursor", "codex"):
            assert part(before[0], harness, "mcp")["state"] == "present"
            assert (harness, "hooks") in map(key, before[1]["steps"])
    if shape == "self":
        os.symlink(link.name, link)
    else:
        peer = link.with_name("peer")
        os.symlink(peer.name, link)
        os.symlink(link.name, peer)
    assert_loop(before, reports(box), link, affected, config_loop=directory == ".config")


@pytest.mark.parametrize("child,names", [
    ("config", ("mcp", "hooks")),
    ("antigravity-cli", ("mcp",)),
])
@pytest.mark.parametrize("paired", [False, True], ids=["self", "pair"])
def test_antigravity_child(tmp_path, child, names, paired):
    """R1. A broken subtree must leave sibling parts alone."""
    box = Box(tmp_path)
    link = box.home / ".gemini" / child
    link.parent.mkdir()
    before = reports(box, both=False)
    if paired:
        os.symlink(child, link.parent / "other")
        os.symlink("other", link)
    else:
        os.symlink(link, link)
    assert_loop(before, reports(box), link, {("antigravity", p) for p in names})


@pytest.mark.parametrize("shape", ["alias", "configured", "below"])
def test_first_looping_prefix(tmp_path, shape):
    """R0. An alias names itself, a configured descendant names its ancestor."""
    box = Box(tmp_path)
    ring = box.root / "ring"
    link = box.home / ".cursor" if shape == "alias" else ring
    args = []
    if shape != "alias":
        config = box.root / "custom.yaml"
        target = ring / "deeper" if shape == "below" else ring
        put(config, {"cursor_dir": str(target)})
        args = ["--config", str(config)]
    before = reports(box, *args, both=False)
    os.symlink(ring.name, ring)
    if shape == "alias":
        os.symlink(ring, link)
    assert_loop(before, reports(box, *args), link, parts("cursor"))


@pytest.mark.parametrize("harness", ["claude", "codex"])
def test_readable_peer_wins(tmp_path, harness):
    """R1–2. A readable entry precludes both refusal and repair."""
    box = Box(tmp_path)
    link = box.home / ("." + harness)
    if harness == "claude":
        put(paths(box.home)["claude_home"], {"mcpServers": {"kindex": {}}})
        present = ("claude", "mcp")
    else:
        put(box.home / ".claude" / "CLAUDE.md", "## Kindex memory\n")
        present = SHARED
    before = reports(box, both=False)
    os.symlink(link.name, link)
    affected = (parts(harness) | {SHARED}) - {present}
    assert_loop(before, reports(box), link, affected, present)


def test_claude_override_leaves_instructions_under_home(tmp_path):
    """R1 amendment 1. Only instructions encounter the loop, even with an override."""
    box = Box(tmp_path)
    target = box.root / "custom"
    target.mkdir()
    config = box.root / "custom.yaml"
    put(config, {"claude_dir": str(target)})
    args = ["--config", str(config)]
    before = reports(box, *args, both=False)
    link = box.home / ".claude"
    os.symlink(link.name, link)
    assert_loop(before, reports(box, *args), link, {("claude", "instructions"), SHARED})


@pytest.mark.parametrize("below", [False, True], ids=["home", "ancestor"])
def test_home_loop(tmp_path, below):
    """R5. Even an inaccessible HOME leaves Muse hooks and external health alone."""
    box = Box(tmp_path)
    ring = box.root / "ring"
    box.home = ring / "home" if below else ring
    box.home.mkdir(parents=True)
    before = reports(box, both=False)
    ring.rename(box.root / "plain")
    os.symlink(ring.name, ring)
    after = reports(box)
    assert_loop(before, after, ring, set(ORDER) - {MUSE_HOOKS})
    hooks = part(after[0], *MUSE_HOOKS)
    assert (hooks["state"], hooks["why"]) == ("unsupported", "no-native-hooks")
    assert after[1]["steps"] == []


@pytest.mark.parametrize("location", ["file", "parent"])
def test_user_config_falls_through(tmp_path, location):
    """R6. Falling straight to defaults loses the second candidate's override."""
    box = Box(tmp_path)
    root = box.home / ".config"
    target = box.root / "custom"
    put(root / "conv" / "conv.yaml", {"cursor_dir": str(target)})
    link = root / "kindex"
    if location == "file":
        link.mkdir()
        link = link / "kin.yaml"
    os.symlink(link.name, link)
    check, plan = reports(box)
    for name in PARTS:
        files = part(check, "cursor", name)["paths"]
        assert files and all(path.startswith(str(target) + "/") for path in files)
    # Review 143 R1. Cursor sees the fallback, but its installers stop earlier.
    assert not any(entry["harness"] == "cursor" for entry in plan["steps"])
    assert [e for e in plan["not_planned"] if e["harness"] == "cursor"] == [
        {"harness": "cursor", "part": name, "why": "config-link-loop", "path": str(link)}
        for name in PARTS
    ]


@pytest.mark.parametrize("below", [False, True], ids=["file", "ancestor"])
def test_explicit_config_error(tmp_path, below):
    """R6. Explicit selection must fail cleanly and identify the requested file."""
    box = Box(tmp_path)
    link = box.root / "ring"
    os.symlink(link.name, link)
    config = str(link / "kin.yaml" if below else link)
    for mode in ("check", "plan"):
        result = run(box, mode, "--config", config)
        assert result.returncode == 2
        assert result.stdout == ""
        assert len(result.stderr.splitlines()) == 1
        assert config in result.stderr


@pytest.mark.parametrize("below", [False, True], ids=["health", "ancestor"])
def test_health_loop(tmp_path, below):
    """R7. A failed registry lookup is not absence and cannot alter repairs."""
    box = Box(tmp_path)
    ring = box.health
    if below:
        box.health = ring / "nested"
    check_health_loop(box, ring, box.health)


def test_default_health_loop(tmp_path):
    """R7. Without an override, a looping .kindex blocks the default registry."""
    box = Box(tmp_path)
    ring = box.home / ".kindex"
    env = {"HOME": str(box.home), "PATH": str(box.root / "no-such-bin"),
           "PYTHONDONTWRITEBYTECODE": "1"}
    check_health_loop(box, ring, ring / "health", env=env)


def check_health_loop(box, ring, health, env=None):
    old, previous = reports(box, both=False, env=env)
    os.symlink(ring.name, ring)
    check, plan = reports(box, env=env)
    assert plan == previous
    assert check["limits"] == old["limits"]
    assert check["registry"] == {
        "path": str(health / "health.sqlite3"),
        "state": "unreadable", "monitoring_enabled": None,
    }
    for row in check["harnesses"]:
        harness = row["harness"]
        for name in PARTS:
            assert row[name] == part(old, harness, name)
        assert row["use"] == {
            "state": "no-evidence",
            "why": "not-attributed" if harness == "muse" else "registry-unreadable",
            "sessions": 0, "hook_events": 0, "tool_calls": 0,
            "session_tags": 0, "searches": 0, "captures": 0, "last_use_at": None,
        }


@pytest.mark.parametrize("shape", ["real", "chain", "dangling"])
def test_terminating_directory_control(tmp_path, shape):
    """R8. Follow finite links for check, including the absent endpoint.

    The dangling directory's writability is unspecified (attach.md Limits).
    A populated endpoint distinguishes this from review142's empty MCP case.
    """
    box = Box(tmp_path)
    link = box.home / ".cursor"
    target = box.root / "destination"
    mcp = target / paths(box.home)["cursor_mcp"].name
    if shape != "dangling":
        put(mcp, {"mcpServers": {"kindex": {}}})
    if shape == "chain":
        peer = box.home / "via"
        os.symlink(target, peer)
        os.symlink(peer.name, link)
    else:
        os.symlink(target, link)
    check, plan = reports(box)
    state, why = ("absent", "no-file") if shape == "dangling" else ("present", "")
    assert part(check, "cursor", "mcp") == {
        "state": state, "why": why, "paths": [str(mcp)], "missing": [],
    }
    assert all(entry["why"] != "link-loop" for entry in plan["not_planned"])
    if state == "present":
        assert ("cursor", "mcp") not in map(key, plan["steps"] + plan["not_planned"])


@pytest.mark.parametrize("harness,name,why", [
    ("cursor", "mcp", "not-parsed"),
    ("cursor", "instructions", "not-parsed"),
    ("claude", "hooks", "linked"),
    ("codex", "hooks", "record-unreadable"),
])
def test_local_loop_control(tmp_path, harness, name, why):
    """R8. Preserve file, record and Cursor rules reasons in both modes."""
    box = Box(tmp_path)
    link = {
        ("cursor", "mcp"): paths(box.home)["cursor_mcp"],
        ("cursor", "instructions"): box.home / ".cursor" / "rules",
        ("claude", "hooks"): claude_record(box),
        ("codex", "hooks"): codex_record(box),
    }[harness, name]
    link.parent.mkdir()
    os.symlink(link.name, link)
    check, plan = reports(box)
    row = part(check, harness, name)
    assert (row["state"], row["why"]) == ("unreadable", why)
    assert (harness, name) not in map(key, plan["steps"])
    assert [e for e in plan["not_planned"] if key(e) == (harness, name)] == [
        {"harness": harness, "part": name, "why": why}
    ]
