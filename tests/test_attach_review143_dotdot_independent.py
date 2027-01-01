"""Review 143 R0/R3. ENOENT at missing must not hide the resolution loop."""

import os

import pytest

from test_attach_linkloop_reports_independent import (
    MUSE_HOOKS, ORDER, SHARED, assert_loop, key, parts, reports, run,
)
from test_attach_review141_helpers_independent import Box, PARTS, ok_json, part, paths, put
from test_attach_review143_helpers_independent import assert_config_plan, dotdot, location


@pytest.mark.parametrize("directory,affected", [
    (".claude", parts("claude") | {SHARED}),
    (".codex", parts("codex") | {SHARED}),
    (".cursor", parts("cursor")),
    (".grok", parts("grok")),
    (".gemini", parts("antigravity")),
    (".gemini/config", {("antigravity", "mcp"), ("antigravity", "hooks")}),
    (".gemini/antigravity-cli", {("antigravity", "mcp")}),
    (".config/muse", {("muse", "mcp")}),
    (".config", {("muse", "mcp")}),
    ("configured", parts("cursor")),
    (".", set(ORDER) - {MUSE_HOOKS}),
])
def test_dotdot_directory(tmp_path, directory, affected):
    """Report the original prefix, never ring or an unaffected sibling."""
    box = Box(tmp_path)
    link = location(box, directory)
    link.parent.mkdir(parents=True, exist_ok=True)
    before = reports(box, both=False)
    if link == box.home:
        box.home.rmdir()
    dotdot(link)
    assert_loop(before, reports(box), link, affected, config_loop=directory == ".config")


def test_dotdot_fallback(tmp_path):
    """Skipping the primary candidate must still apply the second."""
    box = Box(tmp_path)
    config = box.home / ".config"
    target = box.root / "custom"
    put(config / "conv/conv.yaml", {"cursor_dir": str(target)})
    link = config / "kindex/kin.yaml"
    link.parent.mkdir()
    before = reports(box, both=False)
    dotdot(link)
    check, plan = reports(box)
    for name in PARTS:
        files = part(check, "cursor", name)["paths"]
        assert files and all(path.startswith(str(target) + "/") for path in files)
    assert_config_plan(before[1], plan, link)


def test_dotdot_explicit(tmp_path):
    """A bad explicit selection must yield the usage error with original spelling."""
    box = Box(tmp_path)
    dotdot(box.root / "custom.yaml")
    for mode in ("check", "plan"):
        result = run(box, mode, "--config", "./custom.yaml")
        assert result.returncode == 2
        assert result.stdout == ""
        assert result.stderr.splitlines() == ["Error: Kindex config file not found: ./custom.yaml"]


@pytest.mark.parametrize("default", [True, False])
def test_dotdot_health(tmp_path, default):
    """Unreadable registry evidence cannot change the part states or plan."""
    box = Box(tmp_path)
    env = box.env()
    health = box.health
    if default:
        del env["KIN_HEALTH_DIR"]
        health = box.home / ".kindex/health"
        health.parent.mkdir()
    old, previous = reports(box, both=False, env=env)
    dotdot(health)
    check, plan = reports(box, env=env)
    assert plan == previous
    assert check["registry"] == {
        "path": str(health / "health.sqlite3"),
        "state": "unreadable", "monitoring_enabled": None,
    }
    for row in check["harnesses"]:
        h = row["harness"]
        for name in PARTS:
            assert row[name] == part(old, h, name)
        use = row["use"]
        assert use["state"] == "no-evidence"
        assert use["why"] == ("not-attributed" if h == "muse" else "registry-unreadable")


@pytest.mark.parametrize("kind", ["mcp", "rules"])
def test_dotdot_leaf_control(tmp_path, kind):
    """A blanket refusal would misclassify dangling files and Cursor rules."""
    box = Box(tmp_path)
    link = paths(box.home)["cursor_mcp"] if kind == "mcp" else box.home / ".cursor/rules"
    link.parent.mkdir()
    os.symlink("nothing", link)
    before = reports(box, both=False)
    os.unlink(link)
    dotdot(link)
    after = reports(box)
    if kind == "mcp":
        assert after == before
        return

    # R3 correction. A dangling rules directory can change the instructions
    # destination and writability. Its repair is unspecified, its loop status is not.
    assert after[0] == before[0]

    def unrelated(entries):
        return [e for e in entries if key(e) != ("cursor", "instructions")]

    for field in ("steps", "not_planned"):
        assert unrelated(after[1][field]) == unrelated(before[1][field])
    for plan in (before[1], after[1]):
        assert all(e["why"] != "link-loop" for e in plan["not_planned"])


def test_dotdot_existing_link_control(tmp_path):
    """R0 amendment 1. Dropping sub/.. before following sub hits the wrong cdir."""
    box = Box(tmp_path)
    home = box.home
    (home / "deep/x").mkdir(parents=True)
    (home / "deep/cdir").mkdir()
    os.symlink("deep/x", home / "sub")
    os.symlink("cdir", home / "cdir")
    cursor = home / ".cursor"

    def outputs():
        check = run(box, "check")
        plan = run(box, "plan")
        for row in ok_json(check, "check")["harnesses"]:
            for name in PARTS:
                assert row[name]["why"] != "link-loop"
        for entry in ok_json(plan, "plan")["not_planned"]:
            assert entry["why"] != "link-loop"
        return check.stdout, plan.stdout

    os.symlink("deep/cdir", cursor)
    direct = outputs()
    os.unlink(cursor)
    os.symlink("sub/../cdir", cursor)
    assert outputs() == direct
