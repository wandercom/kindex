"""Review 143 R1. A skipped user config can still stop installers."""

import os
import subprocess
import sys
from stat import S_IMODE

import pytest

from test_attach_linkloop_reports_independent import inventory, key, reports, run
from test_attach_review141_helpers_independent import Box, ok_json, part, paths, put
from test_attach_review141_plan_independent import DEFAULT_COMMANDS
from test_attach_review143_helpers_independent import SURVIVORS, assert_config_plan, dotdot


def install(box, step, suffix=()):
    command = step["command"]
    assert command[0] == "kin"
    assert command == [*DEFAULT_COMMANDS[key(step)], *suffix]
    return subprocess.run(
        [sys.executable, "-m", "kindex.cli", *command[1:]],
        cwd=box.root, env=box.env(), capture_output=True, text=True, timeout=30,
    )


def kin_steps(plan):
    steps = [s for s in plan["steps"] if s["command"][0] == "kin"]
    assert [key(s) for s in steps] == [
        pair for pair, command in DEFAULT_COMMANDS.items() if command[0] == "kin"
    ]
    return steps


@pytest.mark.parametrize("case", ["primary", "fallback", "parent", "secondary", "dotdot"])
def test_config_refusal(tmp_path, case):
    """R1 a–d, f. A successful check does not imply a runnable repair."""
    box = Box(tmp_path)
    root = box.home / ".config"
    link = root / "kindex/kin.yaml"
    if case == "parent":
        link = link.parent
    elif case == "secondary":
        link = root / "conv/conv.yaml"
    elif case == "fallback":
        put(root / "conv/conv.yaml", {"cursor_dir": str(box.root / "custom")})
    link.parent.mkdir(parents=True, exist_ok=True)
    old, previous = reports(box, both=False)
    if case == "dotdot":
        dotdot(link)
    else:
        os.symlink(link.name, link)
    check, plan = reports(box, both=False)
    assert check == old
    # Python 3.13+ installers get past this loop. The plan still refuses everywhere.
    if case == "primary" and sys.version_info < (3, 13):
        untouched = inventory(box.root)
        for step in kin_steps(previous):
            if key(step) not in SURVIVORS:
                result = install(box, step)
                assert result.returncode != 0, step
                assert inventory(box.root) == untouched, step
    assert_config_plan(previous, plan, link)
    if case in ("primary", "fallback"):
        for step in plan["steps"]:
            if step["command"][0] == "kin":
                result = install(box, step)
                assert result.returncode == 0, result.stderr
                after = ok_json(run(box, "check"), "check")
                assert part(after, *key(step))["state"] == "present"


@pytest.mark.parametrize("case", ["unused", "dangling", "explicit"])
def test_runnable_control(tmp_path, case):
    """R1 controls. Over-refusal or lost explicit selection breaks real installs."""
    box = Box(tmp_path)
    primary = box.home / ".config/kindex/kin.yaml"
    primary.parent.mkdir(parents=True)
    args = []
    if case == "unused":
        put(primary, {})
        secondary = box.home / ".config/conv/conv.yaml"
        secondary.parent.mkdir()
        os.symlink(secondary.name, secondary)
    elif case == "dangling":
        os.symlink("nothing", primary)
    else:
        os.symlink(primary.name, primary)
        explicit = box.root / "chosen.yaml"
        put(explicit, {})
        args = ["--config", str(explicit)]
    _, plan = reports(box, *args, both=False)
    assert all(e["why"] != "config-link-loop" for e in plan["not_planned"])
    for step in kin_steps(plan):
        result = install(box, step, args)
        assert result.returncode == 0, (step, result.stderr)


@pytest.mark.skipif(os.geteuid() == 0, reason="root can bypass write restrictions")
def test_config_loop_precedes_not_writable(tmp_path):
    """R1. A permission repair alone cannot unblock a looping user config."""
    box = Box(tmp_path)
    target = paths(box.home)["codex_toml"]
    put(target, 'model = "x"\n')
    link = box.home / ".config/kindex/kin.yaml"
    link.parent.mkdir(parents=True)

    def assert_refusal(why, path):
        plan = ok_json(run(box, "plan"), "plan")
        pair = ("codex", "mcp")
        assert pair not in map(key, plan["steps"])
        assert [e for e in plan["not_planned"] if key(e) == pair] == [
            {"harness": "codex", "part": "mcp", "why": why, "path": str(path)}
        ]

    original = S_IMODE(target.stat().st_mode)
    try:
        target.chmod(0o400)
        assert_refusal("not-writable", target)
        os.symlink(link.name, link)
        assert_refusal("config-link-loop", link)
    finally:
        target.chmod(original)
