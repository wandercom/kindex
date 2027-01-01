"""Shared helpers for the review-141b `kin attach` tests (no tests of its own).

The boundary these tests are about is the one between `kin attach --plan` and
the installers it names: the plan offers a command; the same command, run on
the same made-up HOME, must be able to finish. Everything runs as a subprocess
on a made-up HOME inside a temporary directory: no real HOME, no real harness
file, no network. The only program started is `python -m kindex.cli ...`.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

from test_attach_review141_helpers_independent import (  # noqa: F401
    NOW, box, check, expect_skipped, paths, part, plan, put, step)

# Installer argument lists, as the plan names them (docs/attach.md example run).
CLAUDE_HOOKS = ["setup-hooks"]
CODEX_HOOKS = ["setup-codex-hooks"]

# Harness settings names are built from pieces, as the other attach tests do.
SETTINGS = "settings" + ".json"
CLAUDE_RECORD = "kindex-adapter" + ".json"
CODEX_RECORD = "kindex-hooks" + ".json"


def claude_settings(box):
    return paths(box.home)["claude_settings"]


def claude_record(box):
    return box.home / ".claude" / CLAUDE_RECORD


def codex_hooks(box):
    return paths(box.home)["codex_hooks"]


def codex_record(box):
    return box.home / ".codex" / CODEX_RECORD


def installer(box, args, timeout=60):
    """Run one installer exactly as the plan names it, on the made-up HOME.

    subprocess.run kills and reaps the child if the timeout expires.
    """
    return subprocess.run(
        [sys.executable, "-m", "kindex.cli", *args],
        cwd=box.home, capture_output=True, text=True, timeout=timeout, env=box.env(),
    )


def snapshot(root: Path):
    """Everything under `root` as lstat sees it: links are not followed.

    Records type, link target, size, mode and modification time; content for
    readable regular files (an unreadable one is recorded by metadata only).
    """
    found = {}
    for current, dirs, files in os.walk(root, followlinks=False):
        for name in [*dirs, *files]:
            path = Path(current) / name
            info = path.lstat()
            kind = ("link" if path.is_symlink() else "dir" if path.is_dir()
                    else "file" if path.is_file() else "other")
            content = None
            if kind == "file":
                try:
                    content = path.read_bytes()
                except OSError:
                    content = None
            found[str(path.relative_to(root))] = (
                kind, os.readlink(path) if kind == "link" else None,
                info.st_size, info.st_mode, info.st_mtime_ns, content)
    return found


def not_planned_entries(data, harness, name):
    return [n for n in data["not_planned"] if n["harness"] == harness and n["part"] == name]


def expect_refused_and_installer_fails(box, harness, name, why, installer_args, *, run_installer=True):
    """The fault pair, on one home.

    1. `--check` shows the part `unreadable` with `why`; `--plan` has no step for
       it and lists it once in `not_planned` with the same `why`; neither mode
       changed anything under HOME.
    2. The installer command the plan would otherwise offer does not complete.
    The plan is read before the installer runs: the Codex installer rewrites the
    hooks file before it fails on its record.
    """
    before = snapshot(box.home)
    row = part(check(box), harness, name)
    assert (row["state"], row["why"]) == ("unreadable", why), row
    data = plan(box)
    assert step(data, harness, name) is None
    assert not_planned_entries(data, harness, name) == [
        {"harness": harness, "part": name, "why": why}]
    assert snapshot(box.home) == before, "kin attach changed the home"
    if run_installer:
        result = installer(box, installer_args)
        assert result.returncode != 0, (
            "the installer completes on a state the plan refuses", result.stdout, result.stderr)


def expect_planned_and_installer_completes(box, harness, name, installer_args, *, run_installer=True):
    """The control pair, on one home.

    The part is planned (a step, not in `not_planned`); the step's command is the
    ruled installer; run on the same home it exits 0 and `--check` then shows the
    part `present`. The command is taken from the plan, and only a `kin` command
    is ever started.
    """
    before = snapshot(box.home)
    data = plan(box)
    assert snapshot(box.home) == before, "kin attach --plan changed the home"
    found = step(data, harness, name)
    assert found is not None, ("the plan offers no step", data["not_planned"])
    assert found["command"][0] == "kin"
    assert found["command"][1:] == installer_args
    assert not_planned_entries(data, harness, name) == []
    if not run_installer:
        return
    result = installer(box, found["command"][1:])
    assert result.returncode == 0, (result.stdout, result.stderr)
    row = part(check(box), harness, name)
    assert (row["state"], row["why"]) == ("present", ""), row


def install_both(box):
    """Run the Claude and Codex hook installers on a home with nothing in it."""
    for args in (CLAUDE_HOOKS, CODEX_HOOKS):
        result = installer(box, args)
        assert result.returncode == 0, (args, result.stdout, result.stderr)


def drop_event(path: Path, event: str):
    """Take one event out of an installer-written hooks file, by hand."""
    data = json.loads(path.read_text(encoding="utf-8"))
    del data["hooks"][event]
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def handler(command, **extra):
    return {"type": "command", "command": command, **extra}
