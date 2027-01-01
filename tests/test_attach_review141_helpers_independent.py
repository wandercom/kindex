"""Shared fixtures for the review-141 `kin attach` tests (no tests of its own).

Everything runs `kin attach` as a subprocess on a made-up HOME inside a
temporary directory: no real HOME, no real harness file, no network. The only
programs a test may let a subprocess find on PATH are the ones written here.
"""

import json
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

NOW = "2026-12-28T10:00:00Z"
NAMES = ("claude", "codex", "cursor", "antigravity", "muse", "grok")
PARTS = ("mcp", "hooks", "instructions")

# Loaded into the child through PYTHONPATH: records every attempt by the Python
# process to start another program (R13's optional audit hook).
_AUDIT = '''\
import os, sys
_LOG = os.environ.get("ATTACH141_SPAWN_LOG")
_MARK = os.environ.get("ATTACH141_LOADED_MARK")
if _MARK:
    with open(_MARK, "a", encoding="utf-8") as out:
        out.write("loaded pid " + str(os.getpid()) + "\\n")
_EVENTS = {"subprocess.Popen", "os.system", "os.exec", "os.posix_spawn",
           "os.spawn", "os.fork", "os.forkpty"}
def _hook(event, args):
    if _LOG and event in _EVENTS:
        with open(_LOG, "a", encoding="utf-8") as out:
            out.write(event + " " + repr(args)[:300] + "\\n")
sys.addaudithook(_hook)
'''


class Box:
    """A temporary HOME, health directory and scratch area."""

    def __init__(self, root: Path):
        self.root = root.resolve()
        self.home = (self.root / "home").resolve()
        self.health = (self.root / "health").resolve()
        self.home.mkdir(parents=True, exist_ok=True)

    def env(self, **extra):
        env = {"HOME": str(self.home), "KIN_HEALTH_DIR": str(self.health),
               "PATH": str(self.root / "no-such-bin"), "PYTHONDONTWRITEBYTECODE": "1"}
        env.update(extra)
        return env


@pytest.fixture
def box(tmp_path, monkeypatch):
    made = Box(tmp_path)
    # In-process installers and Config() follow HOME: keep them on the made-up one.
    monkeypatch.setenv("HOME", str(made.home))
    for name in ("KIN_PROFILE", "KIN_PROJECT", "KIN_PROJECT_PATH"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("KIN_HEALTH_DIR", str(made.health))
    return made


def paths(home: Path):
    """Where each part's files are by default (names built from pieces)."""
    hooks, mcp_cfg = "hooks" + ".json", "mcp_config" + ".json"
    return {
        "claude_home": home / (".claude" + ".json"),
        "claude_settings": home / ".claude" / ("settings" + ".json"),
        "codex_toml": home / ".codex" / ("config" + ".toml"),
        "codex_hooks": home / ".codex" / hooks,
        "cursor_mcp": home / ".cursor" / ("mcp" + ".json"),
        "cursor_hooks": home / ".cursor" / hooks,
        "agy_mcp": home / ".gemini" / "config" / mcp_cfg,
        "agy_cli_mcp": home / ".gemini" / "antigravity-cli" / mcp_cfg,
        "agy_hooks": home / ".gemini" / "config" / hooks,
        "muse": home / ".config" / "muse" / ("settings" + ".json"),
        "grok_toml": home / ".grok" / ("config" + ".toml"),
        "grok_hooks": home / ".grok" / "hooks" / ("kindex" + ".json"),
    }


def put(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(value, bytes):
        path.write_bytes(value)
    else:
        path.write_text(value if isinstance(value, str) else json.dumps(value), encoding="utf-8")


def check(box, *args):  # noqa: D103
    return ok_json(attach(box, "--check", "--now", NOW, *args), "check")


def plan(box, *args):
    return ok_json(attach(box, "--plan", "--now", NOW, *args), "plan")


def part(data, harness, name):
    return next(h for h in data["harnesses"] if h["harness"] == harness)[name]


def step(data, harness, name):
    found = [s for s in data["steps"] if s["harness"] == harness and s["part"] == name]
    assert len(found) <= 1
    return found[0] if found else None


def expect_skipped(box, harness, name, state, why):
    """The part is reported with (state, why), is in not_planned with that why, has no step."""
    row = part(check(box), harness, name)
    assert (row["state"], row["why"]) == (state, why), row
    data = plan(box)
    assert step(data, harness, name) is None
    assert {"harness": harness, "part": name, "why": why} in data["not_planned"]


def expect_step(box, harness, name, command, writes=None):
    """The part has a repair step running `command` (and writing `writes`, if given)."""
    data = plan(box)
    found = step(data, harness, name)
    assert found is not None, data
    assert found["command"] == command
    if writes is not None:
        assert found["writes"] == [str(w) for w in writes]
    assert not any(n["harness"] == harness and n["part"] == name for n in data["not_planned"])


def attach(box, *args, cwd=None, env=None, timeout=30):
    """Run `kin attach ARGS`; subprocess.run kills and reaps the child on timeout."""
    return subprocess.run(
        [sys.executable, "-m", "kindex.cli", "attach", *args],
        cwd=cwd or box.home, capture_output=True, text=True, timeout=timeout,
        env=env if env is not None else box.env(),
    )


def ok_json(result, mode):
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout)
    assert data["schema"] == "kindex-attach/1"
    assert data["mode"] == mode
    return data


def usage_error(result):
    """A usage error: exit 2, text on stderr, nothing on stdout."""
    assert result.returncode == 2, (result.returncode, result.stdout, result.stderr)
    assert result.stdout == ""
    assert result.stderr.strip()


def recording_git(root: Path, log: Path) -> Path:
    """A `git` that records each call and answers nothing; returns its bin directory."""
    bin_dir = root / "recording-bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    script = bin_dir / "git"
    script.write_text(
        "#!/bin/sh\n"
        f"printf 'git %s\\n' \"$*\" >> {shlex.quote(str(log))}\n"
        "exit 1\n", encoding="utf-8")
    script.chmod(0o755)
    return bin_dir


def audit_dir(root: Path) -> Path:
    directory = root / "audit-hook"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "sitecustomize.py").write_text(_AUDIT, encoding="utf-8")
    return directory


def tree(root: Path):
    return {p.relative_to(root): p.read_bytes() if p.is_file() else None
            for p in [root, *root.rglob("*")] if p.exists() and not p.is_fifo()}
