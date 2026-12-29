"""Findings 3, 8 and 14: what the plan's `kin` steps say and really do (R3, R8, R14).

Authority: normative.
R3: with `--config FILE`, every step whose command starts with `kin` ends with
`--config` and `Path(FILE).expanduser().resolve()`; the `claude mcp add` step
and the commands without `--config` are unchanged; `--profile` and `--data-dir`
are not added.
R8: every step has `also_writes`, the absolute paths of the other files its
command creates or replaces: Claude `hooks` has `kindex-adapter.json` in the
Claude directory, then (only when the Claude settings file exists)
`settings.kindex-backup-D.json` beside it; Codex `hooks` has `kindex-hooks.json`
in the Codex directory, then (only when the Codex hooks file exists)
`hooks.kindex-backup-D.json`; D is the first 12 hex digits of the SHA-256 of that
file's bytes; every other step has `[]`.
R14: running each planned `kin` step on a made-up HOME exits 0, creates or
changes no file outside `writes` and `also_writes` (whole tree compared before
and after), then `--check` shows the part `present` and `--plan` no longer lists
it. The `claude ...` step is never run.

User expectation: the plan is an honest, runnable description. Falsifiers: a
redirected plan whose commands write `~/.codex` instead (finding 3); a step
whose command writes `kindex-adapter.json` or a backup that the plan never
named (finding 8); a step that does not leave its part `present` (finding 14).
"""

import hashlib
import subprocess
import sys
from pathlib import Path

import pytest

from test_attach_review141_helpers_independent import (  # noqa: F401
    NOW, attach, box, check, ok_json, paths, part, plan, put, step)

CLAUDE_MCP = ["claude", "mcp", "add", "--scope", "user", "--transport", "stdio",
              "kindex", "--", "kin-mcp"]
DEFAULT_COMMANDS = {
    ("claude", "mcp"): CLAUDE_MCP,
    ("claude", "hooks"): ["kin", "setup-hooks"],
    ("claude", "instructions"): ["kin", "setup-claude-md", "--install"],
    ("codex", "mcp"): ["kin", "setup-codex-mcp"],
    ("codex", "hooks"): ["kin", "setup-codex-hooks"],
    ("codex", "instructions"): ["kin", "setup-agents-md", "--install", "--global"],
    ("cursor", "mcp"): ["kin", "setup-cursor-mcp"],
    ("cursor", "hooks"): ["kin", "setup-cursor-hooks"],
    ("cursor", "instructions"): ["kin", "setup-cursor-rules", "--install"],
    ("antigravity", "mcp"): ["kin", "setup-antigravity-mcp"],
    ("antigravity", "hooks"): ["kin", "setup-antigravity-hooks"],
    ("antigravity", "instructions"): ["kin", "setup-antigravity-md", "--install"],
    ("muse", "mcp"): ["kin", "setup-muse-mcp"],
    ("muse", "instructions"): ["kin", "setup-agents-md", "--install", "--global"],
    ("grok", "mcp"): ["kin", "setup-grok-mcp"],
    ("grok", "hooks"): ["kin", "setup-grok-hooks"],
    ("grok", "instructions"): ["kin", "setup-grok-rules", "--install"],
}
DIRS = ("claude_dir", "codex_dir", "gemini_dir", "antigravity_dir",
        "antigravity_cli_dir", "cursor_dir", "muse_dir", "grok_dir")


def _redirect(box):
    """A config file moving every harness directory outside HOME; returns (file, alt root)."""
    alt = box.root / "alt"
    file = box.root / "redirect.yaml"
    lines = [f"{name}: {alt / name.removesuffix('_dir')}" for name in DIRS]
    file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return file, alt


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


# ---- R3: --config reaches the commands ----------------------------------------------

def _spellings(box, file):
    link = box.root / "link"
    link.symlink_to(file.parent, target_is_directory=True)
    return {
        "absolute": (str(file), file.resolve()),
        "relative": (str(Path("..") / file.relative_to(box.root)), (box.home / ".." / file.relative_to(box.root)).resolve()),
        "tilde": ("~/" + file.name, (box.home / file.name).resolve()),
        "symlink": (str(link / file.name), (file.parent / file.name).resolve()),
    }


@pytest.mark.parametrize("spelling", ["absolute", "relative", "tilde", "symlink"])
def test_every_kin_step_ends_with_the_resolved_config_path(box, spelling):
    file, alt = _redirect(box)
    if spelling == "tilde":
        (box.home / file.name).write_text(file.read_text(encoding="utf-8"), encoding="utf-8")
    argument, expected = _spellings(box, file)[spelling]

    data = plan(box, "--config", argument)

    assert {(s["harness"], s["part"]) for s in data["steps"]} == set(DEFAULT_COMMANDS)
    for s in data["steps"]:
        base = DEFAULT_COMMANDS[(s["harness"], s["part"])]
        if base[0] == "kin":
            assert s["command"] == [*base, "--config", str(expected)], s
        else:
            assert s["command"] == base
    # The redirected directories are what the plan names as written files.
    assert step(data, "codex", "mcp")["writes"] == [str(alt / "codex" / ("config" + ".toml"))]


def test_profile_and_data_dir_are_not_added_to_the_commands(box):
    file, _ = _redirect(box)
    file.write_text(file.read_text(encoding="utf-8")
                    + f"profiles:\n  local:\n    data_dir: {box.root / 'graph'}\n", encoding="utf-8")
    for extra in (["--profile", "local"], ["--data-dir", str(box.root / "other-graph")]):
        data = plan(box, "--config", str(file), *extra)
        for s in data["steps"]:
            if s["command"][0] == "kin":
                assert s["command"][-2:] == ["--config", str(file.resolve())]
                assert not {"--profile", "--data-dir", "local"} & set(s["command"])


# ---- R8: also_writes ----------------------------------------------------------------

def _also(data):
    for s in data["steps"]:
        assert isinstance(s["also_writes"], list), s
    return {(s["harness"], s["part"]): s["also_writes"] for s in data["steps"]}


def test_also_writes_names_the_adapter_and_hook_records_and_nothing_else(box):
    home = box.home
    data = plan(box)
    expected = {key: [] for key in DEFAULT_COMMANDS}
    expected["claude", "hooks"] = [str(home / ".claude" / ("kindex-adapter" + ".json"))]
    expected["codex", "hooks"] = [str(home / ".codex" / ("kindex-hooks" + ".json"))]
    assert _also(data) == expected
    # `writes` keeps its meaning.
    assert step(data, "claude", "hooks")["writes"] == [str(paths(home)["claude_settings"])]
    assert step(data, "codex", "hooks")["writes"] == [str(paths(home)["codex_hooks"])]


def test_also_writes_adds_the_backup_only_when_the_file_exists_named_by_its_digest(box):
    p = paths(box.home)
    put(p["claude_settings"], b'{"theme": "dark"}\n')
    put(p["codex_hooks"], b'{"hooks": {}}\n')

    also = _also(plan(box))

    claude_settings, codex_hooks = p["claude_settings"], p["codex_hooks"]
    assert also["claude", "hooks"] == [
        str(claude_settings.parent / ("kindex-adapter" + ".json")),
        str(claude_settings.parent / ("settings" + ".kindex-backup-" + _digest(claude_settings) + ".json"))]
    assert also["codex", "hooks"] == [
        str(codex_hooks.parent / ("kindex-hooks" + ".json")),
        str(codex_hooks.parent / ("hooks.kindex-backup-" + _digest(codex_hooks) + ".json"))]
    assert also["claude", "mcp"] == [] and also["codex", "mcp"] == []


def test_also_writes_follows_the_redirected_directories(box):
    file, alt = _redirect(box)
    put(alt / "codex" / "hooks.json", b'{"hooks": {}}\n')

    also = _also(plan(box, "--config", str(file)))

    assert also["claude", "hooks"] == [str(alt / "claude" / ("kindex-adapter" + ".json"))]
    assert also["codex", "hooks"] == [
        str(alt / "codex" / ("kindex-hooks" + ".json")),
        str(alt / "codex" / ("hooks.kindex-backup-" + _digest(alt / "codex" / "hooks.json") + ".json"))]


# ---- R14: run the planned steps --------------------------------------------------------

def _snapshot(*roots):
    found = {}
    for root in roots:
        if root.exists():
            for p in root.rglob("*"):
                if p.is_file():
                    found[p] = p.read_bytes()
    return found


def _existing_files(box):
    p = paths(box.home)
    for key, value in {
        "claude_settings": {"theme": "dark"},
        "codex_toml": 'model = "x"\n',
        "codex_hooks": {"hooks": {}},
        "cursor_mcp": {"mcpServers": {"other": {"command": "x"}}},
        "cursor_hooks": {"version": 1, "hooks": {}},
        "agy_mcp": {"mcpServers": {"other": {"command": "x"}}},
        "agy_hooks": {"other": 1},
        "muse": {"mcpServers": {"other": {"command": "x"}}},
        "grok_toml": 'model = "x"\n',
        "grok_hooks": {"hooks": {}},
    }.items():
        put(p[key], value)
    for note in (box.home / ".codex" / "AGENTS.md", box.home / ".claude" / "CLAUDE.md",
                 box.home / ".gemini" / "GEMINI.md"):
        put(note, "my own notes\n")
    return []


def _redirected_files(box):
    file, alt = _redirect(box)
    put(alt / "codex" / "hooks.json", {"hooks": {}})
    put(alt / "claude" / ("settings" + ".json"), {"theme": "dark"})
    return ["--config", str(file)]


SCENARIOS = {
    "empty-home": lambda box: [],
    "existing-files": _existing_files,
    "redirected": _redirected_files,
}


@pytest.mark.parametrize("scenario", sorted(SCENARIOS))
def test_each_planned_kin_step_writes_only_what_it_names_and_leaves_its_part_present(box, scenario):
    extra = SCENARIOS[scenario](box)
    alt = box.root / "alt"
    ran = 0
    for planned in plan(box, *extra)["steps"]:
        command = planned["command"]
        if command[0] != "kin":
            continue  # the `claude ...` step is never run
        where = (planned["harness"], planned["part"])
        before = _snapshot(box.home, alt, box.health)

        result = subprocess.run(
            [sys.executable, "-m", "kindex.cli", *command[1:]], cwd=box.home,
            env=box.env(), capture_output=True, text=True, timeout=60)

        assert result.returncode == 0, (where, result.stderr)
        after = _snapshot(box.home, alt, box.health)
        touched = {p for p in {*before, *after} if before.get(p) != after.get(p)}
        declared = {Path(p).resolve() for p in [*planned["writes"], *planned["also_writes"]]}
        assert touched <= declared, (where, sorted(map(str, touched - declared)))
        for path in map(Path, planned["also_writes"]):
            assert path.is_file(), (where, str(path))
        state = part(check(box, *extra), *where)
        assert state["state"] == "present", (where, state)
        assert step(plan(box, *extra), *where) is None, where
        ran += 1
    assert ran == len(DEFAULT_COMMANDS) - 1
    if scenario == "redirected":
        for default in (".codex", ".cursor", ".gemini", ".config", ".grok"):
            assert not (box.home / default).exists(), default
