"""Normative CLI tests for kin attach/1, including Validator readings 1–12.

Use the shipped writers for normal states and explicit damaged or incomplete
files for the states they cannot produce. No harness or graph is required.
"""

import hashlib
import json
import sqlite3
import subprocess
import sys
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from kindex import setup, supervisor_health
from kindex.config import Config

NOW = "2026-12-28T10:00:00"
UTC = NOW + "+00:00"
NAMES = ("claude", "codex", "cursor", "antigravity", "muse", "grok")
PARTS = ("mcp", "hooks", "instructions")
COMMANDS = {
    "claude": ("claude mcp add --scope user --transport stdio kindex -- kin-mcp",
               "kin setup-hooks", "kin setup-claude-md --install"),
    "codex": ("kin setup-codex-mcp", "kin setup-codex-hooks",
              "kin setup-agents-md --install --global"),
    "cursor": ("kin setup-cursor-mcp", "kin setup-cursor-hooks",
               "kin setup-cursor-rules --install"),
    "antigravity": ("kin setup-antigravity-mcp", "kin setup-antigravity-hooks",
                    "kin setup-antigravity-md --install"),
    "muse": ("kin setup-muse-mcp", None, "kin setup-agents-md --install --global"),
    "grok": ("kin setup-grok-mcp", "kin setup-grok-hooks", "kin setup-grok-rules --install"),
}


def paths(c):
    settings = "settings" + ".json"
    hooks = "hooks" + ".json"
    agy = "mcp_config" + ".json"
    home = Path.home().resolve()
    claude = home / ".claude" / "CLAUDE.md"
    agents = c.codex_path / "AGENTS.md"
    plugin = c.claude_path / settings
    return {
        "claude": ([home / (".claude" + ".json"), plugin], [plugin], [claude]),
        "codex": ([c.codex_path / ("config" + ".toml")], [c.codex_path / hooks], [agents]),
        "cursor": ([c.cursor_path / ("mcp" + ".json")], [c.cursor_path / hooks],
                   [c.cursor_path / "rules/kindex.mdc"]),
        "antigravity": ([c.antigravity_path / agy, c.antigravity_cli_path / agy],
                        [c.antigravity_path / hooks], [c.gemini_path / "GEMINI.md"]),
        "muse": ([c.muse_path / settings], [], [agents, claude]),
        "grok": ([c.grok_path / ("config" + ".toml")], [c.grok_path / "hooks" / ("kindex" + ".json")],
                 [c.grok_path / "rules/kindex.md"]),
    }


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(value, bytes):
        path.write_bytes(value)
    else:
        path.write_text(value if isinstance(value, str) else json.dumps(value), encoding="utf-8")


def tree(root):
    return {p.relative_to(root): p.read_bytes() if p.is_file() else None
            for p in [root, *root.rglob("*")] if p.exists()}


@pytest.fixture
def home(hermetic_user_config, tmp_path, monkeypatch):
    # Only select fixture locations. Leave the real installers and writer intact.
    monkeypatch.setenv("KIN_HEALTH_DIR", str(tmp_path / "registry"))
    monkeypatch.setenv("PATH", str(tmp_path / "empty-bin"))
    return hermetic_user_config.resolve()


def run(*args):
    home = Path.home().resolve()
    registry = supervisor_health.health_dir().resolve()
    before = tree(home), tree(registry)
    result = subprocess.run(
        [sys.executable, "-m", "kindex.cli", "attach", *args],
        cwd=home, capture_output=True, text=True, timeout=30,
        env={"HOME": str(home), "KIN_HEALTH_DIR": str(registry),
             "PATH": str(home / "empty-bin"), "PYTHONDONTWRITEBYTECODE": "1"},
    )
    assert (tree(home), tree(registry)) == before
    return result


def report(mode="check", *args, now=NOW + "Z"):
    result = run("--" + mode, "--now", now, *args)
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout)
    assert data["schema"] == "kindex-attach/1"
    assert data["mode"] == mode
    assert data["at"] == UTC
    limits = data["limits"]
    assert isinstance(limits, list) and len(limits) >= 4
    assert all(isinstance(line, str) and line.strip() for line in limits)
    if mode == "plan":
        assert "window_days" not in data
    return data


PRESENT = ("present", "")
EMPTY = ("absent", "no-entry")
BAD = ("unreadable", "not-parsed")
WRONG = ("unreadable", "wrong-shape")  # R6
SKIPS = ("absent", "installer-skips")  # R7
SHARED = ("present", "shared-rules")


def also_writes(name, part, files):
    """R8: the other files the planned command writes, derived from the ruling."""
    if (name, part) == ("claude", "hooks"):
        record, backup = "kindex-adapter" + ".json", "settings.kindex-backup-{}" + ".json"
    elif (name, part) == ("codex", "hooks"):
        record, backup = "kindex-hooks" + ".json", "hooks.kindex-backup-{}" + ".json"
    else:
        return []
    target = files[0]
    found = [target.parent / record]
    if target.exists():
        found.append(target.parent / backup.format(hashlib.sha256(target.read_bytes()).hexdigest()[:12]))
    return list(map(str, found))


def compare(expected, *args, config=None):
    """Check both views against fixture facts, never derive a plan from CLI output."""
    data = report("check", *args)
    assert [row["harness"] for row in data["harnesses"]] == list(NAMES)
    steps, skipped = [], []
    attached = 0
    locations = paths(config or Config())
    config_words = []
    if "--config" in args:
        given = Path(args[args.index("--config") + 1])
        config_words = ["--config", str(given.expanduser().resolve())]
    for name, row in zip(NAMES, data["harnesses"]):
        for part, files, command in zip(PARTS, locations[name], COMMANDS[name]):
            default = ("absent", "no-file") if command else ("unsupported", "no-native-hooks")
            state, why, *missing = expected.get((name, part), default)
            actual = row[part]
            assert (actual["state"], actual["why"]) == (state, why), (name, part)
            assert actual["paths"] == list(map(str, files))
            # Missing event order isn't specified.
            assert isinstance(actual["missing"], list)
            assert sorted(actual["missing"]) == sorted(missing)
            if state == "present":
                continue
            if why in {"not-parsed", "legacy-key", "no-native-hooks",
                       "wrong-shape", "installer-skips"}:  # R6, R7: not planned
                skipped.append(dict(harness=name, part=part, why=why))
            else:
                # Only Antigravity MCP can write two targets (readings 1, 9).
                writes = list(map(str, files[:1]))
                if (name, part) == ("antigravity", "mcp"):
                    writes = missing or list(map(str, files))
                words = command.split()
                if words[0] == "kin":
                    words += config_words  # R3: kin steps end with --config FILE
                steps.append(dict(harness=name, part=part, command=words, writes=writes,
                                  also_writes=also_writes(name, part, files)))  # R8
        covered = (row["mcp"]["state"] == "present"
                   and row["hooks"]["state"] in {"present", "unsupported"})
        assert row["attached"] is covered
        attached += covered
    assert data["summary"]["attached"] == attached
    plan = report("plan", *args)
    assert plan["steps"] == steps
    assert plan["not_planned"] == skipped
    return data


def use(state="no-evidence", why="", sessions=0, hooks=0, calls=0,
        tags=0, searches=0, captures=0, last=None):
    return dict(state=state, why=why, sessions=sessions, hook_events=hooks,
                tool_calls=calls, session_tags=tags, searches=searches,
                captures=captures, last_use_at=last)


def registry(data, state, enabled):
    info = data["registry"]
    assert info["path"] == str(supervisor_health.health_dir().resolve() / "health.sqlite3")
    assert info["state"] == state
    assert info["monitoring_enabled"] is enabled
    if state != "present":
        assert data["unattributed"] == {"sessions": 0, "tool_calls": 0}
        for row in data["harnesses"]:
            reason = "not-attributed" if row["harness"] == "muse" else "registry-" + state
            assert row["use"] == use(why=reason)
        assert data["summary"]["used"] == 0


@pytest.mark.parametrize("mode", ["check", "plan"])
def test_omitting_now_reports_current_utc_time(home, mode):
    before = datetime.now(timezone.utc)
    result = run("--" + mode)
    after = datetime.now(timezone.utc)
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout)
    assert data["mode"] == mode
    at = datetime.fromisoformat(data["at"].replace("Z", "+00:00"))
    assert at.utcoffset() == timedelta(0)
    assert before <= at <= after


def test_enabled_monitor_without_database_stays_absent_in_both_modes(home):
    put(supervisor_health.health_dir() / ("config" + ".json"), {"enabled": True})
    data = report()
    assert [row["harness"] for row in data["harnesses"]] == list(NAMES)
    registry(data, "absent", True)
    report("plan")


def test_empty_home_plans_every_supported_part_without_creating_anything(home):
    data = compare({})
    registry(data, "absent", False)
    assert data["window_days"] == 7
    assert data["summary"] == {"harnesses": 6, "attached": 0, "used": 0}
    assert report("check", "--json", now="2026-12-28T12:00:00+02:00") == data
    assert report("plan", "--json", "--days", "30", now=NOW) == report("plan")


def receipt(agent, session, kind, at=UTC, **details):
    scope = dict(project_path=str(Path.home()), agent=agent, session_id=session)
    supervisor_health.record(scope, kind, dict(timestamp=at, **details))


def test_installed_parts_and_receipts_survive_both_modes_without_reinstallation(home):
    config = Config()
    for install in (setup.install_claude_hooks, setup.install_codex_mcp,
                    setup.install_codex_hooks, setup.install_cursor_mcp,
                    setup.install_cursor_hooks, setup.install_antigravity_mcp,
                    setup.install_antigravity_hooks, setup.install_muse_mcp,
                    setup.install_grok_mcp, setup.install_grok_hooks):
        install(config)
    receipt("codex", "live", "use", tool="search", outcome="success")
    installed = {(name, part): PRESENT for name in ("codex", "cursor", "antigravity", "grok")
                 for part in ("mcp", "hooks")}
    installed.update({("claude", "hooks"): PRESENT, ("claude", "mcp"): EMPTY,
                      ("muse", "mcp"): PRESENT})
    data = compare(installed)
    registry(data, "present", False)
    assert data["summary"] == {"harnesses": 6, "attached": 5, "used": 1}


@pytest.mark.parametrize("key", ["kindex@kindex", "kindex-modern@skills-dir"])
def test_enabled_plugin_covers_both_parts_even_with_invalid_home_file(home, key):
    main, settings = paths(Config())["claude"][0]
    put(main, b"\xff")
    put(settings, {"enabledPlugins": {key: True}})
    compare({("claude", part): ("present", "plugin") for part in ("mcp", "hooks")})


def test_disabled_plugin_is_insufficient_and_file_rules_win_when_enabled(home):
    config = Config()
    main, settings = paths(config)["claude"][0]
    put(settings, {"enabledPlugins": {"kindex@kindex": False}})
    compare({("claude", "mcp"): EMPTY, ("claude", "hooks"): EMPTY})
    setup.install_claude_hooks(config)
    put(main, {"mcpServers": {"kindex": None}})
    content = json.loads(settings.read_text())
    content["enabledPlugins"] = {"kindex@kindex": True}
    put(settings, content)
    compare({("claude", "mcp"): PRESENT, ("claude", "hooks"): PRESENT})


@pytest.mark.parametrize("index,other,expected", [
    (0, None, "partial"), (1, {}, "partial"), (1, "{", "unreadable"),
])
def test_antigravity_only_repairs_missing_entry_and_skips_parse_failure(home, index, other, expected):
    config = Config()
    setup.install_antigravity_mcp(config)
    target = paths(config)["antigravity"][0][index]
    if other is None:
        target.unlink()
    else:
        put(target, other)
    compare({("antigravity", "mcp"): BAD if expected == "unreadable"
             else ("partial", "", str(target))})


def test_legacy_and_unreadable_files_are_skipped_while_bad_entry_shapes_are_repairable(home):
    p = paths(Config())
    put(p["muse"][0][0], {"mcp_servers": False, "mcpServers": {"kindex": {}}})
    put(p["cursor"][0][0], {"mcpServers": ["kindex"]})
    put(p["cursor"][1][0], {"hooks": ["sessionStart"]})
    put(p["claude"][1][0], [])
    put(p["codex"][0][0], b"\xff")
    put(p["codex"][1][0], b"\xff")
    put(p["codex"][2][0], b"\xff")
    put(p["antigravity"][0][0], {})
    compare({
        ("muse", "mcp"): ("absent", "legacy-key"), ("muse", "instructions"): BAD,
        # R6a, R6b: a non-object container is wrong-shape, no longer repairable.
        ("cursor", "mcp"): WRONG, ("cursor", "hooks"): WRONG,
        ("claude", "mcp"): BAD, ("claude", "hooks"): BAD,
        ("codex", "mcp"): BAD, ("codex", "hooks"): BAD, ("codex", "instructions"): BAD,
        ("antigravity", "mcp"): EMPTY,
    })


@pytest.mark.parametrize("command,covered", [
    ("kin prime", True), ("/opt/bin/kin prime --for hook", True),
    ('"/a path/kin" prime', True), ("python -m kindex.cli prime", True),
    ("echo kin then prime", False), ("pumpkin prime", False), ("kin prime-extra", False),
])
def test_command_boundaries_and_direct_event_keys_control_hook_gaps(home, command, covered):
    config = Config()
    setup.install_codex_mcp(config)
    put(paths(config)["codex"][1][0], {"hooks": {
        "SessionStart": [{"extra": [{"command": command}]}],
        "UserPromptSubmit": {"command": "kin attention-hook"},
        "PostToolUse": {"description": "kin attention-hook", "command": "kin prime"},
        "nested": {"PostToolUse": {"command": "kin attention-hook"}},
    }})
    missing = ["PostToolUse"] if covered else ["PostToolUse", "SessionStart"]
    compare({("codex", "mcp"): PRESENT, ("codex", "hooks"): ("partial", "", *missing)})


def test_missing_events_are_specific_to_each_adapter_and_root(home):
    p = paths(Config())
    put(p["claude"][1][0], {"hooks": {"Stop": {"command": "kin compact-hook"}}})
    put(p["cursor"][1][0], {"hooks": {"stop": {"command": "kin supervisor-hook"}}})
    put(p["antigravity"][1][0], {
        "hooks": {"Stop": {"command": "kin agent-stop-hook"}},
        "kindex": {"PreInvocation": {"command": "kin agent-prime-hook"}},
    })
    compare({
        ("claude", "mcp"): EMPTY,
        ("claude", "hooks"): ("partial", "", "SessionStart", "PreCompact",
                              "UserPromptSubmit", "PreToolUse"),
        # R6c: Cursor's `stop` event is an object, not an array, and the file is
        # not fully covered, so it is wrong-shape rather than partial.
        ("cursor", "hooks"): WRONG,
        ("antigravity", "hooks"): ("partial", "", "PreToolUse", "Stop"),
    })


@pytest.mark.parametrize("source,marker", [
    ("claude", "## Kindex memory"), ("codex", "Kindex (REQUIRED"),
    ("codex", "kindex MCP tools"),
])
def test_either_shared_marker_beats_unreadable_peer_and_cursor_needs_only_rule_file(
    home, source, marker,
):
    p = paths(Config())
    peer = "codex" if source == "claude" else "claude"
    put(p[source][2][0], f"prefix {marker} suffix")
    put(p[peer][2][0], b"\xff")
    put(p["cursor"][2][0], "project rules")
    put(p["antigravity"][2][0], "## Kindex memory")
    compare({(source, "instructions"): PRESENT, (peer, "instructions"): BAD,
             ("muse", "instructions"): SHARED, ("cursor", "instructions"): PRESENT,
             ("antigravity", "instructions"): PRESENT})


def test_config_redirects_detection_and_planned_writes_and_codex_requires_whole_line(home):
    config = Config(codex_dir=str(home / "alternate"))
    file = home / "custom.yaml"
    put(file, {"codex_dir": config.codex_dir})
    setup.install_codex_hooks(config)
    put(config.codex_path / "AGENTS.md", "unrelated")
    toml = paths(config)["codex"][0][0]
    put(toml, "# [mcp_servers.kindex]")
    # R7: the text is there but no line equals it, so the installer would skip it.
    facts = {("codex", "mcp"): SKIPS, ("codex", "hooks"): PRESENT,
             ("codex", "instructions"): EMPTY, ("muse", "instructions"): EMPTY}
    compare(facts, "--config", str(file), config=config)
    put(toml, "  [mcp_servers.kindex]  \n")
    facts["codex", "mcp"] = PRESENT
    compare(facts, "--config", str(file), config=config)


@pytest.mark.parametrize("damage", ["bytes", "only_scopes", "only_events"])
def test_invalid_registry_or_either_missing_table_cannot_prove_idle(home, damage):
    root = supervisor_health.health_dir()
    # Monitoring settings are independent of the database's readability.
    invalid = damage == "bytes"
    put(root / ("config" + ".json"), {"enabled": "invalid" if invalid else True})
    db = root / "health.sqlite3"
    if damage == "bytes":
        put(db, b"not a database")
    else:
        receipt("cursor", "sample", "hook")
        with closing(sqlite3.connect(db)) as conn:
            conn.execute("DROP TABLE events" if damage == "only_scopes" else "DROP TABLE scopes")
    registry(report(), "unreadable", None if invalid else True)


def test_window_counts_only_attributable_use_and_distinct_counted_sessions(home):
    put(supervisor_health.health_dir() / ("config" + ".json"), {"enabled": True})
    start = "2026-12-27T10:00:00Z"
    middle = "2026-12-28T09:00:00Z"
    receipt("claude", "old", "use", "2026-12-27T09:59:59Z", outcome="success", tool="ask")
    receipt("claude", "future", "hook", "2026-12-28T10:00:01Z")
    receipt("claude", "lower", "use", start, outcome="observed", tool="status")
    receipt("claude", "upper", "use", outcome="success", tool="add")
    receipt("cursor", "same", "hook", start, outcome="failed")
    receipt("cursor", "same", "hook")
    receipt("antigravity", "failed", "use", outcome="failed", tool="search")
    receipt("antigravity", "auto", "use", outcome="success", initiator="automatic", tool="add")
    receipt("antigravity", "other", "activity", outcome="success", tool="search")
    receipt("muse", "unnamed", "use", outcome="success", tool="ask")
    receipt("grok-build", "build", "use", outcome="success", tool="search")
    receipt("unknown", "unnamed", "hook")
    receipt("unknown", "another", "hook")
    receipt("unknown", "ignored", "use", outcome="failed")
    # Three tags + five searches + six captures. A later hook isn't last use.
    for tool in ("tag_start", "tag_resume", "tag_update", "search", "context",
                 "ask", "show", "list_nodes", "add", "learn", "edit", "link",
                 "supersede", "task_add"):
        receipt("codex", "work", "use", middle, outcome="observed", initiator="agent", tool=tool)
    receipt("codex", "work", "hook")
    receipt("codex", "extra", "hook")
    receipt("codex", "ignored", "use", outcome="failed", tool="search")
    data = report("check", "--days", "1")
    registry(data, "present", True)
    assert data["window_days"] == 1
    assert data["summary"] == {"harnesses": 6, "attached": 0, "used": 3}
    assert data["unattributed"] == {"sessions": 2, "tool_calls": 1}
    assert {r["harness"]: r["use"] for r in data["harnesses"]} == {
        "claude": use("used", sessions=2, calls=2, captures=1, last=UTC),
        "codex": use("used", sessions=2, hooks=2, calls=14, tags=3, searches=5,
                     captures=6, last="2026-12-28T09:00:00+00:00"),
        "cursor": use("hooks-only", sessions=1, hooks=2),
        "antigravity": use("idle"),
        "muse": use(why="not-attributed"),
        "grok": use("used", sessions=1, calls=1, searches=1, last=UTC),
    }
    # Moving the lower edge includes the old call but never the future hook.
    wide = report("check", "--days", "30")
    assert wide["window_days"] == 30
    assert wide["harnesses"][0]["use"] == use("used", sessions=3, calls=3, searches=1,
                                             captures=1, last=UTC)


@pytest.mark.parametrize("args", [
    (), ("--check", "--plan"), ("--check", "--days", "0"), ("--check", "--days", "31"),
    ("--check", "--days", "1.5"), ("--plan", "--days", "0"), ("--plan", "--days", "31"),
    ("--plan", "--days", "two"), ("--check", "--now", "yesterday"),
    ("--plan", "--now", "yesterday"), ("--check", "--config", "missing.yaml"),
    ("--check", "--profile", "missing"),
])
def test_usage_refusal_does_not_confuse_unknown_command_with_validation(home, args):
    if "--config" in args or "--profile" in args:
        file = home / "profiles.yaml"
        put(file, {"profiles": {"local": {"data_dir": str(home / "data")}}})
        report("check", "--config", str(file), "--profile", "local")
        if "--profile" in args:
            args = (*args, "--config", str(file))
    else:
        report("plan" if "--plan" in args else "check", "--days", "1")
    result = run(*args)
    assert result.returncode == 2
    assert result.stdout == ""
    assert result.stderr.strip()
    if "--config" in args or "--profile" in args:
        assert result.stderr.startswith("Error:")
