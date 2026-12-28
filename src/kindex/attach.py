"""`kin attach`: is Kindex on every harness, and is it used.

One read-only report (`--check`) and one plan (`--plan`). Nothing is attached and
nothing is enforced. The five harnesses, their files, hook events and installer
commands are stated once in ``HARNESSES``; the report judges each part from that
table and the plan is made from the same judged parts.

The settings files read here hold other people's tokens and commands. Output
carries paths, states, event names, counts and times only; no file content, no
command string and no error message is ever copied into it.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import stat
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, NamedTuple, Optional

from pydantic import BaseModel, ConfigDict

SCHEMA = "kindex-attach/1"
MIN_DAYS, MAX_DAYS, DEFAULT_DAYS = 1, 30, 7
REGISTRY_FILE = "health.sqlite3"
# Same bounds as supervisor_health_activity._codex_index: a locked or huge
# registry must not hang the command.
_REGISTRY_TIMEOUT = 1
_REGISTRY_DEADLINE = 2.0

_JSON = ".json"
_TOML = ".toml"
_LEGACY_MCP_KEY = "mcp_servers"
_PLUGINS = ("kindex@kindex", "kindex-modern@skills-dir")

PartName = Literal["mcp", "hooks", "instructions"]
PART_NAMES: tuple[PartName, ...] = ("mcp", "hooks", "instructions")

SESSION_TAG_TOOLS = frozenset({"tag_start", "tag_resume", "tag_update"})
SEARCH_TOOLS = frozenset({"search", "context", "ask", "show", "list_nodes"})
CAPTURE_TOOLS = frozenset({"add", "learn", "edit", "link", "supersede", "task_add"})

LIMITS = [
    "A file on disk does not prove the harness loaded it; Codex runs a new hook only after it is trusted.",
    "Only user-level files are read, not a repository's own.",
    "The use registry is opt-in, and a tool call with no named client is unattributed.",
    "Muse use cannot be attributed: the registry stores it as unknown.",
]


# ---------------------------------------------------------------------------
# Report shapes
# ---------------------------------------------------------------------------

class Part(BaseModel):
    state: Literal["present", "partial", "absent", "unreadable", "unsupported"]
    why: str
    paths: list[str]
    missing: list[str]


class Use(BaseModel):
    state: Literal["used", "hooks-only", "idle", "no-evidence"]
    why: str
    sessions: int
    hook_events: int
    tool_calls: int
    session_tags: int
    searches: int
    captures: int
    last_use_at: Optional[str]


class HarnessReport(BaseModel):
    harness: str
    attached: bool
    mcp: Part
    hooks: Part
    instructions: Part
    use: Use


class Registry(BaseModel):
    path: str
    state: Literal["present", "absent", "unreadable"]
    monitoring_enabled: Optional[bool]


class Unattributed(BaseModel):
    sessions: int
    tool_calls: int


class Summary(BaseModel):
    harnesses: int
    attached: int
    used: int


class CheckReport(BaseModel):
    schema_: str = SCHEMA
    mode: Literal["check"] = "check"
    at: str
    window_days: int
    registry: Registry
    harnesses: list[HarnessReport]
    unattributed: Unattributed
    summary: Summary
    limits: list[str]

    def to_json(self) -> dict:
        data = self.model_dump()
        return {"schema": data.pop("schema_"), **data}


class Step(BaseModel):
    harness: str
    part: PartName
    command: list[str]
    writes: list[str]


class NotPlanned(BaseModel):
    harness: str
    part: str
    why: str


class PlanReport(BaseModel):
    schema_: str = SCHEMA
    mode: Literal["plan"] = "plan"
    at: str
    steps: list[Step]
    not_planned: list[NotPlanned]
    limits: list[str]

    def to_json(self) -> dict:
        data = self.model_dump()
        return {"schema": data.pop("schema_"), **data}


# ---------------------------------------------------------------------------
# The harness table: stated once, as data
# ---------------------------------------------------------------------------

class PartSpec(BaseModel):
    """How one part is found and judged.

    ``paths`` are (directory key, file) pairs, in report order. The rule is
    applied to the first ``rule_paths`` of them (all, by default); the rest are
    only read. A plan writes the first ``write_paths`` (all, by default).
    """
    model_config = ConfigDict(frozen=True)

    kind: Literal["json-entry", "toml-entry", "hooks", "text", "exists", "none"]
    paths: tuple[tuple[str, str], ...] = ()
    rule_paths: Optional[int] = None
    write_paths: Optional[int] = None
    any_path: bool = False          # one path satisfying the rule is enough
    why_present: str = ""
    plugin: bool = False            # the plugin rule can also satisfy it; the settings file must be the last path
    legacy_key: str = ""            # a top-level key that voids the part
    root: str = ""                  # hooks: root key
    events: tuple[tuple[str, str], ...] = ()   # hooks: (event, kin subcommand)
    command: tuple[str, ...] = ()   # the existing installer; empty: no step


class HarnessSpec(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    mcp: PartSpec
    hooks: PartSpec
    instructions: PartSpec

    def part(self, name: PartName) -> PartSpec:
        return getattr(self, name)


HARNESSES: tuple[HarnessSpec, ...] = (
    HarnessSpec(
        name="claude",
        mcp=PartSpec(
            kind="json-entry", plugin=True, rule_paths=1, write_paths=1,
            paths=(("home", "." + "claude" + _JSON), ("claude", "settings" + _JSON)),
            command=("claude", "mcp", "add", "--scope", "user", "--transport", "stdio",
                     "kindex", "--", "kin-mcp")),
        hooks=PartSpec(
            kind="hooks", plugin=True, paths=(("claude", "settings" + _JSON),), root="hooks",
            events=(("SessionStart", "prime"), ("PreCompact", "compact-hook"),
                    ("UserPromptSubmit", "prompt-check"), ("PreToolUse", "attention-hook"),
                    ("Stop", "compact-hook")),
            command=("kin", "setup-hooks")),
        instructions=PartSpec(
            kind="text", paths=(("home_claude", "CLAUDE.md"),),
            command=("kin", "setup-claude-md", "--install"))),
    HarnessSpec(
        name="codex",
        mcp=PartSpec(
            kind="toml-entry", paths=(("codex", "config" + _TOML),),
            command=("kin", "setup-codex-mcp")),
        hooks=PartSpec(
            kind="hooks", paths=(("codex", "hooks" + _JSON),), root="hooks",
            events=(("SessionStart", "prime"), ("UserPromptSubmit", "attention-hook"),
                    ("PostToolUse", "attention-hook")),
            command=("kin", "setup-codex-hooks")),
        instructions=PartSpec(
            kind="text", paths=(("codex", "AGENTS.md"),),
            command=("kin", "setup-agents-md", "--install", "--global"))),
    HarnessSpec(
        name="cursor",
        mcp=PartSpec(
            kind="json-entry", paths=(("cursor", "mcp" + _JSON),),
            command=("kin", "setup-cursor-mcp")),
        hooks=PartSpec(
            kind="hooks", paths=(("cursor", "hooks" + _JSON),), root="hooks",
            events=tuple((event, "supervisor-hook") for event in (
                "sessionStart", "beforeSubmitPrompt", "postToolUse",
                "afterMCPExecution", "afterAgentResponse", "stop")),
            command=("kin", "setup-cursor-hooks")),
        instructions=PartSpec(
            kind="exists", paths=(("cursor", "rules/kindex.mdc"),),
            command=("kin", "setup-cursor-rules", "--install"))),
    HarnessSpec(
        name="antigravity",
        mcp=PartSpec(
            kind="json-entry",
            paths=(("antigravity", "mcp_config" + _JSON), ("antigravity_cli", "mcp_config" + _JSON)),
            command=("kin", "setup-antigravity-mcp")),
        hooks=PartSpec(
            kind="hooks", paths=(("antigravity", "hooks" + _JSON),), root="kindex",
            events=(("PreInvocation", "agent-prime-hook"), ("PreToolUse", "attention-hook"),
                    ("Stop", "agent-stop-hook")),
            command=("kin", "setup-antigravity-hooks")),
        instructions=PartSpec(
            kind="text", paths=(("gemini", "GEMINI.md"),),
            command=("kin", "setup-antigravity-md", "--install"))),
    HarnessSpec(
        name="muse",
        mcp=PartSpec(
            kind="json-entry", paths=(("muse", "settings" + _JSON),), legacy_key=_LEGACY_MCP_KEY,
            command=("kin", "setup-muse-mcp")),
        hooks=PartSpec(kind="none"),
        instructions=PartSpec(
            kind="text", any_path=True, why_present="shared-rules", write_paths=1,
            paths=(("codex", "AGENTS.md"), ("home_claude", "CLAUDE.md")),
            command=("kin", "setup-agents-md", "--install", "--global"))),
)

HARNESS_NAMES = tuple(spec.name for spec in HARNESSES)
# Registry agent that holds Muse, and every tool call with no named client.
UNATTRIBUTED_AGENT = "unknown"


class Dirs(BaseModel):
    """The directories the paths are built from."""
    model_config = ConfigDict(frozen=True)

    home: Path
    home_claude: Path
    claude: Path
    codex: Path
    cursor: Path
    antigravity: Path
    antigravity_cli: Path
    gemini: Path
    muse: Path

    @classmethod
    def from_config(cls, cfg, home: Path) -> "Dirs":
        home = Path(home).resolve()
        return cls(home=home, home_claude=home / ".claude", claude=cfg.claude_path,
                   codex=cfg.codex_path, cursor=cfg.cursor_path,
                   antigravity=cfg.antigravity_path, antigravity_cli=cfg.antigravity_cli_path,
                   gemini=cfg.gemini_path, muse=cfg.muse_path)

    def path(self, ref: tuple[str, str]) -> Path:
        return getattr(self, ref[0]) / ref[1]


# ---------------------------------------------------------------------------
# Reading files: every failure is a state, never an exception
# ---------------------------------------------------------------------------

class _Loaded(NamedTuple):
    status: Literal["missing", "unreadable", "ok"]
    value: object = None   # dict (JSON), str (text), None (existence only)


_UNREADABLE = _Loaded("unreadable")


def _regular_file(path: Path) -> Literal["missing", "unreadable", "ok"]:
    try:
        info = os.stat(path)
    except (FileNotFoundError, NotADirectoryError):
        return "missing"
    except OSError:
        return "unreadable"
    return "ok" if stat.S_ISREG(info.st_mode) else "unreadable"


def _read_text(path: Path) -> _Loaded:
    found = _regular_file(path)
    if found != "ok":
        return _Loaded(found)
    try:
        raw = path.read_bytes()
    except OSError:
        return _UNREADABLE
    try:
        return _Loaded("ok", raw.decode("utf-8"))
    except UnicodeDecodeError:
        return _UNREADABLE


def _read_json_object(path: Path) -> _Loaded:
    text = _read_text(path)
    if text.status != "ok":
        return text
    try:
        data = json.loads(text.value)
    except (ValueError, RecursionError):
        return _UNREADABLE
    return _Loaded("ok", data) if isinstance(data, dict) else _UNREADABLE


def _load(kind: str, path: Path) -> _Loaded:
    if kind in ("json-entry", "hooks"):
        return _read_json_object(path)
    if kind == "exists":
        return _Loaded(_regular_file(path))
    return _read_text(path)


# ---------------------------------------------------------------------------
# Judging a part
# ---------------------------------------------------------------------------

def _command_pattern(subcommand: str) -> re.Pattern:
    return re.compile(r"(?:(?:^|[\s/'\"])kin|kindex\.cli)['\"]*\s+" + re.escape(subcommand) + r"(?:[\s'\"]|$)")


def _runs(node: object, pattern: re.Pattern) -> bool:
    """Any string stored under a key named ``command`` anywhere beneath ``node``."""
    pending = [node]
    while pending:
        current = pending.pop()
        if isinstance(current, dict):
            for key, value in current.items():
                if key == "command" and isinstance(value, str) and pattern.search(value):
                    return True
                if isinstance(value, (dict, list)):
                    pending.append(value)
        elif isinstance(current, list):
            pending.extend(item for item in current if isinstance(item, (dict, list)))
    return False


def _covered_events(spec: PartSpec, data: dict) -> list[str]:
    root = data.get(spec.root)
    if not isinstance(root, dict):
        return []
    return [event for event, subcommand in spec.events
            if event in root and _runs(root[event], _command_pattern(subcommand))]


def _has_entry(spec: PartSpec, loaded: _Loaded, markers: tuple[str, ...]) -> bool:
    if loaded.status != "ok":
        return False
    if spec.kind == "json-entry":
        servers = loaded.value.get("mcpServers")
        return isinstance(servers, dict) and "kindex" in servers
    if spec.kind == "toml-entry":
        return any(line.strip() == "[mcp_servers.kindex]" for line in loaded.value.splitlines())
    if spec.kind == "text":
        return any(marker in loaded.value for marker in markers)
    return True   # "exists"


def _plugin_enabled(loaded: _Loaded) -> bool:
    if loaded.status != "ok":
        return False
    plugins = loaded.value.get("enabledPlugins")
    return isinstance(plugins, dict) and any(plugins.get(name) is True for name in _PLUGINS)


def judge(spec: PartSpec, dirs: Dirs, markers: tuple[str, ...]) -> Part:
    """Work a part out: present, then unreadable, then partial, then absent."""
    if spec.kind == "none":
        return Part(state="unsupported", why="no-native-hooks", paths=[], missing=[])
    paths = [dirs.path(ref) for ref in spec.paths]
    shown = [str(path) for path in paths]
    loaded = [_load(spec.kind, path) for path in paths]
    ruled = spec.rule_paths if spec.rule_paths is not None else len(paths)

    def part(state: str, why: str = "", missing: Optional[list[str]] = None) -> Part:
        return Part(state=state, why=why, paths=shown, missing=missing or [])

    if spec.legacy_key and any(item.status == "ok" and spec.legacy_key in item.value for item in loaded):
        return part("absent", "legacy-key")

    if spec.kind == "hooks":
        covered = _covered_events(spec, loaded[0].value) if loaded[0].status == "ok" else []
        satisfied = len(covered) == len(spec.events)
        some = bool(covered)
        missing = [event for event, _ in spec.events if event not in covered]
    else:
        have = [_has_entry(spec, item, markers) for item in loaded[:ruled]]
        satisfied = any(have) if spec.any_path else all(have)
        some = any(have)
        missing = [shown[index] for index, flag in enumerate(have) if not flag]

    if satisfied:
        return part("present", spec.why_present)
    if spec.plugin and _plugin_enabled(loaded[-1]):
        return part("present", "plugin")
    if any(item.status == "unreadable" for item in loaded):
        return part("unreadable", "not-parsed")
    if some:
        return part("partial", "", missing)
    if all(item.status == "missing" for item in loaded):
        return part("absent", "no-file")
    return part("absent", "no-entry")


# ---------------------------------------------------------------------------
# The registry: opened read-only, only if it exists, only for the window
# ---------------------------------------------------------------------------

class _Event(NamedTuple):
    agent: str
    session_id: object
    kind: str
    at: float
    details: object   # raw text of ``details`` for use events, else None


_EVENT_QUERY = (
    "SELECT s.agent, s.session_id, e.kind, e.at, CASE WHEN e.kind='use' THEN e.details END "
    "FROM events e JOIN scopes s ON s.id = e.scope_id "
    "WHERE e.at >= ? AND e.at <= ? AND e.kind IN ('hook','use') AND s.agent IN ({marks})")


def _read_events(path: Path, low: float, high: float) -> Optional[list[_Event]]:
    """The window's hook and use events, or None when the file is not a registry."""
    agents = (*HARNESS_NAMES, UNATTRIBUTED_AGENT)
    query = _EVENT_QUERY.format(marks=",".join("?" * len(agents)))
    try:
        connection = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=_REGISTRY_TIMEOUT)
    except sqlite3.Error:
        return None
    deadline = time.monotonic() + _REGISTRY_DEADLINE
    connection.set_progress_handler(lambda: int(time.monotonic() > deadline), 1000)
    try:
        rows = connection.execute(query, (low, high, *agents)).fetchall()
    except sqlite3.Error:
        return None
    finally:
        connection.close()
    return [_Event(*row) for row in rows
            if isinstance(row[3], (int, float)) and not isinstance(row[3], bool)]


def _use_details(raw: object) -> dict:
    try:
        details = json.loads(raw)
    except (ValueError, TypeError, RecursionError):
        return {}
    return details if isinstance(details, dict) else {}


def _iso(value: float) -> str:
    from .supervisor_health import _iso as iso
    return iso(value)


def _tally(events: list[_Event]) -> Use:
    hooks = [event for event in events if event.kind == "hook"]
    uses = []
    for event in events:
        if event.kind != "use":
            continue
        details = _use_details(event.details)
        # The rule in supervisor_health._summarize.
        if details.get("outcome") in ("success", "observed") and details.get("initiator", "agent") == "agent":
            tool = details.get("tool")
            uses.append((event, tool if isinstance(tool, str) else None))
    sessions = {event.session_id for event in hooks} | {event.session_id for event, _ in uses}
    tools = [tool for _, tool in uses]
    state = "used" if uses else "hooks-only" if hooks else "idle"
    return Use(state=state, why="", sessions=len(sessions), hook_events=len(hooks), tool_calls=len(uses),
               session_tags=sum(tool in SESSION_TAG_TOOLS for tool in tools),
               searches=sum(tool in SEARCH_TOOLS for tool in tools),
               captures=sum(tool in CAPTURE_TOOLS for tool in tools),
               last_use_at=_iso(max(event.at for event, _ in uses)) if uses else None)


def _no_evidence(why: str) -> Use:
    return Use(state="no-evidence", why=why, sessions=0, hook_events=0, tool_calls=0,
               session_tags=0, searches=0, captures=0, last_use_at=None)


# ---------------------------------------------------------------------------
# The two outputs
# ---------------------------------------------------------------------------

def _monitoring_enabled() -> Optional[bool]:
    from .supervisor_health import settings
    try:
        return settings()["enabled"]
    except (OSError, ValueError, RecursionError):
        return None


def _judge_harness(spec: HarnessSpec, dirs: Dirs, markers: tuple[str, ...]) -> dict[str, Part]:
    return {name: judge(spec.part(name), dirs, markers) for name in PART_NAMES}


def check(cfg, home: Path, registry_dir: Path, now: float, days: int, markers: tuple[str, ...]) -> CheckReport:
    """The report. ``now`` is seconds since 1970; the registry is read, never written.

    ``markers`` are the instruction-block markers, owned by ``cli._KINDEX_BLOCK_MARKERS``.
    """
    dirs = Dirs.from_config(cfg, home)
    registry_path = Path(registry_dir).resolve() / REGISTRY_FILE
    presence = _regular_file(registry_path)
    events = None
    if presence == "ok":
        events = _read_events(registry_path, now - days * 86400, now)
    registry_state = "absent" if presence == "missing" else "present" if events is not None else "unreadable"
    registry = Registry(path=str(registry_path), state=registry_state, monitoring_enabled=_monitoring_enabled())

    def of(agent: str) -> list[_Event]:
        return [event for event in events or [] if event.agent == agent]

    why = "registry-absent" if registry_state == "absent" else "registry-unreadable"
    harnesses = []
    for spec in HARNESSES:
        parts = _judge_harness(spec, dirs, markers)
        if spec.name == "muse":
            use = _no_evidence("not-attributed")   # whatever the registry holds
        elif events is None:
            use = _no_evidence(why)
        else:
            use = _tally(of(spec.name))
        attached = parts["mcp"].state == "present" and parts["hooks"].state in ("present", "unsupported")
        harnesses.append(HarnessReport(harness=spec.name, attached=attached, use=use, **parts))
    unknown = _tally(of(UNATTRIBUTED_AGENT)) if events is not None else None
    return CheckReport(
        at=_iso(now), window_days=days, registry=registry, harnesses=harnesses,
        unattributed=Unattributed(sessions=unknown.sessions if unknown else 0,
                                  tool_calls=unknown.tool_calls if unknown else 0),
        summary=Summary(harnesses=len(harnesses), attached=sum(h.attached for h in harnesses),
                        used=sum(h.use.state == "used" for h in harnesses)),
        limits=list(LIMITS))


def _writes(spec: PartSpec, part: Part) -> list[str]:
    """The files that lack the entry."""
    if part.state == "partial" and spec.kind != "hooks":
        return list(part.missing)
    count = spec.write_paths if spec.write_paths is not None else len(part.paths)
    return part.paths[:count]


def plan(cfg, home: Path, now: float, markers: tuple[str, ...]) -> PlanReport:
    """The plan, from the parts the report judges. It runs nothing."""
    dirs = Dirs.from_config(cfg, home)
    steps: list[Step] = []
    not_planned: list[NotPlanned] = []
    for spec in HARNESSES:
        for name, part in _judge_harness(spec, dirs, markers).items():
            part_spec = spec.part(name)
            needs_step = part.state == "partial" or (part.state == "absent" and part.why in ("no-file", "no-entry"))
            if needs_step and part_spec.command:
                steps.append(Step(harness=spec.name, part=name, command=list(part_spec.command),
                                  writes=_writes(part_spec, part)))
            elif part.state in ("unreadable", "unsupported") or (part.state == "absent" and part.why == "legacy-key"):
                not_planned.append(NotPlanned(harness=spec.name, part=name, why=part.why))
    return PlanReport(at=_iso(now), steps=steps, not_planned=not_planned, limits=list(LIMITS))


# ---------------------------------------------------------------------------
# Command-line values
# ---------------------------------------------------------------------------

_NOW_FORM = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:Z|[+-]\d{2}:\d{2})?")


def parse_days(text: str) -> int:
    """An integer from 1 to 30; raises ValueError otherwise."""
    try:
        days = int(text)
    except ValueError:
        raise ValueError("must be an integer from %d to %d" % (MIN_DAYS, MAX_DAYS)) from None
    if not MIN_DAYS <= days <= MAX_DAYS:
        raise ValueError("must be an integer from %d to %d" % (MIN_DAYS, MAX_DAYS))
    return days


def parse_now(text: str) -> float:
    """RFC 3339 ``YYYY-MM-DDTHH:MM:SS`` with ``Z``, an offset, or nothing (UTC)."""
    problem = "must be a time such as 2026-12-28T10:00:00Z"
    if not _NOW_FORM.fullmatch(text):
        raise ValueError(problem)
    try:
        # Python 3.10's fromisoformat does not take Z.
        parsed = datetime.fromisoformat(text[:-1] + "+00:00" if text.endswith("Z") else text)
    except ValueError:
        raise ValueError(problem) from None
    return parsed.replace(tzinfo=parsed.tzinfo or timezone.utc).timestamp()
