"""`kin attach`: is Kindex on every harness, and is it used.

One read-only report (`--check`) and one plan (`--plan`). Nothing is attached and
nothing is enforced. The six harnesses, their files, hook events and installer
commands are stated once in ``HARNESSES``; the report judges each part from that
table and the plan is made from the same judged parts.

The settings files read here hold other people's tokens and commands. Output
carries paths, states, event names, counts and times only; no file content, no
command string and no error message is ever copied into it.
"""
from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import shlex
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


class ThroughLink(BaseModel):
    path: str
    resolves_to: str


class Step(BaseModel):
    harness: str
    part: PartName
    command: list[str]
    writes: list[str]
    also_writes: list[str]
    through_links: Optional[list[ThroughLink]] = None   # only for a step that writes through a link


class NotPlanned(BaseModel):
    harness: str
    part: str
    why: str
    # not-writable: the file or directory that cannot be written; link-loop: the looping directory;
    # config-link-loop: the leading part of the user config file's name that cannot be followed
    path: Optional[str] = None


class PlanReport(BaseModel):
    schema_: str = SCHEMA
    mode: Literal["plan"] = "plan"
    at: str
    steps: list[Step]
    not_planned: list[NotPlanned]
    limits: list[str]

    def to_json(self) -> dict:
        # A key that does not apply is absent, not null.
        data = self.model_dump(exclude_none=True)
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
    events: tuple[tuple[str, str] | tuple[str, str, str], ...] = ()  # event, required subcommands
    strict_hooks: bool = False      # version 1 and event arrays
    inspect_events: Literal["all", "required", "none"] = "none"
    command_handlers_only: bool = False  # skip non-array hooks and handlers without type "command"
    record_file: str = ""           # installer record plus backup of an existing target
    refuse_links: bool = False
    record_commands: bool = False   # require a JSON object with optional string commands
    swaps: bool = False             # the installer makes a new file beside the old one and swaps them
    replaces_dangling_link: bool = False  # the installer removes a link that points to nothing
    reads_user_config: bool = False  # the installer loads the user configuration, unless given --config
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
            inspect_events="all", command_handlers_only=True,
            refuse_links=True, record_commands=True, swaps=True,
            events=(("SessionStart", "prime"), ("PreCompact", "compact-hook"),
                    ("UserPromptSubmit", "prompt-check"), ("PreToolUse", "attention-hook"),
                    ("Stop", "compact-hook")),
            record_file="kindex-adapter" + _JSON, command=("kin", "setup-hooks"), reads_user_config=True),
        instructions=PartSpec(
            kind="text", paths=(("home_claude", "CLAUDE.md"),),
            command=("kin", "setup-claude-md", "--install"))),
    HarnessSpec(
        name="codex",
        mcp=PartSpec(
            kind="toml-entry", paths=(("codex", "config" + _TOML),),
            command=("kin", "setup-codex-mcp"), reads_user_config=True),
        hooks=PartSpec(
            kind="hooks", paths=(("codex", "hooks" + _JSON),), root="hooks",
            inspect_events="required",
            events=(("SessionStart", "prime"), ("UserPromptSubmit", "attention-hook"),
                    ("PostToolUse", "attention-hook")),
            record_file="kindex-hooks" + _JSON, command=("kin", "setup-codex-hooks"), reads_user_config=True),
        instructions=PartSpec(
            kind="text", paths=(("codex", "AGENTS.md"),),
            command=("kin", "setup-agents-md", "--install", "--global"), reads_user_config=True)),
    HarnessSpec(
        name="cursor",
        mcp=PartSpec(
            kind="json-entry", paths=(("cursor", "mcp" + _JSON),),
            command=("kin", "setup-cursor-mcp"), reads_user_config=True),
        hooks=PartSpec(
            kind="hooks", paths=(("cursor", "hooks" + _JSON),), root="hooks",
            strict_hooks=True,
            events=(("sessionStart", "supervisor-hook", "prime"),
                    ("beforeSubmitPrompt", "supervisor-hook"), ("postToolUse", "supervisor-hook"),
                    ("afterMCPExecution", "supervisor-hook"), ("afterAgentResponse", "supervisor-hook"),
                    ("stop", "supervisor-hook")),
            command=("kin", "setup-cursor-hooks"), reads_user_config=True),
        instructions=PartSpec(
            kind="exists", paths=(("cursor", "rules/kindex.mdc"),),
            command=("kin", "setup-cursor-rules", "--install"), reads_user_config=True)),
    HarnessSpec(
        name="antigravity",
        mcp=PartSpec(
            kind="json-entry",
            paths=(("antigravity", "mcp_config" + _JSON), ("antigravity_cli", "mcp_config" + _JSON)),
            replaces_dangling_link=True, command=("kin", "setup-antigravity-mcp"), reads_user_config=True),
        hooks=PartSpec(
            kind="hooks", paths=(("antigravity", "hooks" + _JSON),), root="kindex",
            events=(("PreInvocation", "agent-prime-hook"), ("PreToolUse", "attention-hook"),
                    ("Stop", "agent-stop-hook")),
            command=("kin", "setup-antigravity-hooks"), reads_user_config=True),
        instructions=PartSpec(
            kind="text", paths=(("gemini", "GEMINI.md"),),
            command=("kin", "setup-antigravity-md", "--install"), reads_user_config=True)),
    HarnessSpec(
        name="muse",
        mcp=PartSpec(
            kind="json-entry", paths=(("muse", "settings" + _JSON),), legacy_key=_LEGACY_MCP_KEY,
            command=("kin", "setup-muse-mcp"), reads_user_config=True),
        hooks=PartSpec(kind="none"),
        instructions=PartSpec(
            kind="text", any_path=True, why_present="shared-rules", write_paths=1,
            paths=(("codex", "AGENTS.md"), ("home_claude", "CLAUDE.md")),
            command=("kin", "setup-agents-md", "--install", "--global"), reads_user_config=True)),
    HarnessSpec(
        name="grok",
        mcp=PartSpec(
            kind="toml-entry", paths=(("grok", "config" + _TOML),),
            command=("kin", "setup-grok-mcp"), reads_user_config=True),
        hooks=PartSpec(
            kind="hooks", paths=(("grok", "hooks/kindex" + _JSON),), root="hooks",
            inspect_events="none",
            events=(("UserPromptSubmit", "supervisor-hook"), ("PreToolUse", "agent-prime-hook"),
                    ("PostToolUse", "attention-hook"), ("PreCompact", "compact-hook"),
                    ("Stop", "agent-stop-hook")),
            command=("kin", "setup-grok-hooks"), reads_user_config=True),
        instructions=PartSpec(
            kind="exists", paths=(("grok", "rules/kindex.md"),),
            command=("kin", "setup-grok-rules", "--install"), reads_user_config=True)),
)

HARNESS_NAMES = tuple(spec.name for spec in HARNESSES)
# Registry agent that holds Muse, and every tool call with no named client.
UNATTRIBUTED_AGENT = "unknown"


class _UserConfig(NamedTuple):
    path: Optional[Path]     # the user config file in use; None: the defaults
    passed: Optional[Path]   # the first candidate passed over before it: the leading part that cannot be followed


def _user_config() -> _UserConfig:
    """The first user config candidate that is a file. One whose name cannot be followed is passed over."""
    from .config import _contained_resolve, _effective_global_paths

    passed = None
    for candidate in _effective_global_paths():
        loop = _looping(candidate)
        if loop:
            # Not there to read, and not asked for its resolution.
            passed = passed or loop
            continue
        path = _contained_resolve(candidate)
        if path is not None and path.is_file():
            return _UserConfig(path, passed)
    return _UserConfig(None, passed)


def read_config(config_path: str | None, profile: str | None):
    """Harness directories are user settings. Avoid project discovery (which runs Git)."""
    import yaml
    from .config import Config, _effective_home, _resolve_path, _resolve_profile, _validate_remote

    if config_path:
        # A file whose name loops is not there to read, and is not asked for its resolution.
        # What ``~`` stands for is the configuration's to say: HOME, or the root it is bound to.
        path = None if _looping(_named(config_path, _effective_home())) else _resolve_path(config_path)
        if path is None or not path.is_file():
            raise ValueError(f"Kindex config file not found: {config_path}")
    else:
        path = _user_config().path
    if path is None:
        return _resolve_profile(Config(), profile, None)

    problem = f"Invalid Kindex config file: {path}"
    try:
        raw = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        raise ValueError(problem) from None
    try:
        documents = list(yaml.safe_load_all(raw))
    except (yaml.YAMLError, ValueError, OverflowError, RecursionError):
        raise ValueError(problem) from None
    data = documents[0] if documents and documents[0] is not None else {}
    if len(documents) > 1 or not isinstance(data, dict):
        raise ValueError(problem)
    selected = data.pop("profile", None)
    _validate_remote(data)
    return _resolve_profile(Config.model_validate(data), profile, selected, profiles_base=path.parent)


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
    grok: Path

    @classmethod
    def from_config(cls, cfg, home: Path) -> "Dirs":
        from .config import active_root

        # A name that loops is kept as it is and never asked for its resolution.
        home = Path(home)
        home = home if _looping(home) else home.resolve()

        def directory(key: str) -> Path:
            name = _named(getattr(cfg, key + "_dir"), home)
            return name if active_root() is None and _looping(name) else getattr(cfg, key + "_path")

        return cls(home=home, home_claude=home / ".claude", claude=directory("claude"),
                   codex=directory("codex"), cursor=directory("cursor"),
                   antigravity=directory("antigravity"), antigravity_cli=directory("antigravity_cli"),
                   gemini=directory("gemini"), muse=directory("muse"),
                   grok=directory("grok"))

    def path(self, ref: tuple[str, str]) -> Path:
        return getattr(self, ref[0]) / ref[1]

    def loop(self, ref: tuple[str, str]) -> Optional[Path]:
        """The looping directory a file's directory lies below, or None. No name below that one is looked at."""
        return _looping(getattr(self, ref[0]))

    def named(self, cfg) -> "Dirs":
        """These directories as a plan names them: each harness directory as configured.

        A directory the configuration has no ``<key>_dir`` setting for keeps its path.
        """
        return self.model_copy(update={
            key: _as_configured(getattr(cfg, key + "_dir", ""), self.home, getattr(self, key))
            for key in type(self).model_fields})


def _looping(path: Path) -> Optional[Path]:
    """The shortest leading part of a name that cannot be followed, or None.

    The operating system is asked about each part: its links never end (``ELOOP``), or it
    stops on the part for another reason and the place the part leads as text is such a loop.
    ``Path.resolve()`` is not asked: for such a name it raises on Python 3.12 and returns
    quietly on 3.13 and later.
    """
    for part in (*reversed(path.parents), path):
        try:
            os.stat(part)
        except OSError as error:
            if error.errno == errno.ELOOP or _leads_to_loop(part):
                return part
    return None


def _leads_to_loop(name: Path) -> bool:
    """Whether the place a name leads as text is a link loop to the operating system.

    ``os.path.realpath`` follows the links part by part as the operating system does, but
    passes over a part that does not exist, so a ``..`` after it drops it as text.
    """
    try:
        place = os.path.realpath(name)
    except RecursionError:
        return True   # Python 3.12 and earlier: more links, one inside the other, than can be followed
    try:
        os.stat(place)
    except OSError as error:
        return error.errno == errno.ELOOP
    return False


def _named(configured: str, home: Path) -> Path:
    """A path as the configuration writes it: ``~`` is HOME, no link is followed. It is only a name."""
    text = str(configured)
    return home / text[1:].lstrip("/") if text.startswith("~") else Path(text)


def _as_configured(configured: str, home: Path, resolved: Path) -> Path:
    """A harness directory as the configuration writes it: ``~`` is HOME, no link is followed.

    It is only a name. Where it would not lead to ``resolved``, which is where the
    configuration says the directory is, or is not a plain absolute path, ``resolved`` is kept.
    So it is for a name that cannot be followed: ``resolved`` is that name, and it is not followed again.
    """
    from .config import active_root

    name = _named(configured, home)
    if active_root() is not None or not name.is_absolute() or ".." in name.parts or _looping(name):
        return resolved
    return name if os.path.realpath(name) == str(resolved) else resolved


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
    except FileNotFoundError:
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

def _invokes(command: str, subcommand: str, *, wrapper: bool = True) -> bool:
    """Recognize program positions, including the installers' bash scripts."""
    lexer = shlex.shlex(command, posix=True, punctuation_chars=";|")
    lexer.whitespace_split = True
    try:
        tokens = list(lexer)
    except ValueError:
        return False
    words = []
    for token in [*tokens, ";"]:
        if token not in (";", "|", "||"):
            words.append(token)
            continue
        if words[:1] == ["exec"]:
            words = words[1:]
        if len(words) >= 2:
            program = words[0].rsplit("/", 1)[-1]
            if program == "kin" and words[1] == subcommand:
                return True
            if re.fullmatch(r"python(?:\d+(?:\.\d+)?)?", program) and words[1:4] == ["-m", "kindex.cli", subcommand]:
                return True
            if wrapper and program == "bash" and words[1] in ("-c", "-lc") and len(words) >= 3:
                if _invokes(words[2], subcommand, wrapper=False):
                    return True
        words = []
    return False


def _runs(node: object, subcommand: str) -> bool:
    """Any string stored under a key named ``command`` anywhere beneath ``node``."""
    pending = [node]
    while pending:
        current = pending.pop()
        if isinstance(current, dict):
            for key, value in current.items():
                if key == "command" and isinstance(value, str) and _invokes(value, subcommand):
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
    return [event for event, *commands in spec.events
            if event in root and all(_runs(root[event], command) for command in commands)]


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


def _wrong_event(spec: PartSpec, entries: object) -> bool:
    # Iterating strings or objects yields strings, which the installers skip.
    if not isinstance(entries, list):
        return not isinstance(entries, (str, dict))
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        handlers = entry.get("hooks")
        if not isinstance(handlers, list):
            if not spec.command_handlers_only and isinstance(handlers, (int, float)) and handlers:
                return True
            continue
        for handler in handlers:
            if not isinstance(handler, dict):
                continue
            if spec.command_handlers_only and handler.get("type") != "command":
                continue
            if isinstance(handler.get("command"), (list, dict)):
                return True
    return False


def _wrong_shape(spec: PartSpec, data: dict) -> bool:
    if spec.kind == "json-entry":
        return spec.command[0] == "kin" and not isinstance(data.get("mcpServers", {}), dict)
    if spec.root == "hooks" and not isinstance(data.get("hooks", {}), dict):
        return True
    if spec.inspect_events != "none":
        hooks = data.get(spec.root, {})
        events = hooks if spec.inspect_events == "all" else (event for event, *_ in spec.events)
        if any(_wrong_event(spec, hooks[event]) for event in events if event in hooks):
            return True
    if spec.strict_hooks:
        version = data.get("version", 1)
        hooks = data.get("hooks", {})
        return (isinstance(version, bool) or version != 1
                or any(not isinstance(hooks.get(event, []), list) for event, *_ in spec.events))
    return False


def _hook_file_problem(spec: PartSpec, target: Path) -> str:
    record = target.with_name(spec.record_file)
    if spec.refuse_links and (os.path.islink(target) or os.path.islink(record)):
        return "linked"
    if spec.record_commands:
        item = _read_json_object(record)
        if item.status == "unreadable":
            return "record-unreadable"
        if item.status == "ok":
            commands = item.value.get("commands", [])
            if not isinstance(commands, list) or not all(isinstance(cmd, str) for cmd in commands):
                return "record-unreadable"
    else:
        status = _regular_file(record)
        # The installer ignores read failures and can replace a write-only record.
        if status == "unreadable" or (status == "ok" and not os.access(record, os.R_OK)
                                      and not os.access(record, os.W_OK)):
            return "record-unreadable"
    return ""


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
        missing = [event for event, *_ in spec.events if event not in covered]
    else:
        have = [_has_entry(spec, item, markers) for item in loaded[:ruled]]
        satisfied = any(have) if spec.any_path else all(have)
        some = any(have)
        missing = [shown[index] for index, flag in enumerate(have) if not flag]

    if satisfied:
        return part("present", spec.why_present)
    if spec.plugin and _plugin_enabled(loaded[-1]):
        return part("present", "plugin")
    loops = dict.fromkeys(str(loop) for loop in map(dirs.loop, spec.paths) if loop)
    if loops:
        # Nothing below a looping directory can be read, so it is named, not the files.
        return Part(state="unreadable", why="link-loop", paths=list(loops), missing=[])
    if any(item.status == "unreadable" for item in loaded):
        return part("unreadable", "not-parsed")
    if spec.record_file:
        problem = _hook_file_problem(spec, paths[0])
        if problem:
            return part("unreadable", problem)
    if spec.kind in ("hooks", "json-entry") and any(
            item.status == "ok" and _wrong_shape(spec, item.value) for item in loaded[:ruled]):
        return part("unreadable", "wrong-shape")
    if spec.kind == "toml-entry" and loaded[0].status == "ok" and "[mcp_servers.kindex]" in loaded[0].value:
        return part("absent", "installer-skips")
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


def _wal_empty(path: Path) -> bool:
    try:
        info = path.with_name(path.name + "-wal").stat()
    except FileNotFoundError:
        return True
    except OSError:
        return False
    return stat.S_ISREG(info.st_mode) and info.st_size == 0


def _read_events(path: Path, low: float, high: float) -> Optional[list[_Event]]:
    """The window's hook and use events, or None when the file is not a registry."""
    try:
        with path.open("rb") as source:
            header = source.read(20)
    except OSError:
        return None
    if len(header) < 20:
        return None
    wal = header[18:20] == b"\x02\x02"
    # Immutable reads create no sidecars but ignore committed frames in the WAL.
    if wal and not _wal_empty(path):
        return None
    agents = (*HARNESS_NAMES, UNATTRIBUTED_AGENT)
    query = _EVENT_QUERY.format(marks=",".join("?" * len(agents)))
    uri = path.as_uri() + ("?mode=ro&immutable=1" if wal else "?mode=ro")
    try:
        connection = sqlite3.connect(uri, uri=True, timeout=_REGISTRY_TIMEOUT)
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
    if wal and not _wal_empty(path):
        return None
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
    from .supervisor_health import health_dir, settings
    directory = health_dir()
    if _looping(directory) or _regular_file(directory / ("config" + _JSON)) == "unreadable":
        return None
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
    registry_dir = Path(registry_dir)
    # Below a looping directory the file stays where it is given, and is unreadable there.
    loop = _looping(registry_dir)
    registry_path = (registry_dir if loop else registry_dir.resolve()) / REGISTRY_FILE
    presence = "unreadable" if loop else _regular_file(registry_path)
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


def _also_writes(spec: PartSpec, part: Part) -> list[str]:
    if not spec.record_file:
        return []
    target = Path(part.paths[0])
    extra = [str(target.with_name(spec.record_file))]
    source = _read_text(target)
    if source.status == "ok":
        digest = hashlib.sha256(source.value.encode("utf-8")).hexdigest()[:12]
        extra.append(str(target.with_name(f"{target.stem}.kindex-backup-{digest}" + _JSON)))
    return extra


class _Landing(NamedTuple):
    target: str    # the file the installer's bytes go to
    blocked: str   # the file or directory the installer may not write, or ""


def _landing(spec: PartSpec, named: str, backup: bool = False) -> _Landing:
    """Where the installer's bytes go for a path its step names, and what stops them.

    The operating system is asked; nothing is opened, made or changed. A ``backup``
    is copied in place, whatever the installer does with the files beside it.
    """
    dangling = os.path.islink(named) and not os.path.exists(named)
    if (spec.swaps and not (backup and dangling)) or (dangling and spec.replaces_dangling_link):
        # A new file takes the name, so only links above it are followed.
        target = os.path.join(os.path.realpath(os.path.dirname(named)), os.path.basename(named))
    elif dangling:
        # The installer would follow the link; a plan does not offer that.
        return _Landing(named, named)
    else:
        target = os.path.realpath(named)
        if os.path.exists(target):
            return _Landing(target, "" if os.access(target, os.W_OK) else target)
    # A new file: the installer makes the missing directories below the nearest one that exists.
    folder = os.path.dirname(target)
    while not os.path.exists(folder) and folder != os.path.dirname(folder):
        folder = os.path.dirname(folder)
    return _Landing(target, "" if os.access(folder, os.W_OK | os.X_OK) else folder)


def _names(spec: PartSpec, part: Part, also_writes: list[str], named: Dirs) -> list[str]:
    """The name a step gives each path it writes, then each it also writes: the harness directory as configured."""
    plain = [str(named.path(ref)) for ref in spec.paths]
    renamed = part.model_copy(update={"paths": plain, "missing": [
        plain[index] for index, path in enumerate(part.paths) if path in part.missing]})
    # The record and the backup are beside the first path.
    return _writes(spec, renamed) + [str(Path(plain[0]).with_name(os.path.basename(path))) for path in also_writes]


def _followed(paths: list[str], resolved: dict[str, str]) -> list[str]:
    """Each path, directly followed by the file a link leads it to."""
    return [item for path in paths for item in (path, resolved.get(path)) if item]


def plan(cfg, home: Path, now: float, markers: tuple[str, ...],
         config_path: str | None = None) -> PlanReport:
    """The plan, from the parts the report judges. It runs nothing."""
    from .config import _resolve_path

    # Use the same HOME and root binding as read_config for every installer.
    explicit_config = _resolve_path(config_path) if config_path else None
    dirs = Dirs.from_config(cfg, home)
    named_dirs = dirs.named(cfg)
    # Without --config an installer loads the user configuration itself, and on Python 3.12 and
    # earlier stops at a candidate that was passed over here. That candidate is named as a
    # looping directory is: HOME, resolved, then the name.
    passed = None if config_path else _user_config().passed
    if passed is not None and passed.is_relative_to(home):
        passed = dirs.home / passed.relative_to(home)
    steps: list[Step] = []
    not_planned: list[NotPlanned] = []
    for spec in HARNESSES:
        for name, part in _judge_harness(spec, dirs, markers).items():
            part_spec = spec.part(name)
            needs_step = part.state == "partial" or (part.state == "absent" and part.why in ("no-file", "no-entry"))
            if needs_step and part_spec.command:
                if passed is not None and part_spec.reads_user_config:
                    not_planned.append(NotPlanned(harness=spec.name, part=name, why="config-link-loop",
                                                  path=str(passed)))
                    continue
                command = list(part_spec.command)
                writes, also_writes = _writes(part_spec, part), _also_writes(part_spec, part)
                # How `claude mcp add` writes is not known, so its step is never refused or marked here.
                named = writes + also_writes if command[0] == "kin" else []
                backup = also_writes[1:]   # after the record: the backup of a file that exists
                landings = {path: _landing(part_spec, path, path in backup) for path in named}
                blocked = next((landing.blocked for landing in landings.values() if landing.blocked), "")
                if blocked:
                    not_planned.append(NotPlanned(harness=spec.name, part=name, why="not-writable", path=blocked))
                    continue
                # Read and judged where the configuration resolves; named as it is configured.
                names = _names(part_spec, part, also_writes, named_dirs)
                # The installer leaves alone a backup that is already there, so nothing goes through it.
                resolved = {given: landings[path].target for given, path in zip(names, named)
                            if landings[path].target != given and not (path in backup and os.path.exists(path))}
                links = [ThroughLink(path=path, resolves_to=target) for path, target in resolved.items()]
                if command[0] == "kin" and explicit_config is not None:
                    command.extend(["--config", str(explicit_config)])
                writes, also_writes = names[:len(writes)], names[len(writes):]
                steps.append(Step(harness=spec.name, part=name, command=command,
                                  writes=_followed(writes, resolved), also_writes=_followed(also_writes, resolved),
                                  through_links=links or None))
            elif part.state in ("unreadable", "unsupported") or part.why in ("legacy-key", "installer-skips"):
                not_planned.append(NotPlanned(harness=spec.name, part=name, why=part.why,
                                              path=part.paths[0] if part.why == "link-loop" else None))
    return PlanReport(at=_iso(now), steps=steps, not_planned=not_planned, limits=list(LIMITS))


# ---------------------------------------------------------------------------
# Command-line values
# ---------------------------------------------------------------------------

_NOW_FORM = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:Z|[+-](?:[01]\d|2[0-3]):[0-5]\d)?")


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
    aware = parsed.replace(tzinfo=parsed.tzinfo or timezone.utc)
    try:
        utc = aware.astimezone(timezone.utc)
    except OverflowError:
        raise ValueError(problem) from None
    return utc.timestamp()
