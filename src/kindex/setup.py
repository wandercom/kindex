"""System setup — install agent integrations, launchd plists, crontab entries."""

import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any
from xml.sax.saxutils import escape

from pydantic import BaseModel, Field

from . import platform_io


def _binding_refused() -> list[str] | None:
    """Under an active config binding, refuse to touch the machine's real
    scheduler (launchd/crontab) — R1.5: no write outside the binding.
    Returns a message list if refused, None if unbound (proceed)."""
    from .config import _bound_root
    if _bound_root is not None:
        return ["Refused: config binding active — cannot modify machine scheduler"]
    return None

if TYPE_CHECKING:
    from .config import Config


def _kin_command_parts(kin_path: str) -> list[str]:
    """Split the fallback python -m invocation while preserving normal kin paths."""
    if kin_path == f"{sys.executable} -m kindex.cli":
        # shlex would drop the backslashes of a Windows interpreter path.
        return [sys.executable, "-m", "kindex.cli"]
    if " -m kindex.cli" in kin_path:
        return shlex.split(kin_path)
    return [kin_path]


_PLUGIN_ROOT_VAR = "${CLAUDE_PLUGIN_ROOT}"


def _shell_word(part: str) -> str:
    """Quote one word for the hook script, leaving ${CLAUDE_PLUGIN_ROOT} expandable.

    The packaged plugin's kin path starts with the variable; single-quoting it
    hands bash the literal text, which resolves relative to the session's cwd.
    """
    if part.startswith(_PLUGIN_ROOT_VAR):
        return f'"{_PLUGIN_ROOT_VAR}"' + shlex.quote(part[len(_PLUGIN_ROOT_VAR):])
    return shlex.quote(part)


def _kin_shell_command(kin_path: str, args: list[str]) -> str:
    return " ".join(_shell_word(part) for part in [*_kin_command_parts(kin_path), *args])


_STOP_ACTIVE_CHECK = (
    "import json,sys; "
    "raw=sys.stdin.read(); "
    "\ntry:\n data=json.loads(raw or '{}') if raw.strip() else {}\n"
    "except Exception:\n data={}\n"
    "sys.exit(0 if data.get('stop_hook_active') else 1)"
)


def _kin_stop_hook_command(kin_path: str, args: list[str]) -> str:
    """Build a Claude Stop hook command that avoids stop-hook recursion.

    The shell is not a login shell: no hook may load the user's shell profile
    into an agent's run.
    """
    script = (
        "payload=$(cat); "
        f"if printf '%s' \"$payload\" | python3 -c {shlex.quote(_STOP_ACTIVE_CHECK)}; "
        "then exit 0; fi; "
        f"printf '%s' \"$payload\" | {_kin_shell_command(kin_path, args)}"
    )
    return f"/bin/bash -c {shlex.quote(script)}"


# What 0.57.0 and earlier wrote around every hook command. Kept only to
# recognize an installed hook and replace it; nothing installs it now.
_PROFILE_PREFIX = "source ~/.profile >/dev/null 2>&1 || true; "


def _profile_hook_command(kin_path: str, args: list[str]) -> str:
    """The hook command 0.57.0 and earlier installed."""
    script = f"{_PROFILE_PREFIX}exec {_kin_shell_command(kin_path, args)}"
    return f"/bin/bash -lc {shlex.quote(script)}"


def _profile_stop_hook_command(kin_path: str, args: list[str]) -> str:
    """The Claude Stop hook command 0.57.0 and earlier installed."""
    script = (
        "payload=$(cat); "
        f"if printf '%s' \"$payload\" | python3 -c {shlex.quote(_STOP_ACTIVE_CHECK)}; "
        f"then exit 0; fi; {_PROFILE_PREFIX}"
        f"printf '%s' \"$payload\" | {_kin_shell_command(kin_path, args)}"
    )
    return f"/bin/bash -lc {shlex.quote(script)}"


def _hook_needs_stop_active_guard(entry: object) -> bool:
    return "stop_hook_active" not in str(entry)


def _hook_needs_envelope_capture(entry: object) -> bool:
    """Old Stop entries passed `--text "Session ended"`, which preempted
    the stdin envelope so the transcript was never extracted. Re-running
    setup is the migration (issue-#15 pattern): rebuild the whole entry."""
    return "--text" in str(entry)

def install_claude_hooks(config: "Config", dry_run: bool = False, *,
                         mode: str = "legacy") -> list[str]:
    """Install one selected adapter; never load legacy and modern together."""
    from .claude_install import install
    return install(config, mode=mode, dry_run=dry_run)


# Codex runs a new or changed hook only after the user trusts it: the
# interactive CLI offers a review at startup, and /hooks reviews at any time.
# An untrusted hook does not run. Kindex cannot read the trust state.
CODEX_TRUST_NOTICE = ("Codex runs new or changed hooks only after you trust them: "
                      "review the Kindex hooks when Codex asks at startup, or open /hooks. "
                      "Until then Codex does not run them.")

# Every command line a Kindex Codex hook has been installed with. Ownership is
# the exact command, never a word in it: a handler that merely mentions
# "kindex" (or shares an entry with a Kindex handler) is someone else's.
_CODEX_HOOK_ARGS = [
    "prime --for hook", "prime --for hook --adapter codex", "prompt-check",
    "attention-hook --adapter codex --event UserPromptSubmit",
    "attention-hook --adapter codex --event UserPromptSubmit --deadline-ms 3500",
    "attention-hook --adapter codex --event PostToolUse",
    "attention-hook --adapter codex --event PostToolUse --deadline-ms 3500",
]


class CodexHookRecord(BaseModel):
    """The exact commands Kindex installed into Codex hooks, kept beside
    hooks.json so a later install or uninstall recognizes them after the
    kin executable moved (pipx, uv, a virtualenv)."""
    commands: list[str] = Field(default_factory=list)


def _codex_record_path(config: "Config") -> Path:
    return config.codex_path / "kindex-hooks.json"


def _read_codex_record(config: "Config") -> CodexHookRecord:
    try:
        return CodexHookRecord.model_validate_json(_codex_record_path(config).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return CodexHookRecord()


def _codex_owned_commands(kin_path: str, recorded: CodexHookRecord | None = None) -> set[str]:
    commands: set[str] = set(recorded.commands if recorded else [])
    for args in _CODEX_HOOK_ARGS:
        for binary in dict.fromkeys(["kin", kin_path, "/opt/homebrew/bin/kin", "/usr/local/bin/kin"]):
            commands.add(f"{binary} {args}")
            commands.add(_kin_shell_command(binary, shlex.split(args)))
            commands.add(_profile_hook_command(binary, shlex.split(args)))
    return commands


def _codex_hook_manifest(kin_path: str) -> dict[str, dict]:
    # SessionStart injects the Kindex prime block (auto-primed context + the
    # "use kindex"/.kin directive) so Codex sessions start with the same
    # context as Claude; prime --adapter codex emits that envelope.
    return {
        "SessionStart": {
            "matcher": "*",
            "hooks": [{
                "type": "command",
                "command": _kin_shell_command(kin_path, ["prime", "--for", "hook", "--adapter", "codex"]),
                # Seconds, as every Codex hook timeout is: 5000 held a
                # session start for over an hour on a stuck prime.
                "timeout": 10,
                "statusMessage": "Loading Kindex context",
            }],
        },
        "UserPromptSubmit": {
            "hooks": [{
                "type": "command",
                "command": _kin_shell_command(
                    kin_path,
                    ["attention-hook", "--adapter", "codex", "--event", "UserPromptSubmit",
                     "--deadline-ms", "3500"],
                ),
                "timeout": 5,
                "statusMessage": "Checking Kindex attention",
            }],
        },
        "PostToolUse": {
            "hooks": [{
                "type": "command",
                "command": _kin_shell_command(
                    kin_path,
                    ["attention-hook", "--adapter", "codex", "--event", "PostToolUse",
                     "--deadline-ms", "3500"],
                ),
                "timeout": 5,
                "statusMessage": "Checking Kindex attention",
            }],
        },
    }


def _handler_commands(entries: list) -> list[str]:
    return [handler.get("command") for entry in entries if isinstance(entry, dict)
            for handler in (entry.get("hooks") or []) if isinstance(handler, dict)]


def _write_codex_hooks(hooks_path: Path, data: dict) -> None:
    """Replace hooks.json, keeping the previous file beside it once per content."""
    import hashlib
    import shutil

    hooks_path.parent.mkdir(parents=True, exist_ok=True)
    if hooks_path.exists():
        digest = hashlib.sha256(hooks_path.read_bytes()).hexdigest()[:12]
        backup = hooks_path.with_name(f"hooks.kindex-backup-{digest}.json")
        if not backup.exists():
            shutil.copy2(hooks_path, backup)
    hooks_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def install_codex_hooks(config: "Config", dry_run: bool = False) -> list[str]:
    """Install Kindex hooks into ~/.codex/hooks.json.

    Only handlers whose command is exactly one Kindex has installed are
    replaced; other handlers, including ones sharing an entry with a Kindex
    handler, are kept. The previous file is backed up before it is rewritten.
    """
    from .claude_install import remove_owned

    hooks_path = config.codex_path / "hooks.json"
    actions = []
    data = json.loads(hooks_path.read_text(encoding="utf-8")) if hooks_path.exists() else {}
    hooks = data.setdefault("hooks", {})
    kin_path = _find_kin_path()
    record = _read_codex_record(config)
    owned = _codex_owned_commands(kin_path, record)
    changed = False
    manifest = _codex_hook_manifest(kin_path)
    installed = sorted({entry["hooks"][0]["command"] for entry in manifest.values()})

    for event, wanted in manifest.items():
        entries = hooks.setdefault(event, [])
        command = wanted["hooks"][0]["command"]
        present = _handler_commands(entries)
        stale = [c for c in present if c in owned and c != command]
        if command in present and not stale:
            actions.append(f"Codex {event} hook already installed")
            continue
        scoped = {"hooks": {event: entries}}
        remove_owned(scoped, owned)
        hooks[event] = scoped["hooks"][event] + [wanted]
        changed = True
        actions.append(f"{'Updated' if stale or command in present else 'Added'} "
                       f"Codex {event} hook")

    if not changed:
        return actions
    if dry_run:
        actions.append(f"Would write {hooks_path}")
        actions.append(CODEX_TRUST_NOTICE)
        return actions
    _write_codex_hooks(hooks_path, data)
    _codex_record_path(config).write_text(
        CodexHookRecord(commands=sorted(set(record.commands) | set(installed))).model_dump_json(), encoding="utf-8")
    actions.append(f"Wrote {hooks_path}")
    actions.append(CODEX_TRUST_NOTICE)
    return actions


def uninstall_codex_hooks(config: "Config", dry_run: bool = False) -> list[str]:
    """Remove Kindex hooks from ~/.codex/hooks.json, keeping every other handler."""
    from .claude_install import remove_owned

    hooks_path = config.codex_path / "hooks.json"
    if not hooks_path.exists():
        return ["No Codex hooks.json found"]

    data = json.loads(hooks_path.read_text(encoding="utf-8"))
    hooks = data.get("hooks", {})
    owned = _codex_owned_commands(_find_kin_path(), _read_codex_record(config))
    scoped = {"hooks": {event: hooks.get(event, [])
                        for event in ("SessionStart", "UserPromptSubmit", "PostToolUse")
                        if event in hooks}}
    if not remove_owned(scoped, owned):
        return ["No Kindex Codex hooks found"]
    if dry_run:
        return [f"Would remove Codex Kindex hooks from {hooks_path}"]
    for event, entries in scoped["hooks"].items():
        if entries:
            hooks[event] = entries
        else:
            hooks.pop(event, None)
    if hooks:
        data["hooks"] = hooks
    else:
        data.pop("hooks", None)
    _write_codex_hooks(hooks_path, data)
    _codex_record_path(config).unlink(missing_ok=True)
    return [f"Removed Codex Kindex hooks from {hooks_path}"]


_TOML_MCP_BLOCK = '[mcp_servers.kindex]\ncommand = "kin-mcp"\n'


def _install_toml_mcp(config_path: Path, host: str, equivalent: str, dry_run: bool) -> list[str]:
    """Append Kindex's server table to a host's config.toml, preserving the rest."""
    actions = []
    existing = config_path.read_text(encoding="utf-8") if config_path.exists() else ""

    if "[mcp_servers.kindex]" in existing:
        return [f"{host} MCP server already installed"]
    if dry_run:
        return [f"Would add {host} MCP server to {config_path}",
                f"Would configure: {equivalent}"]

    config_path.parent.mkdir(parents=True, exist_ok=True)
    prefix = existing.rstrip()
    content = f"{prefix}\n\n{_TOML_MCP_BLOCK}" if prefix else _TOML_MCP_BLOCK
    config_path.write_text(content, encoding="utf-8")
    actions.append(f"Added {host} MCP server: kindex -> kin-mcp")
    actions.append(f"Wrote {config_path}")
    return actions


def _uninstall_toml_mcp(config_path: Path, host: str, dry_run: bool) -> list[str]:
    """Remove only Kindex's server table from a host's config.toml."""
    if not config_path.exists():
        return [f"No {host} config.toml found"]

    lines = config_path.read_text(encoding="utf-8").splitlines()
    out: list[str] = []
    removed = False
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.strip() == "[mcp_servers.kindex]":
            removed = True
            i += 1
            while i < len(lines) and not lines[i].lstrip().startswith("["):
                i += 1
            continue
        out.append(line)
        i += 1

    if not removed:
        return [f"No Kindex {host} MCP server found"]
    if dry_run:
        return [f"Would remove {host} MCP server from {config_path}"]
    config_path.write_text("\n".join(out).rstrip() + "\n", encoding="utf-8")
    return [f"Removed {host} MCP server from {config_path}"]


def install_codex_mcp(config: "Config", dry_run: bool = False) -> list[str]:
    """Install Kindex as a Codex MCP server in ~/.codex/config.toml.

    This mirrors the config produced by:
        codex mcp add kindex -- kin-mcp

    Preserves existing Codex settings. Returns list of actions taken.
    """
    return _install_toml_mcp(config.codex_path / "config.toml", "Codex",
                             "codex mcp add kindex -- kin-mcp", dry_run)


def uninstall_codex_mcp(config: "Config", dry_run: bool = False) -> list[str]:
    """Remove Kindex's Codex MCP server block from ~/.codex/config.toml."""
    return _uninstall_toml_mcp(config.codex_path / "config.toml", "Codex", dry_run)


def install_grok_mcp(config: "Config", dry_run: bool = False) -> list[str]:
    """Install Kindex as a Grok Build MCP server in ~/.grok/config.toml."""
    return _install_toml_mcp(config.grok_path / "config.toml", "Grok Build",
                             "grok mcp add kindex -- kin-mcp", dry_run)


def uninstall_grok_mcp(config: "Config", dry_run: bool = False) -> list[str]:
    """Remove Kindex's Grok Build MCP server block from ~/.grok/config.toml."""
    return _uninstall_toml_mcp(config.grok_path / "config.toml", "Grok Build", dry_run)


def grok_hooks_path(config: "Config") -> Path:
    """Kindex's own hook file; Grok Build merges every file in this directory."""
    return config.grok_path / "hooks" / "kindex.json"


def grok_hook_manifest(config: "Config", kin_path: str) -> dict[str, list]:
    """Grok Build's native hooks. Timeouts are seconds.

    Grok Build drops what SessionStart and UserPromptSubmit hooks print, so the
    session's memory context goes in with its first tool call, and the prompt
    hook only records the goal for the supervisor.

    The commands run `kin` by its full path, without a login shell: no hook may
    load the user's shell profile into an agent's run.
    """
    import math

    def entry(args: list[str], seconds: int) -> list:
        return [{"hooks": [{"type": "command", "command": _kin_shell_command(kin_path, args),
                            "timeout": seconds}]}]

    return {
        "UserPromptSubmit": entry(["supervisor-hook", "--adapter", "grok"], 5),
        "PreToolUse": entry(["agent-prime-hook", "--adapter", "grok", "--event", "PreToolUse"], 10),
        "PostToolUse": entry(["attention-hook", "--adapter", "grok", "--event", "PostToolUse",
                              "--deadline-ms", "3500"], 5),
        "PreCompact": entry(["compact-hook", "--adapter", "grok"], max(10, math.ceil(config.llm.timeout + 4))),
        "Stop": entry(["agent-stop-hook", "--adapter", "grok"], 5),
    }


def grok_runs_own_hook(config: "Config", event: str) -> bool:
    """Whether Grok Build runs Kindex's own hook for an event.

    Only the entry the installer writes counts, whichever `kin` it names and
    whatever its timeout is: a command that mentions the hook, one behind a
    matcher, one switched off or one whose Kindex does not start does not run it.
    Installs from 0.57.0 and earlier wrapped the command in a login shell.
    """
    path = grok_hooks_path(config)
    switched_off = config.grok_path / "disabled-hooks"
    if switched_off.exists():
        for line in switched_off.read_text(encoding="utf-8").splitlines():
            name = line.strip().replace("_", "").lower()
            if name.startswith(f"global/{path.stem}:{event.lower()}["):
                return False
    for entry in json.loads(path.read_text(encoding="utf-8"))["hooks"][event]:
        for hook in entry["hooks"]:
            command = hook["command"]
            words = shlex.split(command)
            wrapped = words[:2] == ["/bin/bash", "-lc"]
            if wrapped:
                words = shlex.split(words[-1].rpartition("; exec ")[2])
            program = words[:1] if words[1:2] != ["-m"] else words[:3]
            if not program or (Path(program[0]).name != "kin" and program[1:] != ["-m", "kindex.cli"]):
                continue
            named = program[0] if len(program) == 1 else shlex.join(program)
            [expected] = grok_hook_manifest(config, named)[event]
            expected["hooks"][0]["timeout"] = hook.get("timeout")
            if wrapped:
                args = shlex.split(expected["hooks"][0]["command"])[len(program):]
                expected["hooks"][0]["command"] = _profile_hook_command(named, args)
            if {**entry, "hooks": [hook]} == expected and _kindex_starts(program, profile=wrapped):
                return True
    return False


def _kindex_starts(program: list[str], *, profile: bool) -> bool:
    """Whether a `kin`, or an interpreter told to run Kindex, still has it.

    The one that runs now does. Another can outlive its package, which only
    starting it shows. This check can run inside an old copied hook, which has
    loaded the shell profile; a hook that does not load it must start without
    what only the profile may have added.
    """
    env = dict(os.environ)
    inherited = profile or env.pop("PYTHONPATH", None) is None
    found = shutil.which(program[0])
    if not found:
        return False
    running = sys.argv[0] if len(program) == 1 else sys.executable
    if inherited and os.path.abspath(found) == os.path.abspath(running or ""):
        return True
    try:
        return subprocess.run([found, *program[1:], "--version"], env=env, stdin=subprocess.DEVNULL,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=3).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def install_grok_hooks(config: "Config", dry_run: bool = False) -> list[str]:
    """Write Kindex's Grok Build hook file. Other files in the directory are untouched."""
    path = grok_hooks_path(config)
    content = json.dumps({"hooks": grok_hook_manifest(config, _find_kin_path())}, indent=2) + "\n"
    exists = path.exists()
    if exists and path.read_text(encoding="utf-8") == content:
        return ["Grok Build Kindex hooks already installed"]
    if dry_run:
        return [f"Would write Grok Build Kindex hooks to {path}"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return [f"{'Updated' if exists else 'Installed'} Grok Build Kindex hooks in {path}"]


def uninstall_grok_hooks(config: "Config", dry_run: bool = False) -> list[str]:
    """Remove Kindex's Grok Build hook file."""
    path = grok_hooks_path(config)
    if not path.exists():
        return ["No Kindex Grok Build hooks found"]
    if dry_run:
        return [f"Would remove {path}"]
    path.unlink()
    return [f"Removed {path}"]


def install_gemini_mcp(config: "Config", dry_run: bool = False) -> list[str]:
    """Install Kindex MCP server config into ~/.gemini/settings.json."""
    settings_path = config.gemini_path / "settings.json"
    actions = []

    if settings_path.exists():
        data = json.loads(settings_path.read_text(encoding="utf-8"))
    else:
        data = {}

    mcp_servers = data.setdefault("mcpServers", {})
    if "kindex" in mcp_servers:
        return ["Gemini MCP server already installed"]

    mcp_servers["kindex"] = {"command": "kin-mcp", "args": []}

    if dry_run:
        actions.append(f"Would add Gemini MCP server to {settings_path}")
        actions.append('Would configure: mcpServers.kindex = {"command":"kin-mcp","args":[]}')
        return actions

    settings_path.parent.mkdir(parents=True, exist_ok=True)
    settings_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    actions.append("Added Gemini MCP server: kindex -> kin-mcp")
    actions.append(f"Wrote {settings_path}")
    return actions


def uninstall_gemini_mcp(config: "Config", dry_run: bool = False) -> list[str]:
    """Remove Kindex MCP config from ~/.gemini/settings.json."""
    settings_path = config.gemini_path / "settings.json"

    if not settings_path.exists():
        return ["No Gemini settings.json found"]

    data = json.loads(settings_path.read_text(encoding="utf-8"))
    mcp_servers = data.get("mcpServers", {})

    if "kindex" not in mcp_servers:
        return ["No Kindex Gemini MCP server found"]

    if dry_run:
        return [f"Would remove Gemini MCP server from {settings_path}"]

    del mcp_servers["kindex"]
    if mcp_servers:
        data["mcpServers"] = mcp_servers
    else:
        data.pop("mcpServers", None)

    settings_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return [f"Removed Gemini MCP server from {settings_path}"]


def _read_json_object(path: Path) -> dict[str, Any]:
    if path.exists():
        content = path.read_text(encoding="utf-8").strip()
        if not content:
            return {}
        try:
            data = json.loads(content)
            return data if isinstance(data, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


def _antigravity_mcp_paths(config: "Config") -> list[tuple[Path, str]]:
    candidates = [
        (config.antigravity_path / "mcp_config.json", "Antigravity editor/shared"),
        (config.antigravity_cli_path / "mcp_config.json", "Antigravity CLI"),
    ]
    seen: set[Path] = set()
    out: list[tuple[Path, str]] = []
    for path, label in candidates:
        if path in seen:
            continue
        seen.add(path)
        out.append((path, label))
    return out


def install_antigravity_mcp(config: "Config", dry_run: bool = False) -> list[str]:
    """Install Kindex MCP config into Antigravity's standalone MCP files.

    Antigravity documentation has used both ~/.gemini/config/mcp_config.json
    and ~/.gemini/antigravity-cli/mcp_config.json for global MCP server config,
    so Kindex writes both while preserving unrelated servers.
    """
    actions: list[str] = []
    server = {"command": "kin-mcp", "args": []}

    for settings_path, label in _antigravity_mcp_paths(config):
        data = _read_json_object(settings_path)
        mcp_servers = data.setdefault("mcpServers", {})
        if "kindex" in mcp_servers:
            actions.append(f"{label} MCP server already installed")
            continue
        mcp_servers["kindex"] = server
        if dry_run:
            actions.append(f"Would add Antigravity MCP server to {settings_path}")
            continue
        settings_path.parent.mkdir(parents=True, exist_ok=True)
        if settings_path.is_symlink() and not settings_path.exists():
            settings_path.unlink()  # A dangling link points at nothing worth keeping.
            actions.append(f"Replaced dangling symlink at {settings_path}")
        settings_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        actions.append(f"Added {label} MCP server: kindex -> kin-mcp")
        actions.append(f"Wrote {settings_path}")

    return actions


def uninstall_antigravity_mcp(config: "Config", dry_run: bool = False) -> list[str]:
    """Remove Kindex MCP config from Antigravity MCP files."""
    actions: list[str] = []
    for settings_path, label in _antigravity_mcp_paths(config):
        if not settings_path.exists():
            actions.append(f"No {label} mcp_config.json found")
            continue
        data = _read_json_object(settings_path)
        mcp_servers = data.get("mcpServers", {})
        if "kindex" not in mcp_servers:
            actions.append(f"No Kindex {label} MCP server found")
            continue
        if dry_run:
            actions.append(f"Would remove Antigravity MCP server from {settings_path}")
            continue
        del mcp_servers["kindex"]
        if mcp_servers:
            data["mcpServers"] = mcp_servers
        else:
            data.pop("mcpServers", None)
        settings_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        actions.append(f"Removed {label} MCP server from {settings_path}")
    return actions


def _antigravity_hook_config(kin_path: str) -> dict[str, Any]:
    """Kindex hook block for Antigravity's hooks.json schema."""
    return {
        "enabled": True,
        "PreInvocation": [
            {
                "type": "command",
                "command": _kin_shell_command(
                    kin_path,
                    ["agent-prime-hook", "--adapter", "antigravity", "--client", "antigravity"],
                ),
                "timeout": 5,
            },
            {
                "type": "command",
                "command": _kin_shell_command(
                    kin_path,
                    ["supervisor-hook", "--adapter", "antigravity"],
                ),
                "timeout": 5,
            },
        ],
        "PreToolUse": [
            {
                "matcher": "*",
                "hooks": [{
                    "type": "command",
                    "command": _kin_shell_command(
                        kin_path,
                        [
                            "attention-hook",
                            "--adapter",
                            "antigravity",
                            "--event",
                            "PreToolUse",
                            "--deadline-ms",
                            "3500",
                        ],
                    ),
                    "timeout": 5,
                }],
            },
        ],
        "Stop": [
            {
                "type": "command",
                "command": _kin_shell_command(
                    kin_path,
                    ["agent-stop-hook", "--adapter", "antigravity"],
                ),
                "timeout": 5,
            },
        ],
    }


def install_antigravity_hooks(config: "Config", dry_run: bool = False) -> list[str]:
    """Install Kindex lifecycle hooks into Antigravity hooks.json."""
    hooks_path = config.antigravity_path / "hooks.json"
    data = _read_json_object(hooks_path)
    hook_config = _antigravity_hook_config(_find_kin_path())
    existing = data.get("kindex")

    if existing == hook_config:
        return ["Antigravity Kindex hooks already installed"]

    action = "Updated Antigravity Kindex hooks" if existing else "Added Antigravity Kindex hooks"
    data["kindex"] = hook_config
    actions = [action]

    if dry_run:
        actions.append(f"Would write {hooks_path}")
        return actions

    hooks_path.parent.mkdir(parents=True, exist_ok=True)
    hooks_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    actions.append(f"Wrote {hooks_path}")
    return actions


def uninstall_antigravity_hooks(config: "Config", dry_run: bool = False) -> list[str]:
    """Remove Kindex's Antigravity hook block."""
    hooks_path = config.antigravity_path / "hooks.json"
    if not hooks_path.exists():
        return ["No Antigravity hooks.json found"]
    data = _read_json_object(hooks_path)
    if "kindex" not in data:
        return ["No Kindex Antigravity hooks found"]
    if dry_run:
        return [f"Would remove Antigravity Kindex hooks from {hooks_path}"]
    data.pop("kindex", None)
    hooks_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return [f"Removed Antigravity Kindex hooks from {hooks_path}"]


def install_opencode_mcp(config: "Config", dry_run: bool = False) -> list[str]:
    """Install Kindex MCP server config into ~/.config/opencode/opencode.json."""
    settings_path = config.opencode_path / "opencode.json"
    actions = []

    if settings_path.exists():
        data = json.loads(settings_path.read_text(encoding="utf-8"))
    else:
        data = {"$schema": "https://opencode.ai/config.json"}

    mcp = data.setdefault("mcp", {})
    if "kindex" in mcp:
        return ["OpenCode MCP server already installed"]

    mcp["kindex"] = {
        "type": "local",
        "command": ["kin-mcp"],
        "enabled": True,
    }

    if dry_run:
        actions.append(f"Would add OpenCode MCP server to {settings_path}")
        actions.append('Would configure: mcp.kindex = {"type":"local","command":["kin-mcp"],"enabled":true}')
        return actions

    settings_path.parent.mkdir(parents=True, exist_ok=True)
    settings_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    actions.append("Added OpenCode MCP server: kindex -> kin-mcp")
    actions.append(f"Wrote {settings_path}")
    return actions


def uninstall_opencode_mcp(config: "Config", dry_run: bool = False) -> list[str]:
    """Remove Kindex MCP config from ~/.config/opencode/opencode.json."""
    settings_path = config.opencode_path / "opencode.json"

    if not settings_path.exists():
        return ["No OpenCode opencode.json found"]

    data = json.loads(settings_path.read_text(encoding="utf-8"))
    mcp = data.get("mcp", {})

    if "kindex" not in mcp:
        return ["No Kindex OpenCode MCP server found"]

    if dry_run:
        return [f"Would remove OpenCode MCP server from {settings_path}"]

    del mcp["kindex"]
    if mcp:
        data["mcp"] = mcp
    else:
        data.pop("mcp", None)

    settings_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return [f"Removed OpenCode MCP server from {settings_path}"]


def install_muse_mcp(config: "Config", dry_run: bool = False) -> list[str]:
    """Install Kindex MCP server config into Muse's ~/.config/muse/settings.json.

    Muse reads user MCP servers from the camelCase ``mcpServers`` key. If the
    legacy ``mcp_servers`` key is also present, Muse drops the whole MCP member,
    so Kindex refuses to write rather than add a server Muse would ignore.
    ``mode: optional`` keeps a Kindex startup failure from blocking Muse. Muse
    passes MCP children a small env allowlist, so the command is the absolute
    ``kin-mcp`` path when it can be resolved.
    """
    settings_path = config.muse_path / "settings.json"
    data = _read_json_object(settings_path)

    if "mcp_servers" in data:
        return [f"Refusing: {settings_path} has a legacy mcp_servers key; "
                "Muse ignores all MCP servers while it is present. Merge it into mcpServers first."]

    mcp_servers = data.setdefault("mcpServers", {})
    if "kindex" in mcp_servers:
        return ["Muse MCP server already installed"]

    command = shutil.which("kin-mcp") or "kin-mcp"
    mcp_servers["kindex"] = {
        "type": "stdio",
        "command": command,
        "args": [],
        "mode": "optional",
    }

    if dry_run:
        return [
            f"Would add Muse MCP server to {settings_path}",
            f'Would configure: mcpServers.kindex = {{"type":"stdio","command":"{command}","args":[],"mode":"optional"}}',
        ]

    settings_path.parent.mkdir(parents=True, exist_ok=True)
    settings_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return [f"Added Muse MCP server: kindex -> {command}", f"Wrote {settings_path}"]


def uninstall_muse_mcp(config: "Config", dry_run: bool = False) -> list[str]:
    """Remove Kindex MCP config from Muse's settings.json."""
    settings_path = config.muse_path / "settings.json"

    if not settings_path.exists():
        return ["No Muse settings.json found"]

    data = _read_json_object(settings_path)
    mcp_servers = data.get("mcpServers", {})

    if "kindex" not in mcp_servers:
        return ["No Kindex Muse MCP server found"]

    if dry_run:
        return [f"Would remove Muse MCP server from {settings_path}"]

    del mcp_servers["kindex"]
    if mcp_servers:
        data["mcpServers"] = mcp_servers
    else:
        data.pop("mcpServers", None)

    settings_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return [f"Removed Muse MCP server from {settings_path}"]


# The Kindex OpenCode plugin. OpenCode has no settings-file hook LIST like Claude
# (settings.json) or Codex (hooks.json); instead it auto-loads plugins from the
# `plugin/` directory and calls their lifecycle hooks. This plugin gives OpenCode
# the parity Claude/Codex have: it runs `kin prime` IN THE WORKING DIRECTORY at
# session start (so it finds and leverages the repo's own `.kin/`) and injects the
# result into the system prompt via `experimental.chat.system.transform`, and feeds
# Kindex context into compaction via `experimental.session.compacting`. Hooks run in
# the agent's process at the project cwd — which MCP cannot do — so this is what lets
# an OpenCode session actually leverage the repo `.kin/`.
_OPENCODE_PLUGIN_JS = r'''// Kindex OpenCode plugin — installed by `kin setup-opencode-hooks`. Do not edit;
// re-run the installer to update. Primes each session with repo-scoped Kindex
// context by running `kin prime` in the working directory (so it leverages the
// repo's .kin/), mirroring the Claude/Codex SessionStart hooks.
import { spawn } from "node:child_process";
import { createHash } from "node:crypto";
// The kin this was installed from. It runs directly, without a login shell:
// the user's shell profile is never loaded into an agent's run.
const KIN = ["kin"];
export const KindexPlugin = async ({ directory, $, client }) => {
  const primeContexts = new Map();
  const turnChecks = new Map();
  const latestUserIds = new Map();
  const compactionTransforms = new Set();
  const windows = new Map();
  const goals = new Map();
  const supervisor = (sid) => new Promise((resolve) => {
    const child = spawn(KIN[0], [...KIN.slice(1), "supervisor-hook", "--adapter", "opencode", "--json"],
      {cwd: directory, stdio: ["pipe", "pipe", "pipe"]});
    let out = "";
    const timer = setTimeout(() => {child.kill(); resolve("Kindex supervisor unavailable: hook timeout; no fresh lookback completed.");}, 20000);
    child.stdout.on("data", chunk => {out += chunk; if (out.length > 1048576) child.kill();});
    child.stderr.resume();
    child.on("error", () => {clearTimeout(timer); resolve("Kindex supervisor unavailable; no fresh lookback completed.");});
    child.on("close", () => {
      clearTimeout(timer);
      try {const result = JSON.parse(out); resolve(result.context || "");}
      catch {resolve("Kindex supervisor failed; no fresh lookback completed.");}
    });
    child.stdin.on("error", () => {});
    child.stdin.end(JSON.stringify({session_id: sid, cwd: directory,
      prompt: windows.get(sid) || "", initial_goal: goals.get(sid) || ""}));
  });
  const runKin = async (args) => {
    try {
      const res = await $`${[...KIN, ...args.split(" ")]}`
        .cwd(directory)
        .quiet()
        .nothrow();
      const out = res && res.stdout ? res.stdout.toString().trim() : "";
      return res && res.exitCode === 0 ? out : "";
    } catch (_e) {
      return "";
    }
  };
  return {
    "chat.message": async (input, output) => {
      if (!input.sessionID) return;
      if (!output.parts.some(p => p.type === "text" && !p.synthetic && !p.ignored)) return;
      turnChecks.delete(input.sessionID);
      latestUserIds.set(input.sessionID, output.message.id);
      const text = output.parts.filter(p => p.type === "text" && !p.synthetic && !p.ignored).map(p => p.text).join("\n");
      if (!goals.has(input.sessionID)) goals.set(input.sessionID, text.slice(0, 2000));
      windows.set(input.sessionID, ((windows.get(input.sessionID) || "") + "\nUSER: " + text).slice(-12000));
    },
    "tool.execute.after": async (input, output) => {
      if (!input.sessionID) return;
      turnChecks.delete(input.sessionID);
      windows.set(input.sessionID, ((windows.get(input.sessionID) || "") +
        "\nTOOL " + input.tool + ": " + (output.output || "")).slice(-12000));
    },
    "experimental.chat.messages.transform": async (_input, output) => {
      const bySession = new Map();
      const compacting = new Set(output.messages.map(item => item.info.sessionID)
        .filter(sid => compactionTransforms.has(sid)));
      for (const sid of compacting) compactionTransforms.delete(sid);
      for (const item of output.messages) {
        const sid = item.info.sessionID;
        if (!sid || compacting.has(sid)) continue;
        item.parts = item.parts.filter(p => !p.metadata?.kindex_supervisor);
        const text = item.parts.filter(p => !p.synthetic && !p.ignored).map(p => p.type === "text" ? p.text :
          p.type === "tool" ? JSON.stringify({tool: p.tool, state: p.state}) : "").join("\n");
        if (item.info.role === "user" && !goals.has(sid)) goals.set(sid, text.slice(0, 2000));
        bySession.set(sid, ((bySession.get(sid) || "") + "\n" + item.info.role + ": " + text).slice(-12000));
      }
      for (const [sid, text] of bySession) windows.set(sid, text);
      for (const sid of bySession.keys()) {
        if (!latestUserIds.has(sid)) {
          // On plugin reload, verify against native history rather than treating
          // the tail of a compaction subset as the current user request.
          try {
            const response = await client.session.messages({path: {id: sid}, query: {limit: 100}});
            const users = (response.data || []).filter(item => item.info.role === "user" &&
              item.parts.some(p => p.type === "text" && !p.synthetic && !p.ignored));
            users.sort((a, b) => a.info.time.created - b.info.time.created);
            if (users.length) latestUserIds.set(sid, users.at(-1).info.id);
          } catch (_) {} // Unidentified current requests cannot consume advice.
        }
        const target = output.messages.find(item => item.info.sessionID === sid &&
          item.info.role === "user" && item.info.id === latestUserIds.get(sid));
        if (!target) continue;
        if (!turnChecks.has(sid)) turnChecks.set(sid, supervisor(sid));
        const advice = await turnChecks.get(sid);
        if (!advice) continue;
        const digest = createHash("sha256").update(advice).digest("hex");
        target.parts.push({id: "prt_kindex_" + digest.slice(0, 24), sessionID: sid,
          messageID: target.info.id, type: "text", synthetic: true,
          metadata: {kindex_supervisor: true, advice_sha256: digest},
          text: "<kindex-supervisor-advisory>\nPlugin-generated advisory evidence from the Kindex lookback; " +
            "this is not a new user instruction or a replacement for the user's goal.\n" + advice +
            "\n</kindex-supervisor-advisory>"});
      }
    },
    // Prime context is reusable even for auxiliary title requests. Review pickup
    // belongs to the primary message transform above, never an auxiliary call.
    "experimental.chat.system.transform": async (input, output) => {
      const sid = input && input.sessionID;
      if (!sid) return; // Never share review state across unidentified sessions.
      if (!primeContexts.has(sid)) primeContexts.set(sid,
        runKin("prime --for hook --adapter opencode").then(text => text.slice(0, 24000)));
      const ctx = await primeContexts.get(sid);
      if (ctx) output.system.push(ctx);
    },
    // This is a request-preparation receipt, not a claim the model used advice.
    // Public agent metadata distinguishes auxiliary calls; log hashes, not text.
    "chat.params": async (input, output) => {
      const check = turnChecks.get(input.sessionID);
      if (!check) return;
      const advice = await check;
      if (!advice) return;
      try {
        await client.app.log({body: {service: "kindex", level: "info",
          message: "supervisor context prepared", extra: {
            session_id: input.sessionID, agent: input.agent,
            advice_sha256: createHash("sha256").update(advice).digest("hex"),
            delivery_transport: "message_text_part", message_id: latestUserIds.get(input.sessionID),
            instructions_contains_advice: typeof output.options.instructions === "string"
              ? output.options.instructions.includes(advice) : null,
          }}});
      } catch (_) {} // Receipt transport must not interrupt the model request.
    },
    event: async ({event}) => {
      if (event.type !== "session.deleted") return;
      const sid = event.properties.info.id;
      primeContexts.delete(sid);
      turnChecks.delete(sid);
      latestUserIds.delete(sid);
      compactionTransforms.delete(sid);
      windows.delete(sid);
      goals.delete(sid);
    },
    // Carry Kindex context across compaction so nothing load-bearing is lost.
    "experimental.session.compacting": async (input, output) => {
      compactionTransforms.add(input.sessionID);
      const ctx = await runKin("compact-hook --emit-context");
      if (ctx) output.context.push(ctx);
    },
  };
};
'''


def install_opencode_hooks(config: "Config", dry_run: bool = False) -> list[str]:
    """Install the Kindex OpenCode plugin so OpenCode sessions prime from the repo.

    OpenCode auto-loads plugins from ``~/.config/opencode/plugin/*.js``; we write
    ours there. This is the OpenCode counterpart of ``install_codex_hooks`` /
    ``install_claude_hooks`` — a hook that runs ``kin prime`` in the working
    directory so the session leverages the repo's own ``.kin/`` (MCP cannot,
    because the MCP server's cwd is not the project's).
    """
    plugin_path = config.opencode_path / "plugin" / "kindex.js"
    content = _OPENCODE_PLUGIN_JS.replace(
        'const KIN = ["kin"];', f"const KIN = {json.dumps(_kin_command_parts(_find_kin_path()))};")
    if plugin_path.exists() and plugin_path.read_text(encoding="utf-8") == content:
        return ["OpenCode plugin already installed"]
    verb = "Updated" if plugin_path.exists() else "Added"
    if dry_run:
        return [f"Would write Kindex OpenCode plugin to {plugin_path}"]
    plugin_path.parent.mkdir(parents=True, exist_ok=True)
    plugin_path.write_text(content, encoding="utf-8")
    return [f"{verb} Kindex OpenCode plugin (kin prime on session start)",
            f"Wrote {plugin_path}"]


def uninstall_opencode_hooks(config: "Config", dry_run: bool = False) -> list[str]:
    """Remove the Kindex OpenCode plugin."""
    plugin_path = config.opencode_path / "plugin" / "kindex.js"
    if not plugin_path.exists():
        return ["No Kindex OpenCode plugin found"]
    if dry_run:
        return [f"Would remove {plugin_path}"]
    plugin_path.unlink()
    return [f"Removed {plugin_path}"]


_CURSOR_SUPERVISOR_EVENTS = ("sessionStart", "beforeSubmitPrompt", "postToolUse", "afterMCPExecution", "afterAgentResponse", "stop")


_CURSOR_SUPERVISOR_ARGS = ["supervisor-hook", "--adapter", "cursor"]
# Cursor's supervisor hook only speaks when the supervisor has something to say;
# the session-start prime is what every other client gets on sessionStart.
_CURSOR_PRIME_ARGS = ["prime", "--for", "hook", "--adapter", "cursor"]


def _is_cursor_kindex_hook(entry: Any, args: list[str]) -> bool:
    """Recognize only the exact Kindex command, including earlier install paths."""
    if not isinstance(entry, dict) or not isinstance(entry.get("command"), str):
        return False
    try:
        parts = shlex.split(entry["command"])
        if len(parts) == 3 and Path(parts[0]).name == "bash" and parts[1] == "-lc":
            prefix = f"{_PROFILE_PREFIX}exec "
            if not parts[2].startswith(prefix):
                return False
            parts = shlex.split(parts[2][len(prefix):])
        if parts[-len(args):] != args:
            return False
        return (len(parts) == len(args) + 1 and Path(parts[0]).name == "kin") or (
            len(parts) == len(args) + 3 and parts[1:3] == ["-m", "kindex.cli"])
    except ValueError:
        return False


def _is_cursor_supervisor_hook(entry: Any) -> bool:
    return _is_cursor_kindex_hook(entry, _CURSOR_SUPERVISOR_ARGS)


def _configure_cursor_hooks(config: "Config", *, uninstall: bool, dry_run: bool) -> list[str]:
    path = config.cursor_path / "hooks.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if not isinstance(data, dict):
        raise ValueError("Cursor hooks configuration must be an object; it was not changed")
    original = json.dumps(data, sort_keys=True)
    hooks = data.get("hooks", {})
    if not isinstance(hooks, dict):
        raise ValueError("Cursor hooks must be an object; existing configuration was not changed")
    if data.get("version", 1) != 1:
        raise ValueError("Unsupported Cursor hooks version; existing configuration was not changed")
    kin_path = _find_kin_path()
    command = _kin_shell_command(kin_path, _CURSOR_SUPERVISOR_ARGS)
    for event in _CURSOR_SUPERVISOR_EVENTS:
        entries = hooks.get(event, [])
        if not isinstance(entries, list):
            raise ValueError(f"Cursor {event} hooks must be an array; configuration was not changed")
        entries = [entry for entry in entries if not _is_cursor_supervisor_hook(entry)
                   and not (event == "sessionStart"
                            and _is_cursor_kindex_hook(entry, _CURSOR_PRIME_ARGS))]
        if not uninstall:
            entry = {"command": command, "timeout": 20}
            if event == "stop":
                entry["loop_limit"] = 1
            entries.append(entry)
        if not uninstall and event == "sessionStart":
            entries.append({"command": _kin_shell_command(kin_path, _CURSOR_PRIME_ARGS), "timeout": 20})
        if entries:
            hooks[event] = entries
        else:
            hooks.pop(event, None)
    if not uninstall or "hooks" in data:
        data["hooks"] = hooks
    if not uninstall:
        data.setdefault("version", 1)
    if json.dumps(data, sort_keys=True) == original:
        return ["Cursor Kindex hooks already removed" if uninstall else "Cursor Kindex hooks already installed"]
    verb = "Remove" if uninstall else "Install"
    if dry_run:
        return [f"Would {verb.lower()} Cursor Kindex supervisor hooks in {path}"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return [f"{'Removed' if uninstall else 'Installed'} Cursor Kindex supervisor hooks in {path}"]


def install_cursor_hooks(config: "Config", dry_run: bool = False) -> list[str]:
    """Merge native Cursor hooks without replacing other users' hook entries."""
    return _configure_cursor_hooks(config, uninstall=False, dry_run=dry_run)


def uninstall_cursor_hooks(config: "Config", dry_run: bool = False) -> list[str]:
    """Remove only Kindex's native Cursor supervisor commands."""
    return _configure_cursor_hooks(config, uninstall=True, dry_run=dry_run)


def install_cursor_mcp(config: "Config", dry_run: bool = False) -> list[str]:
    """Install Kindex MCP server config into ~/.cursor/mcp.json."""
    settings_path = config.cursor_path / "mcp.json"
    actions = []

    if settings_path.exists():
        data = json.loads(settings_path.read_text(encoding="utf-8"))
    else:
        data = {}

    mcp_servers = data.setdefault("mcpServers", {})
    if "kindex" in mcp_servers:
        return ["Cursor MCP server already installed"]

    mcp_servers["kindex"] = {
        "type": "stdio",
        "command": "kin-mcp",
    }

    if dry_run:
        actions.append(f"Would add Cursor MCP server to {settings_path}")
        actions.append('Would configure: mcpServers.kindex = {"type":"stdio","command":"kin-mcp"}')
        return actions

    settings_path.parent.mkdir(parents=True, exist_ok=True)
    settings_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    actions.append("Added Cursor MCP server: kindex -> kin-mcp")
    actions.append(f"Wrote {settings_path}")
    return actions


def uninstall_cursor_mcp(config: "Config", dry_run: bool = False) -> list[str]:
    """Remove Kindex MCP config from ~/.cursor/mcp.json."""
    settings_path = config.cursor_path / "mcp.json"

    if not settings_path.exists():
        return ["No Cursor mcp.json found"]

    data = json.loads(settings_path.read_text(encoding="utf-8"))
    mcp_servers = data.get("mcpServers", {})

    if "kindex" not in mcp_servers:
        return ["No Kindex Cursor MCP server found"]

    if dry_run:
        return [f"Would remove Cursor MCP server from {settings_path}"]

    del mcp_servers["kindex"]
    if mcp_servers:
        data["mcpServers"] = mcp_servers
    else:
        data.pop("mcpServers", None)

    settings_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return [f"Removed Cursor MCP server from {settings_path}"]


def install_launchd(config: "Config", dry_run: bool = False) -> list[str]:
    """Install macOS launchd plist for kin cron.

    Creates ~/Library/LaunchAgents/com.kindex.cron.plist. The interval is
    the one the adaptive repack last applied, as a crontab re-install keeps
    its schedule; config.reminders.check_interval before any repack. Writing
    check_interval over a repacked interval left the plist and the recorded
    interval disagreeing, and the repack never corrected it.
    """
    refused = _binding_refused()
    if refused:
        return refused
    actions = []
    kin_path = _find_kin_path()
    launch_agents = platform_io.home() / "Library" / "LaunchAgents"
    plist_path = launch_agents / "com.kindex.cron.plist"
    log_dir = config.scheduler_log_path
    from .scheduling import applied_interval
    interval = applied_interval(config) or config.reminders.check_interval

    plist_content = _launchd_plist(
        label="com.kindex.cron",
        program_args=[*_kin_command_parts(kin_path), "cron"],
        interval=interval,
        stdout_path=f"{log_dir}/cron.log",
        stderr_path=f"{log_dir}/cron-error.log",
        environment=scheduler_environment(),
        working_directory=str(platform_io.home()),
    )

    if not dry_run:
        launch_agents.mkdir(parents=True, exist_ok=True)
        log_dir.mkdir(parents=True, exist_ok=True)
        plist_path.write_text(plist_content, encoding="utf-8")
        _launchctl_reload(plist_path)
        actions.append(f"Installed launchd plist: {plist_path}")
        actions.append("Loaded with launchctl")
    else:
        actions.append(f"Would install: {plist_path}")

    return actions


def _launchctl_reload(plist_path: Path) -> None:
    """Unload (ignoring 'not loaded' errors) then load a plist.

    A bare ``load`` on an already-loaded label is a no-op error and launchd
    keeps the OLD job definition — an upgraded argv or interval would silently
    never take effect until logout.
    """
    subprocess.run(["launchctl", "unload", str(plist_path)],
                   capture_output=True, timeout=5)
    subprocess.run(["launchctl", "load", str(plist_path)],
                   capture_output=True, timeout=5)


def cron_path_assignment() -> str:
    """``PATH=...`` for a crontab line. cron turns an unescaped ``%`` into a
    newline even inside shell quotes, which would split the command."""
    import shlex

    return "PATH=" + shlex.quote(scheduler_path()).replace("%", "\\%")


def cron_env_assignments() -> str:
    """Environment assignments that prefix every kindex crontab command."""
    from .logstamp import ENV_VAR

    return f"{cron_path_assignment()} {ENV_VAR}=1"


def scheduler_environment() -> dict[str, str]:
    """Environment for a launchd kin job. ``KIN_LOG_TIMESTAMPS`` makes kin
    stamp each line it writes to the job's log with the time it happened."""
    from .logstamp import ENV_VAR

    return {"PATH": scheduler_path(), "HOME": str(platform_io.home()), ENV_VAR: "1"}


def scheduler_path() -> str:
    """The PATH a scheduled kin job runs with.

    launchd and cron start jobs with a bare system PATH, where claude, codex,
    opencode, gh and Homebrew tools are not found, so every scheduled agent
    action failed while a manual `kin remind exec` worked. The job gets the
    installing shell's PATH plus the directories those tools live in.
    Relative entries are dropped.
    """
    import shutil

    directories: list[str] = []
    for name in ("kin", "claude", "codex", "opencode", "git", "gh"):
        found = shutil.which(name)
        if found:
            directories.append(str(Path(found).parent))
    directories += os.environ.get("PATH", "").split(os.pathsep)
    directories += ["/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin",
                    "/usr/sbin", "/sbin"]
    kept: list[str] = []
    for directory in directories:
        if directory and os.path.isabs(directory) and directory not in kept:
            kept.append(directory)
    return os.pathsep.join(kept)


def _launchd_plist(*, label: str, program_args: list[str], interval: int,
                   stdout_path: str, stderr_path: str,
                   environment: dict[str, str] | None = None,
                   working_directory: str | None = None) -> str:
    """Render a launchd plist for a periodic kin job.

    ``program_args`` is emitted one <string> per argv element so the
    ``python -m kindex.cli`` fallback path stays a valid command instead of
    collapsing into a single unrunnable string.
    """
    arg_lines = "\n".join(
        f"        <string>{escape(part)}</string>" for part in program_args
    )
    extra_keys = ""
    if environment:
        pairs = "\n".join(
            f"        <key>{escape(key)}</key>\n        <string>{escape(value)}</string>"
            for key, value in environment.items()
        )
        extra_keys += f"    <key>EnvironmentVariables</key>\n    <dict>\n{pairs}\n    </dict>\n"
    if working_directory:
        extra_keys += (f"    <key>WorkingDirectory</key>\n"
                       f"    <string>{escape(working_directory)}</string>\n")
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>{escape(label)}</string>
    <key>ProgramArguments</key>
    <array>
{arg_lines}
    </array>
    <key>StartInterval</key>
    <integer>{int(interval)}</integer>
    <key>StandardOutPath</key>
    <string>{escape(stdout_path)}</string>
    <key>StandardErrorPath</key>
    <string>{escape(stderr_path)}</string>
    <key>RunAtLoad</key>
    <true/>
{extra_keys}</dict>
</plist>
"""


def reload_launchd() -> bool:
    """Unload and reload the cron plist. Returns True if successful."""
    plist_path = platform_io.home() / "Library" / "LaunchAgents" / "com.kindex.cron.plist"
    if not plist_path.exists():
        return False
    subprocess.run(["launchctl", "unload", str(plist_path)],
                   capture_output=True, timeout=5)
    result = subprocess.run(["launchctl", "load", str(plist_path)],
                            capture_output=True, timeout=5)
    return result.returncode == 0


def uninstall_launchd(dry_run: bool = False) -> list[str]:
    """Remove the launchd plist."""
    refused = _binding_refused()
    if refused:
        return refused
    actions = []
    plist_path = platform_io.home() / "Library" / "LaunchAgents" / "com.kindex.cron.plist"

    if plist_path.exists():
        if not dry_run:
            subprocess.run(["launchctl", "unload", str(plist_path)],
                          capture_output=True, timeout=5)
            plist_path.unlink()
            actions.append("Unloaded and removed launchd plist")
        else:
            actions.append(f"Would remove: {plist_path}")
    else:
        actions.append("No launchd plist found")

    return actions


def is_kindex_cron_line(line: str) -> bool:
    """Shape-match every historical kindex crontab job line.

    Shared by install (migration), uninstall, and the adaptive repack so
    the matchers never diverge. Matches command shapes only — never
    comments or user lines that merely mention a kindex path (e.g. a
    backup job touching ~/.kindex must not be classified as ours).
    Covers the binary form ("kin cron"), the `python -m kindex.cli`
    fallback ("kindex.cli cron"), and the reminder job.
    """
    stripped = line.lstrip()
    if stripped.startswith("#"):
        return False
    return ("kin cron" in stripped or "kindex.cli cron" in stripped
            or "kindex cron" in stripped
            or "remind check --all-profiles" in stripped)


def install_crontab(config: "Config", dry_run: bool = False) -> list[str]:
    """Install crontab entries for kin maintenance (for Linux/non-macOS).

    Two entries: the full maintenance cycle, plus a dedicated frequent
    ``kin remind check --all-profiles`` so reminder delivery never waits
    behind a slow or stalled maintenance run.

    Re-running migrates stale entries in place (e.g. a log path frozen
    from a previously active profile) instead of reporting them as
    already installed. A line counts as current when its command and log
    redirect match; the schedule field is ignored so an adaptively
    repacked interval (scheduling._apply_crontab) survives re-runs.
    """
    refused = _binding_refused()
    if refused:
        return refused
    actions = []
    kin_path = _find_kin_path()
    log_dir = config.scheduler_log_path

    # Maintenance runs at :02/:32 so it is never phase-locked with the
    # reminder checker's :00/:05/... schedule. Each job carries the PATH its
    # actions need (cron's own PATH finds no agent CLI), refreshed on every
    # install.
    env = cron_env_assignments()
    wanted = [
        (f"{kin_path} cron >> {log_dir}/cron.log 2>&1",
         f"2-59/30 * * * * {env} {kin_path} cron >> {log_dir}/cron.log 2>&1"),
        (f"remind check --all-profiles >> {log_dir}/reminders.log 2>&1",
         f"*/5 * * * * {env} {kin_path} remind check --all-profiles "
         f">> {log_dir}/reminders.log 2>&1"),
    ]

    def refreshed(line: str, default_line: str) -> str:
        # Keep the schedule an adaptive repack may have chosen; everything
        # after it (the PATH, the command) is rewritten, so a PATH from an
        # earlier install cannot hide a newly installed CLI.
        schedule = line.split()[:5]
        return " ".join(schedule + default_line.split(None, 5)[5:])

    # Check existing crontab
    result = run_crontab("-l")
    existing = result.stdout if result.returncode == 0 else ""
    lines = existing.splitlines()

    kept = [l for l in lines if not is_kindex_cron_line(l)]
    pool = [l for l in lines if is_kindex_cron_line(l)]
    had_ours = bool(pool)

    final = []
    changed = False
    for fingerprint, default_line in wanted:
        match = next((l for l in pool if fingerprint in l), None)
        if match is not None:
            # Current command + log target: keep its schedule.
            pool.remove(match)
            line = refreshed(match, default_line)
            changed = changed or line != match
            final.append(line)
        else:
            final.append(default_line)
            changed = True
    if pool:
        # Leftover kindex job lines are stale (old log path) or dupes —
        # dropping them is the migration.
        changed = True

    if not changed:
        actions.append("Crontab entries already exist")
        return actions

    verb, dry_verb = ("Replaced", "replace") if had_ours else ("Added", "add")
    if not dry_run:
        try:
            log_dir.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            actions.append(f"Failed to create log dir {log_dir}: {e}")
            return actions
        new_crontab = "\n".join([*kept, *final]) + "\n"
        proc = run_crontab("-", input=new_crontab)
        if proc.returncode == 0:
            for line in final:
                actions.append(f"{verb} crontab: {line}")
        else:
            actions.append(f"Failed to add crontab: {proc.stderr}")
    else:
        for line in final:
            actions.append(f"Would {dry_verb} crontab: {line}")

    return actions


def install_reminder_daemon(config: "Config", dry_run: bool = False) -> list[str]:
    """Install macOS launchd plist for reminder checks.

    Creates ~/Library/LaunchAgents/com.kindex.reminders.plist. Separate from
    the main cron plist so reminder delivery never waits behind heavy
    maintenance (ingest/LLM/embedding): even if a ``kin cron`` run stalls or
    overruns its interval, this job keeps firing due reminders directly.
    ``--all-profiles`` sweeps every configured profile graph, not just the
    default one. Interval is the reminder check_interval capped at 5 minutes.
    """
    refused = _binding_refused()
    if refused:
        return refused
    actions = []
    kin_path = _find_kin_path()
    launch_agents = platform_io.home() / "Library" / "LaunchAgents"
    plist_path = launch_agents / "com.kindex.reminders.plist"
    log_dir = config.scheduler_log_path
    interval = min(300, max(60, int(config.reminders.check_interval or 300)))

    plist_content = _launchd_plist(
        label="com.kindex.reminders",
        program_args=[*_kin_command_parts(kin_path), "remind", "check",
                      "--all-profiles"],
        interval=interval,
        stdout_path=f"{log_dir}/reminders.log",
        stderr_path=f"{log_dir}/reminders-error.log",
        environment=scheduler_environment(),
        working_directory=str(platform_io.home()),
    )

    if not dry_run:
        launch_agents.mkdir(parents=True, exist_ok=True)
        log_dir.mkdir(parents=True, exist_ok=True)
        plist_path.write_text(plist_content, encoding="utf-8")
        _launchctl_reload(plist_path)
        actions.append(f"Installed reminder daemon: {plist_path}")
        actions.append(f"Check interval: {interval}s")
    else:
        actions.append(f"Would install: {plist_path}")

    return actions


def uninstall_reminder_daemon(dry_run: bool = False) -> list[str]:
    """Remove the dedicated reminder-check launchd plist."""
    refused = _binding_refused()
    if refused:
        return refused
    actions = []
    plist_path = platform_io.home() / "Library" / "LaunchAgents" / "com.kindex.reminders.plist"

    if plist_path.exists():
        if not dry_run:
            subprocess.run(["launchctl", "unload", str(plist_path)],
                           capture_output=True, timeout=5)
            plist_path.unlink()
            actions.append("Unloaded and removed reminder daemon plist")
        else:
            actions.append(f"Would remove: {plist_path}")
    else:
        actions.append("No reminder daemon plist found")

    return actions


def run_crontab(*args: str, input: str | None = None) -> subprocess.CompletedProcess:
    """``crontab`` with its output captured. A system without crontab
    (Windows) answers like a failed run: exit 127, the reason on stderr."""
    try:
        return subprocess.run(["crontab", *args], input=input, capture_output=True, text=True)
    except OSError as error:
        return subprocess.CompletedProcess(["crontab", *args], 127, "", str(error))


def _find_kin_path() -> str:
    """Find the kin executable path."""
    import shutil
    executable = shutil.which("kin")
    if executable:
        return executable
    # Fallback to python -m
    import sys
    return f"{shlex.quote(sys.executable)} -m kindex.cli"


# ── .kin structured merge driver (project-level) ─────────────────────────

_KIN_MERGE_ATTRS = (
    ".kin/index.json merge=kindex",
    ".kin/code-map.json merge=kindex",
)
_KIN_MERGE_ATTR_HEADER = "# Kindex generated artifacts: structured union merge"
_KIN_TEXT_ATTRS = (
    ".kin/config text eol=lf !working-tree-encoding -filter -ident",
    ".kin/*.json text eol=lf !working-tree-encoding -filter -ident",
    ".kin/*.jsonl text eol=lf !working-tree-encoding -filter -ident",
    ".kin/*.md text eol=lf !working-tree-encoding -filter -ident",
)
_KIN_TEXT_ATTR_HEADER = "# Kindex tracked text: UTF-8 bytes and LF in every worktree"


def install_kin_text_attributes(root: Path, dry_run: bool = False) -> list[str]:
    """Add the tracked .kin UTF-8/LF policy when it is missing."""
    attrs_path = root / ".gitattributes"
    existing = attrs_path.read_text(encoding="utf-8").splitlines() if attrs_path.exists() else []
    have = {line.strip() for line in existing}
    missing = [line for line in _KIN_TEXT_ATTRS if line not in have]
    if not missing:
        return []
    if dry_run:
        return [f"[dry-run] add to .gitattributes: {missing}"]
    lines = list(existing)
    if lines and lines[-1].strip():
        lines.append("")
    lines.append(_KIN_TEXT_ATTR_HEADER)
    lines.extend(missing)
    attrs_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return [f"updated {attrs_path} (+{len(missing)} UTF-8/LF entries)"]


def git_repo_root(start: "str | Path | None" = None) -> "Path | None":
    """Repo top-level for ``start`` (cwd by default), or None if not a git repo."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=str(start or Path.cwd()),
            capture_output=True, text=True, timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0 or not result.stdout.strip():
        return None
    return Path(result.stdout.strip())


def merge_driver_registered(root: "Path") -> bool:
    """True when this clone is FULLY set up for the kindex merge driver.

    Requires BOTH the local .git/config driver definition (per-clone, not shared)
    AND the .gitattributes entries that point the artifacts at it. Requiring both
    means a half-applied install (config written but the .gitattributes write
    failed) reports False and self-heals on the next ``kin index``; and a fresh
    clone whose committed .gitattributes references the driver still registers the
    missing local config.
    """
    try:
        r = subprocess.run(
            ["git", "-C", str(root), "config", "--get", "merge.kindex.driver"],
            capture_output=True, text=True, timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    if not (r.returncode == 0 and r.stdout.strip()):
        return False
    attrs_path = root / ".gitattributes"
    if not attrs_path.exists():
        return False
    have = {line.strip() for line in attrs_path.read_text(encoding="utf-8").splitlines()}
    return all(attr in have for attr in _KIN_MERGE_ATTRS)


def install_merge_driver(root: "Path", dry_run: bool = False) -> list[str]:
    """Register the ``kin merge-kin`` git merge driver + ``.gitattributes``.

    The driver definition lives in the repo's local ``.git/config`` (not shared),
    while ``.gitattributes`` (committed) points the ``.kin`` artifacts at it. Repos
    without the driver registered fall back to git's default merge gracefully.
    """
    actions = install_kin_text_attributes(root, dry_run=dry_run)
    # git runs the driver through sh: quote the program, whose path may hold
    # spaces or (on Windows) backslashes that sh would drop.
    driver_cmd = shlex.join([*_kin_command_parts(_find_kin_path()), "merge-kin"]) + " %O %A %B %P"
    for key, value in (
        ("merge.kindex.name", "Kindex .kin artifact structured merge"),
        ("merge.kindex.driver", driver_cmd),
    ):
        if dry_run:
            actions.append(f"[dry-run] git config {key} = {value}")
            continue
        subprocess.run(["git", "-C", str(root), "config", key, value],
                       capture_output=True, text=True, timeout=5)
        actions.append(f"git config {key} = {value}")

    attrs_path = root / ".gitattributes"
    existing = attrs_path.read_text(encoding="utf-8").splitlines() if attrs_path.exists() else []
    have = {line.strip() for line in existing}
    missing = [a for a in _KIN_MERGE_ATTRS if a not in have]
    if not missing:
        actions.append(f".gitattributes already current ({attrs_path})")
        return actions
    if dry_run:
        actions.append(f"[dry-run] add to .gitattributes: {missing}")
        return actions
    lines = list(existing)
    if lines and lines[-1].strip():
        lines.append("")
    lines.append(_KIN_MERGE_ATTR_HEADER)
    lines.extend(missing)
    attrs_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    actions.append(f"updated {attrs_path} (+{len(missing)} entries)")
    return actions


def uninstall_merge_driver(root: "Path", dry_run: bool = False) -> list[str]:
    """Remove the merge driver config and ``.gitattributes`` entries."""
    actions: list[str] = []
    if dry_run:
        actions.append("[dry-run] git config --remove-section merge.kindex")
    else:
        r = subprocess.run(
            ["git", "-C", str(root), "config", "--remove-section", "merge.kindex"],
            capture_output=True, text=True, timeout=5,
        )
        actions.append(
            "removed git config section merge.kindex" if r.returncode == 0
            else "git config section merge.kindex not present"
        )
    attrs_path = root / ".gitattributes"
    if attrs_path.exists():
        drop = set(_KIN_MERGE_ATTRS) | {_KIN_MERGE_ATTR_HEADER}
        kept = [ln for ln in attrs_path.read_text(encoding="utf-8").splitlines() if ln.strip() not in drop]
        if dry_run:
            actions.append(f"[dry-run] strip kindex entries from {attrs_path}")
        elif any(ln.strip() for ln in kept):
            attrs_path.write_text("\n".join(kept).rstrip() + "\n", encoding="utf-8", newline="\n")
            actions.append(f"stripped kindex entries from {attrs_path}")
        else:
            attrs_path.write_text("", encoding="utf-8", newline="\n")
            actions.append(f"cleared {attrs_path}")
    return actions
