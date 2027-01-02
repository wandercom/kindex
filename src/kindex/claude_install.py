"""Selectable Claude adapters with handler-level, recorded ownership.

Modern assets never import or invoke the shell-hook adapter. The default remains
legacy during the early-access transition; switching is explicit and reversible.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import shlex
import shutil
import subprocess
import os
import tempfile


def _atomic_json(path: Path, value: dict) -> None:
    import os
    import tempfile
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".kindex-install-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(json.dumps(value, indent=2) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)

# The release this plugin was last type-checked and validated against.
QUALIFIED_CLAUDE_VERSION = "2.1.288"
# Mods (function hooks) ship enabled from this release. The API is still early
# access and moves between releases, so a newer host is accepted only when its
# own `claude plugin validate` accepts the plugin, never on the number alone.
MODS_RELEASE = (2, 1, 287)
# The early-access release that needs CLAUDE_CODE_ENABLE_FUNCTION_HOOKS=1.
EARLY_ACCESS_VERSION = "2.1.274"


def _version_tuple(version: str) -> tuple[int, ...]:
    try:
        return tuple(int(part) for part in version.split("."))
    except ValueError:
        return ()


def _claude_version(claude: str) -> str:
    return subprocess.run([claude, "--version"], capture_output=True, text=True,
                          timeout=10, check=True).stdout.split()[0]


def check_claude_host(claude: str, version: str, assets: Path,
                      otherwise: str = "use --mode legacy") -> bool:
    """Refuse a Claude Code host that would not load the plugin.

    Returns whether the host needs the early-access activation setting.
    """
    if version == EARLY_ACCESS_VERSION:
        return True
    if _version_tuple(version) < MODS_RELEASE:
        raise ValueError(f"Claude Code {version} predates mods ({'.'.join(map(str, MODS_RELEASE))}); "
                         f"update Claude Code or {otherwise}")
    checked = subprocess.run([claude, "plugin", "validate", str(assets)], capture_output=True,
                             text=True, timeout=60)
    if checked.returncode != 0:
        detail = (checked.stdout + checked.stderr).strip().splitlines()[-5:]
        raise ValueError(f"Claude Code {version} refuses the Kindex plugin; {otherwise}: "
                         + " | ".join(detail))
    return False
PLUGIN_NAME = "kindex-modern"
CRIB_PLUGIN_NAME = "kindex-crib"
# The packaged Claude plugin (repo root) reaches kin through this shim, which
# runs an installed kin and otherwise lets the hook pass (scripts/claude-plugin/kin).
PACKAGED_PLUGIN_KIN = "${CLAUDE_PLUGIN_ROOT}/scripts/claude-plugin/kin"


def legacy_manifest(config, kin_path: str) -> dict:
    """One command manifest for installs and generated plugin distribution.

    Claude timeouts are seconds, as Codex hook timeouts are.
    """
    from .setup import _kin_shell_command, _kin_stop_hook_command
    def command(args, seconds, stop=False):
        build = _kin_stop_hook_command if stop else _kin_shell_command
        return {"type": "command", "command": build(kin_path, args), "timeout": seconds}
    # The hook must outlive the extraction request (llm.timeout) plus margin,
    # floor 10s.
    compact_timeout = max(10, math.ceil(config.llm.timeout + 4))
    stop = [command(["compact-hook"], compact_timeout, True),
            command(["attention", "reinforce", "--enqueue"], 3, True)]
    if config.reminders.stop_guard_enabled:
        stop.insert(0, command(["stop-guard"], 5, True))
    if config.reminders.dream_on_stop_enabled:
        stop.append(command(["dream", "--detach", "--lightweight"], 3, True))
    items = {
        "SessionStart": [command(["prime", "--for", "hook"], 5)],
        # Claude adds no PreCompact output to the context; the SessionStart
        # it fires after compacting (source "compact") re-primes instead.
        "PreCompact": [command(["compact-hook"], compact_timeout)],
        "UserPromptSubmit": [command(["prompt-check"], 2)],
        "PreToolUse": [command(["attention-hook", "--adapter", "claude", "--event",
                                "PreToolUse", "--deadline-ms", "3500"], 5)],
        "Stop": stop,
    }
    return {event: [{"matcher": "", "hooks": handlers}] for event, handlers in items.items()}


def _known_commands(config, kin_path):
    from .setup import (_kin_shell_command, _kin_stop_hook_command,
                        _profile_hook_command, _profile_stop_hook_command)
    commands = {h["command"] for entries in legacy_manifest(config, kin_path).values()
                for entry in entries for h in entry["hooks"]}
    # Exact historical forms. Unknown wrappers remain visible for manual review;
    # a word such as 'dream' or 'kindex' is never proof of handler ownership.
    historical = ["prime --for hook", "prime --for hook --adapter claude", "prompt-check",
                  "attention-hook --adapter claude --event PreToolUse",
                  "attention-hook --adapter claude --event PreToolUse --deadline-ms 3500",
                  "compact-hook", "compact-hook --emit-context", "stop-guard",
                  "attention reinforce --enqueue", "dream --detach --lightweight",
                  'compact-hook --text "Session ended"']
    # Known prior install locations; never infer ownership from arbitrary paths.
    historical_binaries = ("/opt/homebrew/bin/kin", "/usr/local/bin/kin")
    for args in historical:
        for binary in dict.fromkeys(["kin", kin_path, *historical_binaries]):
            commands.add(f"{binary} {args}")
            for build in (_kin_shell_command, _kin_stop_hook_command,
                          _profile_hook_command, _profile_stop_hook_command):
                commands.add(build(binary, shlex.split(args)))
    commands.update(command.replace("\n", "\\n") for command in list(commands))
    return commands


def unresolved_handlers(data: dict) -> list[str]:
    """Diagnostic only: unknown Kindex-looking wrappers are never auto-deleted."""
    import re
    found = []
    for entries in data.get("hooks", {}).values():
        for entry in entries:
            for handler in entry.get("hooks", []):
                command = handler.get("command", "")
                if re.search(r"(?:^|[\s/])(?:kin(?:[\s-]|$)|kindex[./])", command):
                    found.append(command)
    return found


def remove_owned(data: dict, commands: set[str]) -> int:
    """Remove only exact owned handlers, retaining foreign siblings and metadata."""
    removed = 0
    for event, entries in data.get("hooks", {}).items():
        kept = []
        for entry in entries:
            if not isinstance(entry, dict) or not isinstance(entry.get("hooks"), list):
                kept.append(entry)
                continue
            handlers = []
            for handler in entry["hooks"]:
                if isinstance(handler, dict) and handler.get("type") == "command" and handler.get("command") in commands:
                    removed += 1
                else:
                    handlers.append(handler)
            if handlers:
                kept.append({**entry, "hooks": handlers})
        data["hooks"][event] = kept
    return removed


def _refuse_foreign_plugin(plugin: Path, name: str) -> None:
    manifest_path = plugin / ".claude-plugin" / "plugin.json"
    if plugin.exists() and (not manifest_path.exists() or
                           json.loads(manifest_path.read_text(encoding="utf-8")).get("name") != name):
        raise ValueError(f"Refusing to overwrite an unowned plugin directory: {plugin}")
    if plugin.is_symlink() or (plugin.exists() and any(path.is_symlink() for path in plugin.rglob("*"))):
        raise ValueError("Refusing linked files in installed Kindex plugin")


def _stage_plugin(base: Path, assets: Path, runtime: dict) -> Path:
    """Build outside skills discovery and never update an enabled plugin in
    place. A failed copy leaves its current files intact."""
    base.mkdir(parents=True, exist_ok=True)
    staged = Path(tempfile.mkdtemp(dir=base, prefix=".kindex-plugin-stage-"))
    shutil.copytree(assets, staged, dirs_exist_ok=True)
    # argv is installed data, not executable shell interpolation.
    (staged / "hooks" / "runtime.ts").write_text(
        "export default " + json.dumps(runtime) + ";\n", encoding="utf-8")
    return staged


def _swap_plugin(base: Path, staged: Path, plugin: Path) -> Path | None:
    """Put a staged plugin in place. Returns where the previous one is kept."""
    plugin.parent.mkdir(parents=True, exist_ok=True)
    previous = None
    if plugin.exists():
        backup_root = base / "kindex-adapter-backups"
        backup_root.mkdir(exist_ok=True)
        previous = backup_root / staged.name.removeprefix(".")
        os.replace(plugin, previous)
    try:
        os.replace(staged, plugin)
    except BaseException:
        if previous is not None:
            os.replace(previous, plugin)
        raise
    return previous


def _write_settings(settings: Path, before: bytes | None, data: dict) -> None:
    if (settings.read_bytes() if settings.exists() else None) != before:
        raise ValueError("Claude settings changed during installation; retry after reviewing them")
    if before is not None:
        digest = hashlib.sha256(before).hexdigest()[:12]
        backup = settings.with_name(f"settings.kindex-backup-{digest}.json")
        if not backup.exists():
            shutil.copy2(settings, backup)
    _atomic_json(settings, data)


def install_crib(config, *, dry_run=False, uninstall=False) -> list[str]:
    """Install the /crib_clear mod. It works beside either adapter, so it has
    its own plugin and leaves the adapter's hooks and record alone."""
    from .setup import _find_kin_path, _kin_command_parts
    base = config.claude_path
    settings = base / "settings.json"
    plugin = base / "skills" / CRIB_PLUGIN_NAME
    key = f"{CRIB_PLUGIN_NAME}@skills-dir"
    if settings.is_symlink():
        raise ValueError("Refusing linked Claude integration settings")
    before = settings.read_bytes() if settings.exists() else None
    data = json.loads(before) if before else {}
    if uninstall:
        if not (data.get("enabledPlugins") or {}).get(key):
            return ["/crib_clear is not installed"]
        data["enabledPlugins"][key] = False
        if not dry_run:
            _write_settings(settings, before, data)
        return ["Turned /crib_clear off; its files are kept. Restart Claude Code or run /reload-plugins"]
    claude = shutil.which("claude")
    if not claude:
        raise ValueError(f"/crib_clear requires Claude Code {'.'.join(map(str, MODS_RELEASE))} or newer on PATH")
    version = _claude_version(claude)
    assets = Path(__file__).parent / "claude_crib"
    if check_claude_host(claude, version, assets, "keep using /clear"):
        raise ValueError(f"Claude Code {version} predates mods; update Claude Code or keep using /clear")
    _refuse_foreign_plugin(plugin, CRIB_PLUGIN_NAME)
    actions = [f"Install /crib_clear at {plugin}", "Restart Claude Code or run /reload-plugins to load it"]
    if not dry_run:
        staged = _stage_plugin(base, assets, {"argv": _kin_command_parts(_find_kin_path())})
        previous = _swap_plugin(base, staged, plugin)
        if previous:
            actions.append(f"Previous plugin retained at {previous}")
        if (data.get("enabledPlugins") or {}).get(key) is not True:
            data["enabledPlugins"] = {**(data.get("enabledPlugins") or {}), key: True}
            _write_settings(settings, before, data)
    return actions


def install(config, *, mode="legacy", dry_run=False, uninstall=False,
            retire_commands: list[str] | None = None) -> list[str]:
    from .setup import _find_kin_path
    if mode not in {"legacy", "modern"}:
        raise ValueError("Claude adapter must be legacy or modern")
    base = config.claude_path
    settings = base / "settings.json"
    record_path = base / "kindex-adapter.json"
    if settings.is_symlink() or record_path.is_symlink():
        raise ValueError("Refusing linked Claude integration settings")
    settings_before = settings.read_bytes() if settings.exists() else None
    data = json.loads(settings.read_text(encoding="utf-8")) if settings.exists() else {}
    original_data = json.loads(json.dumps(data))
    record = json.loads(record_path.read_text(encoding="utf-8")) if record_path.exists() else {}
    kin_path = _find_kin_path()
    commands = _known_commands(config, kin_path) | set(record.get("commands", [])) | set(retire_commands or [])
    removed = remove_owned(data, commands)
    actions = [f"Removed {removed} exact Kindex legacy handlers (foreign handlers preserved)"]
    plugin = base / "skills" / PLUGIN_NAME
    staged_plugin = None
    plugin_key = f"{PLUGIN_NAME}@skills-dir"
    if not uninstall and mode == "modern":
        enabled = data.setdefault("enabledPlugins", {})
        enabled[plugin_key] = True
    else:
        # Switch off an entry that exists; a user who never enabled the
        # plugin gets no enabledPlugins key written into their settings.
        enabled = data.get("enabledPlugins") if isinstance(data.get("enabledPlugins"), dict) else {}
        if plugin_key in enabled:
            enabled[plugin_key] = False
    # Known packaged legacy plugin identities only; do not disable unrelated
    # plugin names which happen to contain 'kindex'.
    if mode == "modern" and not uninstall:
        unresolved = unresolved_handlers(data)
        if unresolved:
            raise ValueError("Unrecognized Kindex wrappers remain; inspect and explicitly retire with --retire-command: " + json.dumps(unresolved))
        for name in ("kindex@kindex", "kindex@skills-dir"):
            if name in enabled:
                enabled[name] = False
        claude = shutil.which("claude")
        if not claude:
            raise ValueError(f"Modern adapter requires Claude Code {'.'.join(map(str, MODS_RELEASE))} or newer on PATH")
        version = _claude_version(claude)
        assets = Path(__file__).parent / "claude_modern"
        if check_claude_host(claude, version, assets):
            # Verified on 2.1.263 and 2.1.274: persistent settings env activates modules even
            # when the launching shell does not export the early-access flag.
            data.setdefault("env", {})["CLAUDE_CODE_ENABLE_FUNCTION_HOOKS"] = "1"
        _refuse_foreign_plugin(plugin, PLUGIN_NAME)
        actions.append(f"Install {PLUGIN_NAME} at {plugin}; legacy hooks are not loaded")
        actions.append("Enabled the Kindex mod; restart Claude or run /reload-plugins")
        if not dry_run:
            from .setup import _kin_command_parts
            staged_plugin = _stage_plugin(base, assets, {
                "argv": _kin_command_parts(kin_path),
                "signetExecutable": shutil.which("signet-eval") or "",
            })
    elif not uninstall:
        manifest = legacy_manifest(config, kin_path)
        for event, entries in manifest.items():
            data.setdefault("hooks", {}).setdefault(event, []).extend(entries)
            actions.append(f"Installed {event} Kindex handlers")
        actions.append("Install canonical legacy adapter; modern plugin disabled")
    else:
        actions.append("Disable owned modern plugin; keep its files for recoverable rollback")
    installed = [] if uninstall or mode == "modern" else [
        h["command"] for entries in legacy_manifest(config, kin_path).values()
        for entry in entries for h in entry["hooks"]]
    record = {"schema": 1, "mode": "disabled" if uninstall else mode,
              "commands": installed, "qualified_claude": QUALIFIED_CLAUDE_VERSION}
    if data == original_data:
        actions.append("Selected Kindex adapter already installed")
    if not dry_run:
        base.mkdir(parents=True, exist_ok=True)
        if (settings.read_bytes() if settings.exists() else None) != settings_before:
            raise ValueError("Claude settings changed during installation; retry after reviewing them")
        if staged_plugin is not None:
            previous_plugin = _swap_plugin(base, staged_plugin, plugin)
            if previous_plugin is not None:
                actions.append(f"Previous plugin retained at {previous_plugin}")
        if data != original_data or not settings.exists():
            _write_settings(settings, settings_before, data)
        if not record_path.exists() or json.loads(record_path.read_text(encoding="utf-8")) != record:
            _atomic_json(record_path, record)
    return actions
