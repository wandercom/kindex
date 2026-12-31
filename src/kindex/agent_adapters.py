"""Agent/client adapter helpers for hook protocols and tool payloads."""

from __future__ import annotations

import json
import re
import shlex
from typing import Any, Literal


ADAPTER_ALIASES = {
    "claude": "claude",
    "claude-code": "claude",
    "codex": "codex",
    "gemini": "gemini",
    "gemini-cli": "gemini",
    "opencode": "opencode",
    "open-code": "opencode",
    "cursor": "cursor",
    "grok": "grok",
    "grok-build": "grok",
    "antigravity": "antigravity",
    "ag": "antigravity",
    "plain": "plain",
    "claude-plain": "plain",
}


def hook_project_path(payload: dict, explicit: str | None = None) -> str:
    """Resolve native workspace metadata, independent of a hook's process cwd.

    Antigravity runs global hook commands in its configuration directory and
    sends the real workspace in workspacePaths, launch directory first and each
    --add-dir after it, so the session belongs to the first entry in a Git
    worktree (a launcher's run directory may sit outside Git with its repository
    added), else the first. Other hosts' multiple distinct worktrees require an
    explicit project selection.
    """
    from pathlib import Path
    from .config import resolve_project_root
    selected = explicit or payload.get("cwd") or payload.get("project_path")
    if selected:
        if not isinstance(selected, str) or not Path(selected).is_absolute():
            raise ValueError("Hook project path must be absolute")
        return str(resolve_project_root(selected))
    ordered = payload.get("workspacePaths") or payload.get("workspace_paths")
    paths = ordered or payload.get("workspace_roots")
    if not isinstance(paths, list) or not paths or any(not isinstance(p, str) or not Path(p).is_absolute() for p in paths):
        raise ValueError("Hook requires an explicit workspace path")
    if ordered:
        resolved = [resolve_project_root(path) for path in ordered]
        return str(next((root for root in resolved if (root / ".git").exists()), resolved[0]))
    roots = {str(resolve_project_root(path)) for path in paths}
    if len(roots) != 1:
        raise ValueError("Hook has multiple workspaces; select one explicit project_path")
    return roots.pop()


def normalize_adapter(adapter: str | None) -> str:
    """Return Kindex's canonical client/adapter name."""
    value = (adapter or "plain").strip().lower()
    return ADAPTER_ALIASES.get(value, value)


# Canonical client names Kindex can scope a node to.
ADAPTER_SCOPE_NAMES = frozenset(
    {"claude", "codex", "gemini", "opencode", "cursor", "antigravity", "grok"}
)

# A BARE tag (no `client:`/`agent:` prefix) is treated as a client-scoping signal
# only for coined client names that have no everyday or vendor meaning. Names that
# double as topical subjects — `claude`, `codex`, `gemini`, `cursor`, `grok`, and the
# 2-char `ag` alias — are NOT inferred from a bare tag, because nodes are routinely
# tagged with them for SUBJECT reasons (e.g. a task tagged `gemini` about the Gemini
# API, which a Claude session may well need). Scope a node to one of those clients
# with an explicit `client:<name>` / `agent:<name>` tag instead.
_BARE_SCOPE_NAMES = frozenset({"antigravity", "opencode"})
_SCOPE_TAG_PREFIXES = ("client:", "agent:")


def _iter_tag_strings(tags: Any) -> list[str]:
    """Normalize a tags value (list/tuple/set or comma/space string) to a list."""
    if isinstance(tags, str):
        return [t for t in re.split(r"[\s,]+", tags) if t]
    if isinstance(tags, (list, tuple, set)):
        return [str(t) for t in tags]
    return []


def node_scope_clients(tags: Any) -> set[str]:
    """Canonical client names a node is scoped to via its tags.

    Recognizes explicit `client:<name>` / `agent:<name>` markers (authoritative for
    any known client, alias-resolved) and bare tags for the coined client names in
    `_BARE_SCOPE_NAMES`. Returns an empty set when the node names no client — i.e.
    it is not client-scoped and applies everywhere.
    """
    clients: set[str] = set()
    for raw in _iter_tag_strings(tags):
        tag = raw.strip().lower()
        if not tag:
            continue
        marker = next(
            (tag[len(p):] for p in _SCOPE_TAG_PREFIXES if tag.startswith(p)),
            None,
        )
        if marker is not None:
            norm = normalize_adapter(marker)
            if norm in ADAPTER_SCOPE_NAMES:
                clients.add(norm)
        elif tag in _BARE_SCOPE_NAMES:
            clients.add(normalize_adapter(tag))
    return clients


def adapter_scoped_out(tags: Any, adapter: str | None) -> bool:
    """True when a node's tags scope it to a different agent client than ``adapter``.

    Some graph nodes are advisory only for one client — e.g. a directive tagged
    ``antigravity`` documents Antigravity's nested ``toolCall`` hook protocol.
    Surfacing it to Claude or Codex (which use the flat ``tool_name``/``tool_input``
    schema) is noise and actively misleading. A node is scoped out when it names one
    or more known clients (see `node_scope_clients`) and the running client is not
    among them. Nodes that name no client apply everywhere and are never scoped out.

    ``tags`` accepts a list/tuple/set of tag strings or a comma/space-separated
    string. ``adapter`` is any adapter name/alias; an unknown or ``plain`` caller
    cannot make a scoping decision and never scopes anything out.
    """
    canonical = normalize_adapter(adapter)
    if canonical not in ADAPTER_SCOPE_NAMES:
        return False
    clients = node_scope_clients(tags)
    if not clients:
        return False
    return canonical not in clients


def scope_adapter(adapter: str | None) -> str:
    """Resolve the client name to use for attention/context scoping.

    A ``plain`` or unknown hook caller is the default (unlabeled) Claude install,
    so it scopes as Claude: it should not see Antigravity/OpenCode-scoped nodes,
    and it should see Claude-scoped ones. Explicit clients pass through unchanged.
    Rendering still uses the caller's original adapter; only scoping is resolved here.
    """
    canonical = normalize_adapter(adapter)
    return canonical if canonical in ADAPTER_SCOPE_NAMES else "claude"


# Grok Build reads a hook's additionalContext only on these events. It drops the
# output of SessionStart and UserPromptSubmit, and any context from a Stop hook
# makes the agent start another round, so nothing is written there.
GROK_CONTEXT_EVENTS = frozenset({"PreToolUse", "PostToolUse", "PostToolUseFailure"})

# Shell tools: Claude and Codex, Antigravity, Grok Build.
SHELL_TOOLS = frozenset({"Bash", "run_command", "run_terminal_command"})


def _json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False)


def render_hook_context(
    context: str,
    *,
    adapter: str,
    event: str,
    suppress: bool = False,
) -> str:
    """Render context for a client's hook protocol.

    Core Kindex produces the same context block regardless of client. This
    adapter boundary only translates that block into the client's hook envelope.
    """
    if not context.strip():
        return ""

    canonical = normalize_adapter(adapter)
    hook_event = event or "UserPromptSubmit"

    if canonical == "plain":
        return context

    if canonical == "cursor":
        if hook_event in {"sessionStart", "postToolUse"}:
            return _json({"additional_context": context})
        if hook_event == "stop":
            return _json({"followup_message": context})
        # Cursor's prompt/response hooks have no context injection field.
        return _json({"continue": True} if hook_event == "beforeSubmitPrompt" else {})

    if canonical == "antigravity":
        if hook_event == "PreToolUse":
            return _json({"decision": "allow", "reason": context})
        if hook_event == "Stop":
            return _json({"decision": "", "reason": context})
        payload: dict[str, Any] = {
            "injectSteps": [{"ephemeralMessage": context}],
        }
        if hook_event == "PostInvocation":
            payload["terminationBehavior"] = ""
        return _json(payload)

    if canonical == "grok" and hook_event not in GROK_CONTEXT_EVENTS:
        return ""

    hook_output = {
        "hookEventName": hook_event,
        "additionalContext": context,
    }
    # Context is advisory. It must not approve a tool or override an
    # enforcement hook (including signet-eval) later in the chain.
    payload = {"hookSpecificOutput": hook_output}
    # Codex parses suppressOutput but does not implement it yet. Emitting it
    # causes a failed hook run without hiding the context.
    if suppress and canonical == "claude":
        payload["suppressOutput"] = True
    return _json(payload)


def antigravity_allow() -> str:
    """PreToolUse allow response for Antigravity when Kindex has no advisory."""
    return _json({"decision": "allow"})


def extract_tool_call(payload: dict[str, Any] | None) -> tuple[str, Any]:
    """Extract a normalized tool name/input pair from known hook payloads."""
    data = payload or {}
    tool_name = data.get("tool_name") or data.get("toolName")
    tool_input = (
        data.get("tool_input")
        or data.get("toolInput")
        or data.get("parameters")
    )

    tool_call = data.get("toolCall")
    if isinstance(tool_call, dict):
        tool_name = tool_name or tool_call.get("name") or tool_call.get("toolName")
        tool_input = (
            tool_input
            or tool_call.get("args")
            or tool_call.get("arguments")
            or tool_call.get("parameters")
        )

    return str(tool_name or ""), tool_input


def extract_shell_command(payload: dict[str, Any] | None) -> str:
    """Return the shell command from Claude/Codex/Antigravity/Grok tool payloads."""
    tool_name, tool_input = extract_tool_call(payload)
    if tool_name not in SHELL_TOOLS:
        return ""
    if isinstance(tool_input, dict):
        for key in ("command", "CommandLine", "cmd", "script"):
            value = tool_input.get(key)
            if value:
                return str(value)
    return str(tool_input or "")


_PYTHON_NAME = r"python(?:3(?:\.[0-9]+)?)?"
_SHELL_ASSIGNMENT = re.compile(r"[A-Za-z_]\w*=")
_SHELL_WORD_START = r"(?:^|(?<=[ \t;&|()\n]))"
_SHELL_QUOTES = re.compile(r'''\\.|'[^']*'|"(?:\\.|[^"\\])*"''', re.DOTALL)
# Keep quoted words and substitutions intact while separating shell groups.
# Match redirections before separators so >&2 stays with its command.
_SHELL_PARTS = re.compile(
    rf"{_SHELL_QUOTES.pattern}|"
    r"\$\([^()]*\)|`[^`]*`|"
    rf"(?P<comment>{_SHELL_WORD_START}#[^\n]*)|"
    rf"(?:{_SHELL_WORD_START}[0-9]+)?(?P<redirect><<<|<<-?|[<>]&|&>>?|>\||>>|<>|[<>])|"
    r"(?P<boundary>[ \t\r()]+)|"
    r"(?P<separator>[;&|]+|\n)",
    re.DOTALL,
)
# Single quotes and escapes keep substitution examples literal. Double
# quotes still allow the shell to run a command before calling a printer.
_SUBSTITUTION = r"\$\((?P<command>[^()]*)\)|`(?P<backtick>[^`]*)`"
_SHELL_SUBSTITUTIONS = re.compile(r"\\.|'[^']*'|" + _SUBSTITUTION, re.DOTALL)
# Inside an unquoted here-document even single quotes are literal text.
_HEREDOC_SUBSTITUTIONS = re.compile(
    r"\\.|" + _SUBSTITUTION + r"|(?P<open>\$\((?!\()|`)", re.DOTALL,
)
_PRINTERS = {"echo", "printf"}
_TEXT_FILTERS = {"cat", "grep", "head", "sed", "sort", "tail"}
_SHELLS = {"sh", "ash", "bash", "csh", "dash", "fish", "ksh", "mksh", "tcsh", "zsh"}
_COMMAND_PREFIXES = {"if", "then", "elif", "else", "while", "until", "do", "!", "{"}
_ShellEffect = Literal["write", "run_stdin", "pass_stdin"] | None


def _join_continuation(match: re.Match[str]) -> str:
    """Shells discard backslash-newline except in single quotes or after an escape."""
    text = match[0]
    if text.startswith('"'):
        return re.sub(r"\\\\|\\\n", lambda m: "" if m[0] == "\\\n" else m[0], text)
    return "" if text == "\\\n" else text


def _unwrap_command(tokens: list[str]) -> tuple[str, list[str]]:
    """Return the executable basename and arguments after known wrappers.

    A wrapper can take a word like `echo` as data (e.g. `env -u echo`).
    For unknown prefixes, leave the whole command to the write scan.
    """
    idx = 0
    while idx < len(tokens):
        token = tokens[idx]
        idx += 1
        if token in {"builtin", "exec", "--"}:
            continue
        base = token.rsplit("/", 1)[-1]
        if token == "command":
            value_options = set()
            flags = {"-p"}
        elif base == "time":
            value_options = {"-f", "--format", "-o", "--output"}
            flags = {"-p", "--portability", "-a", "--append", "-l", "-v", "--verbose"}
        elif base == "env":
            value_options = {"-u", "--unset", "-C", "--chdir"}
            flags = {"-i", "--ignore-environment", "-"}
        elif base == "uv" and tokens[idx:idx + 1] == ["run"]:
            idx += 1
            value_options = {"--project", "--directory", "--python", "-p", "--with"}
            flags = {"--no-project", "--no-sync", "--isolated", "--no-cache"}
        elif base == "timeout" and idx < len(tokens) and not tokens[idx].startswith("-"):
            idx += 1  # duration
            continue
        else:
            return ("", []) if token.startswith("-") else (base, tokens[idx:])

        while idx < len(tokens) and tokens[idx].startswith("-"):
            option = tokens[idx]
            idx += 1
            if option == "--":
                break
            if option in value_options:
                idx += 1
            elif option not in flags and "=" not in option:
                return "", []
        # Unlike a shell assignment, env's NAME=VALUE is an argument.
        # It still counts if the shell removed quotes around the whole word.
        if base == "env":
            while idx < len(tokens) and _SHELL_ASSIGNMENT.match(tokens[idx]):
                idx += 1
    return "", []


def _shell_invocation_effect(args: list[str]) -> _ShellEffect:
    """Determine whether the shell checks syntax, runs a -c script, or reads stdin."""
    noexec = has_command = False
    idx = 0
    while idx < len(args) and args[idx].startswith(("-", "+")):
        option = args[idx]
        idx += 1
        if option in {"-", "--"}:
            break
        if option in {"--rcfile", "--init-file"}:
            idx += 1
        elif option == "--command":
            has_command = True
        elif option[1:].isalpha():
            # Short options may be grouped (-nc) or reversed with +n.
            enabled = option.startswith("-")
            for flag in option[1:]:
                if flag in {"o", "O"}:
                    if flag == "o" and idx < len(args) and args[idx] == "noexec":
                        noexec = enabled
                    idx += 1
                elif flag == "n":
                    noexec = enabled
                elif flag == "c":
                    has_command = True

    # A syntax check consumes its input without executing or forwarding it.
    if noexec:
        return None
    # A script can forward its positional arguments as a command.
    if _writes_config(args[idx:]):
        return "write"
    if has_command:
        return _shell_effect(args[idx]) if idx < len(args) else None
    return "run_stdin"


def _writes_config(tokens: list[str]) -> bool:
    # Wrappers may take arbitrary options and arguments before the executable.
    for idx, token in enumerate(tokens):
        base = token.rsplit("/", 1)[-1]
        if base == "kin":
            action = idx + 1
        elif (
            re.fullmatch(_PYTHON_NAME, base)
            and tokens[idx + 1:idx + 3] == ["-m", "kindex.cli"]
        ):
            action = idx + 3
        else:
            continue
        if tokens[action:action + 2] in (["config", "set"], ["agent-config", "set"]):
            return True
    return False


def _after_heredocs(
    command: str, start: int, pending: list[tuple[str, bool, bool, bool]],
) -> int | None:
    """Return the next command offset, or None if a document runs a write."""
    for delimiter, strip_tabs, quoted, as_script in pending:
        pos = start
        while pos < len(command):
            end = command.index("\n", pos)
            line = command[pos:end]
            if (line.lstrip("\t") if strip_tabs else line) == delimiter:
                break
            pos = end + 1
        else:
            # A << without a matching delimiter may be an arithmetic shift.
            break
        if as_script and _shell_effect(command[start:pos]) == "write":
            return None
        if not quoted:
            for sub in _HEREDOC_SUBSTITUTIONS.finditer(command, start, pos):
                if sub.lastgroup == "open":
                    # Let the shell scanner handle a nested expression.
                    return sub.end()
                if sub.lastgroup and _shell_effect(sub[sub.lastgroup]) == "write":
                    return None
        start = end + 1
    return start


def is_kindex_config_write(payload: dict[str, Any] | None) -> bool:
    """True when a tool call is trying to mutate Kindex configuration."""
    return _shell_effect(extract_shell_command(payload)) == "write"


def _pipeline_stage(tokens: list[str]) -> tuple[_ShellEffect, str]:
    """Return the stage's effect and any script text printed by its arguments."""
    name, args = _unwrap_command(tokens)
    if name in _PRINTERS:
        return None, " ".join(args)
    if not tokens or name == "wc":
        return None, ""
    if name in _TEXT_FILTERS:
        return "pass_stdin", ""  # Filter arguments are data, too.
    if name in _SHELLS:
        return _shell_invocation_effect(args), ""
    if _writes_config(tokens):
        return "write", ""
    # These commands can evaluate input without an explicit shell stage.
    if name in {"parallel", "ssh", "eval"} or (
        name in {".", "source"} and args and args[0] in {"/dev/stdin", "/dev/fd/0"}
    ):
        return "run_stdin", ""

    # A shell can follow an unfamiliar wrapper. Otherwise the stage
    # may pass text downstream, but does not itself make it a script.
    words = args if name else tokens
    for idx, word in enumerate(words):
        if word.rsplit("/", 1)[-1] in _SHELLS:
            return _shell_invocation_effect(words[idx + 1:]), ""
    return "pass_stdin", ""


def _shell_effect(command: str) -> _ShellEffect:
    """Detect a write, or whether a script executes or forwards its caller's stdin."""
    command += "\n"
    effect = None
    start = pos = 0
    tokens = []
    redirect = None
    # None is inherited stdin. An empty string means an earlier pipeline
    # stage consumed it without passing on any script text.
    piped_text: str | None = None
    pipeline_docs = []
    pending = []
    while part := _SHELL_PARTS.search(command, pos):
        pos = part.end()
        if not part.lastgroup:
            continue
        word = command[start:part.start()]
        start = pos
        if "\\\n" in word:
            word = _SHELL_QUOTES.sub(_join_continuation, word)
        if "$(" in word or "`" in word:
            for sub in _SHELL_SUBSTITUTIONS.finditer(word):
                if sub.lastgroup and _shell_effect(sub[sub.lastgroup]) == "write":
                    return "write"
        # Only bare prefixes before the command have shell syntax. Check
        # before unquoting so "build=debug/bin/python3" stays an executable.
        if not tokens and not redirect and (
            word in _COMMAND_PREFIXES or _SHELL_ASSIGNMENT.match(word)
        ):
            word = ""
        if word:
            try:
                words = shlex.split(word)
            except ValueError:
                return effect
            if redirect:
                target = words.pop(0)
                if redirect in {"<<", "<<-"}:
                    quoted = any(c in word for c in "'\"\\")
                    pipeline_docs.append((target, redirect == "<<-", quoted))
                redirect = None
            tokens.extend(words)
        if part["boundary"] or part["comment"]:
            continue
        redirect = part["redirect"]
        if redirect:
            continue

        stage, printed = _pipeline_stage(tokens)
        tokens.clear()
        if stage == "write":
            return "write"
        if stage == "run_stdin":
            if piped_text and _shell_effect(piped_text) == "write":
                return "write"
            if piped_text is None and not pipeline_docs:
                effect = "run_stdin"
        # Quotes around a printed script belong to the outer command. Parse
        # its text as a command only when the pipeline feeds a shell.
        piped = part["separator"] in {"|", "|&"}
        if not piped:
            if piped_text is None and not pipeline_docs and effect is None:
                effect = stage
            piped_text = None
        elif stage != "pass_stdin":
            piped_text = printed

        # Resolve each document at the end of its pipeline. Several bodies
        # can follow one newline, each with a different consumer.
        if pipeline_docs and not (piped and stage == "pass_stdin"):
            pending.extend((*doc, stage == "run_stdin") for doc in pipeline_docs)
            pipeline_docs.clear()
        if pending and part["separator"] == "\n":
            after = _after_heredocs(command, pos, pending)
            if after is None:
                return "write"
            start = pos = after
            pending.clear()
    return effect


def permission_gate_output(
    *,
    adapter: str,
    event: str,
    payload: dict[str, Any] | None,
) -> str:
    """Return a client permission-gate response, if Kindex should force one."""
    if normalize_adapter(adapter) != "antigravity" or event != "PreToolUse":
        return ""
    if not is_kindex_config_write(payload):
        return ""
    return _json({
        "decision": "force_ask",
        "reason": (
            "This changes Kindex behavior. Approve only if you want this agent "
            "to tune Kindex settings for the requested scope."
        ),
    })
