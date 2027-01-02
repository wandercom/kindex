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
_SHELL_QUOTES = re.compile(r'''\\.|\$'(?:\\.|[^'\\])*'|'[^']*'|"(?:\\.|[^"\\])*"''', re.DOTALL)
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
_SHELL_EXPANSIONS = re.compile(
    r"\\.|'[^']*'|" + _SUBSTITUTION + r"|(?P<parameter>\$(?=[\w@*#?$!{-]))", re.DOTALL,
)
# Inside an unquoted here-document even single quotes are literal text.
_HEREDOC_SUBSTITUTIONS = re.compile(
    r"\\.|" + _SUBSTITUTION + r"|(?P<open>\$\((?!\()|`)", re.DOTALL,
)
_PRINTERS = {"echo", "printf"}
_TEXT_FILTERS = {"cat", "grep", "head", "sed", "sort", "tail"}
_UV_GLOBAL_FLAG = re.compile(r"-(?:q+|v+)|--(?:quiet|verbose|offline|no-cache|no-config|no-progress)")
_SHELLS = {"sh", "ash", "bash", "csh", "dash", "fish", "ksh", "mksh", "tcsh", "zsh"}
_COMMAND_PREFIXES = {"if", "then", "elif", "else", "while", "until", "do", "!", "{"}
# A filter we cannot model may remove or reorder lines. Keep its possible
# output for downstream shells, but only apply line counts to known text.
_ShellOutput = tuple[Literal["literal", "filtered", "write"], str]
_EMPTY: _ShellOutput = ("literal", "")
_WRITE: _ShellOutput = ("write", "")


def _unescape_text(text: str) -> str:
    """Decode common literal escapes without evaluating shell expressions."""
    escapes = {"n": "\n", "t": "\t", "r": "\r", "\\": "\\", "'": "'", '"': '"'}
    return re.sub(r"\\(.)", lambda m: escapes.get(m[1], m[0]), text)


def _normalize_shell_quote(match: re.Match[str]) -> str:
    """Fold line continuations and translate Bash ANSI-C quotes for shlex."""
    text = match[0]
    if text.startswith("$'"):
        value = _unescape_text(text[2:-1])
        return "'" + value.replace("'", r"'\''") + "'"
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
        elif base == "nice":
            value_options = {"-n", "--adjustment"}
            flags = set()
        elif base == "env":
            value_options = {"-u", "--unset", "-C", "--chdir"}
            flags = {"-i", "--ignore-environment", "-"}
        elif base == "uv":
            # Global flags can appear on either side of the run subcommand.
            while idx < len(tokens) and _UV_GLOBAL_FLAG.fullmatch(tokens[idx]):
                idx += 1
            if tokens[idx:idx + 1] != ["run"]:
                return base, tokens[idx:]
            idx += 1
            value_options = {"--project", "--directory", "--python", "-p", "--with"}
            flags = {"--no-project", "--no-sync", "--isolated", "--frozen", "--locked"}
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
            elif base == "uv" and _UV_GLOBAL_FLAG.fullmatch(option):
                continue
            elif base == "nice" and re.fullmatch(r"-(?:n[+-]?|-?)[0-9]+", option):
                continue  # Attached adjustment, e.g. -n5 or -5.
            elif option not in flags and "=" not in option:
                return "", []
        # Unlike a shell assignment, env's NAME=VALUE is an argument.
        # It still counts if the shell removed quotes around the whole word.
        if base == "env":
            while idx < len(tokens) and _SHELL_ASSIGNMENT.match(tokens[idx]):
                idx += 1
    return "", []


def _shell_invocation_output(args: list[str], stdin: _ShellOutput) -> _ShellOutput:
    """Determine whether the shell checks syntax, runs a -c script, or reads stdin."""
    noexec = has_command = stdin_script = False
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
                elif flag == "s":
                    stdin_script = enabled

    # A syntax check consumes its input without executing or forwarding it.
    if noexec:
        return _EMPTY
    if has_command:
        if idx >= len(args):
            return _EMPTY
        # The word after the script is $0. Only the script can turn the
        # remaining arguments into a command, for example via exec "$@".
        return _shell_output(args[idx], stdin, args[idx + 1:])
    _, script = stdin
    if stdin_script and script:
        # With -s the shell keeps its own $0 and the first operand is $1.
        return _shell_output(script, positional=["", *args[idx:]])
    if _writes_config(args[idx:]):
        return _WRITE
    return _shell_output(script) if script else _EMPTY


def _shell_words(word: str, positional: list[str] | None) -> list[str]:
    """Expand standalone positional parameters without reparsing data as shell syntax."""
    if positional is None or "$" not in word:
        return shlex.split(word)
    quoted = word.startswith('"') and word.endswith('"')
    parameter = word[1:-1] if quoted else word
    if parameter in {"$@", "${@}", "$*", "${*}"}:
        values = positional[1:]
        if quoted and "*" in parameter:
            return [" ".join(values)]
    elif match := re.fullmatch(r"\$(?:([0-9])|\{([0-9]+)\})", parameter):
        idx = int(match[1] or match[2])
        values = positional[idx:idx + 1]
    else:
        return shlex.split(word)
    return values if quoted else [part for value in values for part in value.split()]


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


def _read_heredoc(
    command: str, start: int, delimiter: str, strip_tabs: bool, quoted: bool,
    positional: list[str] | None,
) -> tuple[_ShellOutput, int]:
    """Read one document and check substitutions before any pipeline filtering."""
    pos = start
    while pos < len(command):
        end = command.index("\n", pos)
        line = command[pos:end]
        if (line.lstrip("\t") if strip_tabs else line) == delimiter:
            break
        pos = end + 1
    else:
        # A << without a matching delimiter may be an arithmetic shift.
        return _EMPTY, start
    body = command[start:pos]
    if strip_tabs:
        body = re.sub(r"^\t+", "", body, flags=re.MULTILINE)
    if not quoted:
        for sub in _HEREDOC_SUBSTITUTIONS.finditer(command, start, pos):
            if sub.lastgroup == "open":
                # Let the shell scanner handle a nested expression.
                return _EMPTY, sub.end()
            if sub.lastgroup and _shell_output(sub[sub.lastgroup], positional=positional) == _WRITE:
                return _WRITE, end + 1
        if any(c in body for c in "$`\\"):
            return ("filtered", body), end + 1
    return ("literal", body), end + 1


def _printer_output(name: str, args: list[str]) -> _ShellOutput:
    """Keep the line boundaries of literal examples passed to a pipeline."""
    if name == "echo":
        if not args or not args[0].startswith("-"):
            return "literal", " ".join(args) + "\n"
        if args[0] == "-n":
            return "literal", " ".join(args[1:])
        if args[0] == "-e":
            return "literal", _unescape_text(" ".join(args[1:])) + "\n"
    elif args:
        # Accept only plain string fields and short separators so repeated
        # formats can't amplify a small command into unbounded output.
        fmt = _unescape_text(args[0])
        if "%" not in fmt and not fmt.startswith("-"):
            return "literal", fmt
        if re.fullmatch(r"(?:%s[ \t\n]?)+", fmt):
            suffixes = fmt.split("%s")[1:]
            values = args[1:] or [""]
            # printf repeats the format and fills missing fields with "".
            values.extend([""] * (-len(values) % len(suffixes)))
            return "literal", "".join(
                value + suffixes[i % len(suffixes)] for i, value in enumerate(values)
            )
    return "filtered", " ".join(args)


def _grep_output(args: list[str], text: str) -> _ShellOutput:
    """Select stdin lines for one fixed string or optionally anchored literal."""
    if not text:
        return _EMPTY
    flags = set()
    idx = 0
    while idx < len(args) and args[idx].startswith("-") and args[idx] != "-":
        option = args[idx]
        idx += 1
        if option in {"--", "-e"}:
            break
        if not re.fullmatch(r"-[Fvqx]+", option):
            return "filtered", text
        flags.update(option[1:])
    if "q" in flags:
        return _EMPTY
    if idx >= len(args) or args[idx + 1:] not in ([], ["-"]):
        return "filtered", text

    # Never evaluate a supplied regular expression or assume a dynamic
    # pattern can't match a write. Preserve possible input in those cases.
    pattern = args[idx]
    prefix = suffix = "x" in flags
    if "F" not in flags:
        prefix |= pattern.startswith("^")
        suffix |= pattern.endswith("$")
        pattern = pattern.removeprefix("^").removesuffix("$")
        if any(c in pattern for c in r"[]\.*^"):
            return "filtered", text
    if any(c in pattern for c in "$`\n"):
        return "filtered", text
    selected = []
    for line in text.removesuffix("\n").split("\n"):
        if prefix and suffix:
            matches = line == pattern
        elif prefix:
            matches = line.startswith(pattern)
        elif suffix:
            matches = line.endswith(pattern)
        else:
            matches = pattern in line
        if matches != ("v" in flags):
            selected.append(line + "\n")
    return "literal", "".join(selected)


def _line_filter_output(name: str, args: list[str], text: str) -> _ShellOutput:
    """Restrict literal input to the lines forwarded by head or tail."""
    from_start = False
    if not args or args == ["-"]:
        count = 10
    else:
        match = re.fullmatch(
            r"(?:(?:-n ?|--lines[= ])(?P<sign>[+-]?)|-)(?P<count>[0-9]+)(?: -)?",
            " ".join(args),
        )
        if not match or (name == "head" and match["sign"]):
            return "filtered", text
        from_start = match["sign"] == "+"
        digits = match["count"].lstrip("0") or "0"
        # Avoid converting arbitrarily long counts to integers.
        if len(digits) > len(str(len(text))):
            return _EMPTY if from_start else ("literal", text)
        count = int(digits)

    if name == "tail" and not from_start:
        start = len(text)
        for _ in range(count):
            # A trailing newline terminates the current line. Find the one
            # before it, so the last line counts even without a terminator.
            start = text.rfind("\n", 0, start - 1) + 1
            if not start:
                break
        return "literal", text[start:]

    # head keeps the first N lines. tail -n +N drops the first N-1 lines.
    if from_start:
        count = max(0, count - 1)
    end = 0
    for _ in range(count):
        newline = text.find("\n", end)
        if newline < 0:
            end = len(text)
            break
        end = newline + 1
    return "literal", text[end:] if from_start else text[:end]


def is_kindex_config_write(payload: dict[str, Any] | None) -> bool:
    """True when a tool call is trying to mutate Kindex configuration."""
    return _shell_output(extract_shell_command(payload)) == _WRITE


def _pipeline_stage(tokens: list[str], stdin: _ShellOutput, dynamic: bool) -> _ShellOutput:
    """Check one command and carry its possible output to the next stage."""
    kind, text = stdin
    name, args = _unwrap_command(tokens)
    if name in _PRINTERS:
        if dynamic:
            # Expansion can add or remove arguments, changing line numbers.
            return "filtered", " ".join(args)
        return _printer_output(name, args)
    if not tokens or name == "wc":
        return _EMPTY
    if name == "cat" and (not args or args == ["-"]):
        return stdin
    if name in {"head", "tail"} and kind == "literal":
        return _line_filter_output(name, args, text)
    if name == "grep" and kind == "literal":
        return _grep_output(args, text)
    if name in _TEXT_FILTERS:
        return "filtered", text
    if name in _SHELLS:
        return _shell_invocation_output(args, stdin)
    if name == "eval" and args:
        return _shell_output(" ".join(args), stdin)

    # A shell can follow an unfamiliar wrapper. Its positional parameters
    # still belong to the script, so only scan the prefix for a direct write.
    start = len(tokens) - len(args) if name else 0
    for idx in range(start, len(tokens)):
        if tokens[idx].rsplit("/", 1)[-1] in _SHELLS:
            if _writes_config(tokens[:idx]):
                return _WRITE
            return _shell_invocation_output(tokens[idx + 1:], stdin)
    if _writes_config(tokens):
        return _WRITE
    # These commands can evaluate input without an explicit shell stage.
    if name in {"parallel", "ssh", "eval"} or (
        name in {".", "source"} and args and args[0] in {"/dev/stdin", "/dev/fd/0"}
    ):
        return _shell_output(text) if text else _EMPTY
    return "filtered", text


def _shell_output(
    command: str, stdin: _ShellOutput = _EMPTY, positional: list[str] | None = None,
) -> _ShellOutput:
    """Detect a write or collect text that a later shell could execute."""
    command += "\n"
    output = []
    filtered = False
    start = pos = 0
    tokens = []
    dynamic = False
    redirect = None
    documents = []
    stages = []
    while part := _SHELL_PARTS.search(command, pos):
        pos = part.end()
        if not part.lastgroup:
            continue
        word = command[start:part.start()]
        start = pos
        if "\\\n" in word or "$'" in word:
            word = _SHELL_QUOTES.sub(_normalize_shell_quote, word)
        if "$" in word or "`" in word:
            for sub in _SHELL_EXPANSIONS.finditer(word):
                if not sub.lastgroup:
                    continue
                dynamic = True
                if sub.lastgroup != "parameter" and _shell_output(
                    sub[sub.lastgroup], positional=positional,
                ) == _WRITE:
                    return _WRITE
        # Only bare prefixes before the command have shell syntax. Check
        # before unquoting so "build=debug/bin/python3" stays an executable.
        if not tokens and not redirect and (
            word in _COMMAND_PREFIXES or _SHELL_ASSIGNMENT.match(word)
        ):
            word = ""
        if word:
            try:
                words = shlex.split(word) if redirect else _shell_words(word, positional)
            except ValueError:
                # Keep unfamiliar quoting opaque. A later argument cannot
                # undo a write already queued on this command line.
                words = [word]
            if redirect:
                target = words.pop(0)
                if redirect in {"<<", "<<-"}:
                    quoted = any(c in word for c in "'\"\\")
                    documents.append((target, redirect == "<<-", quoted))
                redirect = None
            tokens.extend(words)
        if part["boundary"] or part["comment"]:
            continue
        redirect = part["redirect"]
        if redirect:
            continue

        # All here-documents on a line begin after its newline, in declaration
        # order. Associate each with its own stage before following the pipes.
        stages.append((tokens, documents, part["separator"] in {"|", "|&"}, dynamic))
        tokens, documents, dynamic = [], [], False
        if part["separator"] != "\n":
            continue
        stream = stdin
        for argv, docs, piped, expands in stages:
            for doc in docs:
                stream, pos = _read_heredoc(command, pos, *doc, positional)
                if stream == _WRITE:
                    return _WRITE
            stream = _pipeline_stage(argv, stream, expands)
            if stream == _WRITE:
                return _WRITE
            if not piped:
                kind, text = stream
                filtered |= kind == "filtered"
                output.append(text)
                stream = stdin
        stages.clear()
        start = pos
    return ("filtered" if filtered else "literal"), "".join(output)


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
