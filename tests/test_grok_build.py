"""Grok Build (xAI's `grok` CLI) as a Kindex client.

The payloads and transcript lines are the shapes grok 1.0.122 wrote in a real
headless run. The same run showed which hook output it passes to the model:
additionalContext on tool events, nothing from SessionStart or UserPromptSubmit.
"""
import json
import subprocess
import sys

import pytest

from kindex import setup
from kindex.agent_adapters import node_scope_clients, render_hook_context
from kindex.attention import is_background_action, parse_hook_payload
from kindex.config import Config
from kindex.ingest import _extract_session_text_since
from kindex.supervisor import _transcript

SESSION = "01a2c3b3-8fa2-7651-b6d4-e605348ad870"
HISTORY = [
    {"type": "system", "content": "You are Grok"},
    {"type": "user", "content": [{"type": "text", "text": "<user_info>\nOS Version: linux\n</user_info>"}]},
    {"type": "user", "content": [{"type": "text", "text": "<user_query>\nfix the heron counter\n</user_query>"}]},
    {"type": "assistant", "content": "", "tool_calls": []},
    {"type": "tool_result", "tool_call_id": "call_0", "content": "exit: 0"},
    {"type": "assistant", "content": "The counter resets at noon."},
]


def payload(event, project, **extra):
    return {"hook_event_name": event, "hookEventName": event, "session_id": SESSION,
            "sessionId": SESSION, "cwd": str(project), **extra}


def kin(home, *args, stdin="", env=None):
    return subprocess.run(
        [sys.executable, "-m", "kindex.cli", *args], input=stdin, cwd=home,
        env={"HOME": str(home), "PATH": "/usr/bin:/bin", **(env or {})},
        capture_output=True, text=True, timeout=60)


@pytest.fixture
def history(tmp_path):
    session = tmp_path / "sessions" / SESSION
    session.mkdir(parents=True)
    (session / "updates.jsonl").write_text('{"method": "session/update"}\n', encoding="utf-8")
    path = session / "chat_history.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in HISTORY), encoding="utf-8")
    return path


@pytest.mark.parametrize("event", ["PreToolUse", "PostToolUse", "PostToolUseFailure"])
def test_context_is_written_where_grok_reads_it(event):
    output = json.loads(render_hook_context("remember", adapter="grok-build", event=event))
    assert output == {"hookSpecificOutput": {"hookEventName": event, "additionalContext": "remember"}}


@pytest.mark.parametrize("event", ["SessionStart", "UserPromptSubmit", "Stop"])
def test_nothing_is_written_where_grok_drops_it_or_starts_another_round(event):
    assert render_hook_context("remember", adapter="grok", event=event) == ""


def test_a_node_about_grok_is_only_scoped_by_an_explicit_marker():
    assert node_scope_clients(["client:grok-build"]) == {"grok"}
    assert node_scope_clients(["grok"]) == set()


@pytest.mark.parametrize("tool,tool_input,background", [
    ("run_terminal_command", {"command": "ls -la"}, True),
    ("run_terminal_command", {"command": "git push"}, False),
    ("kindex__search", {"query": "x"}, True),
    ("read_file", {"target_file": "x"}, True),
    ("linear__save_issue", {"title": "x"}, False),
])
def test_attention_tells_grok_actions_from_inspection(tool, tool_input, background):
    data = {"tool_name": tool, "tool_input": tool_input}
    assert is_background_action(data, Config()) is background


def test_the_conversation_is_read_from_the_file_beside_the_protocol_log(history):
    log = str(history.with_name("updates.jsonl"))
    data = parse_hook_payload(json.dumps({"transcript_path": log, "transcriptPath": log}))
    assert data == {"transcript_path": str(history), "transcriptPath": str(history)}

    text, _, at_end = _extract_session_text_since(history, 0)
    assert (text.strip(), at_end) == ("The counter resets at noon.", True)
    assert _transcript(str(history), 60000)[1] == "fix the heron counter"

    history.unlink()
    assert parse_hook_payload(json.dumps({"transcript_path": log})) == {"transcript_path": log}


def test_setup_keeps_other_settings_and_uninstall_removes_only_kindex(tmp_path):
    config = Config(grok_dir=str(tmp_path / ".grok"))
    toml = config.grok_path / "config.toml"
    other = config.grok_path / "hooks" / "other.json"
    other.parent.mkdir(parents=True)
    other.write_text("{}", encoding="utf-8")
    toml.write_text('[mcp_servers.other]\ncommand = "x"\n', encoding="utf-8")

    setup.install_grok_mcp(config, dry_run=True)
    setup.install_grok_hooks(config, dry_run=True)
    assert "kindex" not in toml.read_text(encoding="utf-8")
    assert not setup.grok_hooks_path(config).exists()

    setup.install_grok_mcp(config)
    setup.install_grok_hooks(config)
    assert '[mcp_servers.kindex]\ncommand = "kin-mcp"' in toml.read_text(encoding="utf-8")
    installed = setup.grok_hooks_path(config).read_bytes()
    assert setup.install_grok_mcp(config) == ["Grok Build MCP server already installed"]
    assert setup.install_grok_hooks(config) == ["Grok Build Kindex hooks already installed"]
    assert setup.grok_hooks_path(config).read_bytes() == installed

    setup.uninstall_grok_mcp(config)
    setup.uninstall_grok_hooks(config)
    assert toml.read_text(encoding="utf-8") == '[mcp_servers.other]\ncommand = "x"\n'
    assert [p.name for p in other.parent.iterdir()] == ["other.json"]


def test_every_installed_hook_command_is_one_the_cli_accepts(tmp_path):
    config = Config(grok_dir=str(tmp_path / ".grok"))
    from kindex.cli import build_parser
    for event, entries in setup.grok_hook_manifest(config, "kin").items():
        command = entries[0]["hooks"][0]["command"]
        words = command.rsplit("exec kin ", 1)[1].rstrip("'").split()
        assert build_parser().parse_args(words).adapter == "grok", event


def test_the_session_is_primed_once_with_its_first_tool_call(tmp_path):
    stdin = json.dumps(payload("PreToolUse", tmp_path, tool_name="read_file", tool_input={}))
    command = ["agent-prime-hook", "--adapter", "grok", "--event", "PreToolUse"]
    first = kin(tmp_path, *command, stdin=stdin)
    assert first.returncode == 0, first.stderr
    assert "Kindex" in json.loads(first.stdout)["hookSpecificOutput"]["additionalContext"]
    assert kin(tmp_path, *command, stdin=stdin).stdout == ""


@pytest.mark.parametrize("command", [
    ["agent-prime-hook", "--adapter", "claude", "--event", "PreToolUse"],
    ["prime", "--for", "hook"],
    ["prime", "--for", "hook", "--adapter", "cursor"],
])
def test_hooks_copied_from_another_client_yield_to_groks_own(tmp_path, command):
    stdin = json.dumps(payload("PreToolUse", tmp_path, workspace_roots=[str(tmp_path)]))
    grok = {"GROK_HOOK_EVENT": "pre_tool_use"}

    assert kin(tmp_path, *command, stdin=stdin, env=grok).stdout != ""   # Grok's own are not installed

    setup.install_grok_hooks(Config(grok_dir=str(tmp_path / ".grok")))
    stdin = stdin.replace(SESSION, "another-session")
    assert kin(tmp_path, *command, stdin=stdin, env=grok).stdout == ""
    assert kin(tmp_path, *command, stdin=stdin).stdout != ""             # the same hook in its own client


@pytest.mark.parametrize("hooks", ['{"hooks": {}}', "not json", '{"hooks": []}',
                                   '{"hooks": {"Stop": [{"hooks": [{"command": "kin agent-stop-hook --adapter grok"}]}]}}',
                                   '{"hooks": {"PreToolUse": [{"hooks": [{"command": "true"}]}]}}'])
def test_a_grok_hook_file_that_does_not_prime_silences_no_prime(tmp_path, hooks):
    path = tmp_path / ".grok/hooks/kindex.json"
    path.parent.mkdir(parents=True)
    path.write_text(hooks, encoding="utf-8")
    stdin = json.dumps(payload("SessionStart", tmp_path, workspace_roots=[str(tmp_path)]))
    for adapter in ([], ["--adapter", "cursor"]):
        done = kin(tmp_path, "prime", "--for", "hook", *adapter, stdin=stdin, env={"GROK_HOOK_EVENT": "session_start"})
        assert (done.returncode, done.stdout != "") == (0, True), done.stderr


def test_every_hook_that_yields_names_an_entry_grok_gets(tmp_path):
    from kindex.cli import _GROK_OWN_HOOK
    manifest = setup.grok_hook_manifest(Config(grok_dir=str(tmp_path)), "kin")
    for event, own in _GROK_OWN_HOOK.values():
        assert f"{own} --adapter grok" in manifest[event][0]["hooks"][0]["command"]


@pytest.mark.parametrize("name", ["rollout.jsonl", "chat_history.jsonl"])
@pytest.mark.parametrize("wrap", [
    lambda text: {"type": "event_msg", "payload": {"type": "user_message", "message": text}},
    lambda text: {"type": "user", "message": {"role": "user", "content": text}},
])
def test_markup_that_a_person_types_in_another_client_stays_in_their_request(tmp_path, name, wrap):
    text = "Explain what <user_query>sample</user_query> and <user_info> mean here"
    path = tmp_path / name
    path.write_text(json.dumps(wrap(text)) + "\n", encoding="utf-8")
    assert _transcript(str(path), 24000)[1] == text
