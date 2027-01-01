"""After 0.57.0, a hook or MCP launch does not guess which graph or name was meant.

Until then the hooks loaded the user's shell profile, where some users set
KIN_PROFILE or KIN_AGENT_ID. Every launch here is a process of its own, in a
home of its own, without either variable unless a test sets it.
"""
import json
import os
import re
import shlex
import sqlite3
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
HOOKS = {
    "claude": ("setup-hooks", ".claude/settings.json"),
    "codex": ("setup-codex-hooks", ".codex/hooks.json"),
    "antigravity": ("setup-antigravity-hooks", ".gemini/config/hooks.json"),
    "cursor": ("setup-cursor-hooks", ".cursor/hooks.json"),
    "grok": ("setup-grok-hooks", ".grok/hooks/kindex.json"),
}
TWO = {"profiles": {"personal": {"data_dir": "~/.kindex"}, "work": {"data_dir": "~/.kindex-work"}}}


@pytest.fixture
def user(tmp_path):
    """A home with `kin` and `kin-mcp` on PATH, and a project to work in."""
    home, project, programs = tmp_path / "home", tmp_path / "home/project", tmp_path / "bin"
    project.mkdir(parents=True)
    programs.mkdir()
    for name, module in (("kin", "kindex.cli"), ("kin-mcp", "kindex.mcp_server")):
        (programs / name).write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} -m {module} "$@"\n')
        (programs / name).chmod(0o755)
    env = {**os.environ, "HOME": str(home), "PATH": f"{programs}:{os.environ['PATH']}",
           "PYTHONPATH": str(ROOT / "src"), "CLAUDE_PLUGIN_ROOT": str(ROOT)}
    config = home / ".config/kindex/kin.yaml"

    def kin(*args, check=True, **extra):
        return subprocess.run(["kin", *args], cwd=project, env={**env, **extra}, input="{}",
                              check=check, capture_output=True, text=True, timeout=60)

    def configure(data):
        config.parent.mkdir(parents=True, exist_ok=True)
        config.write_text(yaml.dump(data))

    return SimpleNamespace(home=home, project=project, env=env, kin=kin, configure=configure, config=config)


def graphs(user, *profiles, legacy=None):
    """One note in each graph, as commands in a terminal write it."""
    for name in profiles:
        user.kin("add", f"the note of {name}", "--profile", name)
    if legacy:
        user.kin("add", legacy)


def content(path):
    with sqlite3.connect(path) as conn:
        return [conn.execute(query).fetchall() for query in (
            "SELECT * FROM nodes ORDER BY id", "SELECT * FROM meta ORDER BY key",
            "SELECT * FROM activity_log ORDER BY id")]


def prime(user, **env):
    return user.kin("prime", "--for", "hook", **env).stdout


def command_in(line):
    """The first command that the line says to run."""
    return shlex.split(re.search(r"run `kin ([^`]+)`", line).group(1))


def call_mcp(user, tool, arguments, command="kin-mcp", save=None, **env):
    """Call a tool of a server started as an agent starts it; twice, if ``save``
    is given, with that command run in between."""
    server = subprocess.Popen(command, shell=True, cwd=user.project, env={**user.env, **env}, text=True,
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

    def ask(number, method, params):
        server.stdin.write(json.dumps({"jsonrpc": "2.0", "id": number, "method": method, "params": params}) + "\n")
        server.stdin.flush()
        return json.loads(server.stdout.readline())["result"]

    def call(number):
        return ask(number, "tools/call", {"name": tool, "arguments": arguments})["content"][0]["text"]

    try:
        ask(1, "initialize", {"protocolVersion": "2024-11-05", "capabilities": {},
                              "clientInfo": {"name": "test", "version": "1"}})
        server.stdin.write('{"jsonrpc": "2.0", "method": "notifications/initialized"}\n')
        answer = call(2)
        if save:
            user.kin(*save)
            return answer, call(3)
        return answer
    finally:
        server.stdin.close()
        server.wait(timeout=30)
        server.stdout.close()


def hook_commands(node, event=""):
    if isinstance(node, list):
        return [found for item in node for found in hook_commands(item, event)]
    if not isinstance(node, dict):
        return []
    if "command" in node:
        return [(event, node["command"])]
    return [found for key, item in node.items()
            for found in hook_commands(item, event if key in ("hooks", "kindex") else key)]


def run_hooks(user, client, file):
    """Every hook in the file as its agent runs it: (event, exit code, output)."""
    def payload(event):
        return json.dumps({
            "session_id": "s", "conversation_id": "s", "sessionId": "s", "hook_event_name": event,
            "invocationNum": 0, "cwd": str(user.project), "workspace_roots": [str(user.project)],
            "workspacePaths": [str(user.project)], "prompt": "the note of work", "tool_name": "Bash",
            "tool_input": {"command": "ls"}, "toolCall": {"name": "run", "args": {}}})
    env = {**user.env, **({"GROK_HOOK_EVENT": "1"} if client == "grok" else {})}
    return [(event, done.returncode, done.stdout) for event, command in hook_commands(json.loads(file.read_text()))
            for done in [subprocess.run(["sh", "-c", command], cwd=user.project, env=env,
                                        input=payload(event), capture_output=True, text=True, timeout=60)]]


# ── Nothing to ask ────────────────────────────────────────────────────


def test_one_graph_is_used_as_before(user):
    graphs(user, legacy="the only note")
    assert "the only note" in prime(user)
    assert "the only note" in call_mcp(user, "search", {"query": "only note"})
    assert not user.config.exists()
    assert not (user.home / ".kindex/degraded.jsonl").exists()


def test_the_only_graph_is_used_when_it_belongs_to_a_profile(user):
    """KIN_PROFILE selected it in every launch: the default graph was never made."""
    user.configure({"profiles": {"work": TWO["profiles"]["work"]}})
    graphs(user, "work")
    assert "the note of work" in prime(user)
    assert "the note of work" in call_mcp(user, "search", {"query": "note"})
    assert not (user.home / ".kindex/kindex.db").exists()


@pytest.mark.parametrize("choice", ["default", "roots", "project", "variable", "flag"])
def test_an_explicit_choice_is_kept(user, choice):
    data = {"profiles": {name: dict(entry) for name, entry in TWO["profiles"].items()}}
    env, flag = {}, []
    if choice == "default":
        data["default_profile"] = "work"
    elif choice == "roots":
        data["profiles"]["work"]["roots"] = ["~/project"]
    elif choice == "project":
        (user.project / ".kin").mkdir()
        (user.project / ".kin/config").write_text("profile: work\n")
    elif choice == "variable":
        env = {"KIN_PROFILE": "work"}
    else:
        flag = ["--profile", "work"]
    user.configure(data)
    graphs(user, "personal", "work")
    shown = user.kin("prime", "--for", "hook", *flag, **env).stdout
    assert "the note of work" in shown and "the note of personal" not in shown
    if choice != "flag":
        assert "the note of work" in call_mcp(user, "search", {"query": "note"}, **env)


def test_profiles_first_made_with_this_version_are_not_asked_about(user):
    """No launch before them can have selected one."""
    graphs(user, legacy="an old note")
    user.kin("profile", "create", "work", "--data-dir", "~/.kindex-work")
    graphs(user, "work")
    assert "an old note" in prime(user)


def test_a_graph_used_only_from_the_terminal_does_not_question_a_saved_default(user):
    user.configure({**TWO, "default_profile": "personal"})
    graphs(user, "personal", "work")
    user.kin("cron")
    assert "the note of personal" in prime(user)


# ── Asking, and the answer ────────────────────────────────────────────


@pytest.mark.parametrize("client", HOOKS)
def test_without_a_choice_no_hook_opens_a_graph(user, client):
    user.configure(TWO)
    graphs(user, "personal", "work")
    setup, file = HOOKS[client]
    user.kin(setup)
    stores = [user.home / name / "kindex.db" for name in (".kindex", ".kindex-work")]
    before = [content(store) for store in stores]
    for _ in range(2):  # a second session: it says so again
        ran = run_hooks(user, client, user.home / file)
        assert ran and all(code == 0 for _, code, _ in ran)
        said = [(event, out) for event, _, out in ran if "default_profile NAME" in out]
        if client == "grok":
            # Its only hook that can speak runs before every tool call.
            assert len(said) == (1 if _ == 0 else 0)
        else:
            assert len(said) == 1
        for event, out in said:
            assert out.count("\n") == 1
        if client in ("antigravity", "cursor", "grok"):
            assert all(json.loads(out) is not None for _, _, out in ran if out)
    assert [content(store) for store in stores] == before


def test_without_a_choice_the_packaged_plugin_opens_no_graph(user):
    user.configure(TWO)
    graphs(user, "personal", "work")
    stores = [user.home / name / "kindex.db" for name in (".kindex", ".kindex-work")]
    before = [content(store) for store in stores]
    ran = run_hooks(user, "claude", ROOT / "hooks/hooks.json")
    assert [code for _, code, _ in ran] == [0] * len(ran)
    [said] = [out for _, _, out in ran if out]
    assert "default_profile NAME" in said and said.count("\n") == 1
    server = shlex.quote(str(ROOT / "scripts/claude-plugin/kin-mcp"))
    for tool, arguments in (("search", {"query": "note"}), ("add", {"text": "a new note"})):
        answer = call_mcp(user, tool, arguments, command=server)
        assert "default_profile NAME" in answer and "\n" not in answer
    assert [content(store) for store in stores] == before
    save = [word.replace("NAME", "work") for word in command_in(said)]
    user.kin(*save)
    assert "the note of work" in run_hooks(user, "claude", ROOT / "hooks/hooks.json")[0][2]
    assert "the note of work" in call_mcp(user, "search", {"query": "note"}, command=server)


@pytest.mark.parametrize("name", ["personal", "work"])
def test_the_command_it_names_saves_the_choice(user, name):
    user.configure(TWO)
    graphs(user, "personal", "work")
    save = [word.replace("NAME", name) for word in command_in(prime(user))]
    refused, answer = call_mcp(user, "search", {"query": "note"}, save=save)
    assert "default_profile NAME" in refused
    assert f"the note of {name}" in answer  # the running server sees it
    assert f"the note of {name}" in prime(user)


def test_the_graph_of_no_profile_can_be_kept(user):
    user.configure({"profiles": {"work": TWO["profiles"]["work"]}})
    graphs(user, "work", legacy="the old note")
    line = prime(user)
    assert "the old note" not in line
    keep = re.findall(r"`kin ([^`]+)`", line)[1]
    user.kin(*shlex.split(keep))
    assert "the old note" in prime(user)
    assert "the old note" in call_mcp(user, "search", {"query": "note"})


@pytest.mark.parametrize("name", ["personal", "work"])
def test_a_saved_default_is_questioned_when_hooks_used_another_graph(user, name):
    """The variable outranked the default: a turn of the old hooks shows it."""
    user.configure({**TWO, "default_profile": "personal"})
    graphs(user, "personal", "work")
    user.kin("agent-stop-hook", "--adapter", "grok", "--conversation-id", "s", KIN_PROFILE="work")
    user.kin("agent-stop-hook", "--adapter", "grok", "--conversation-id", "s", KIN_PROFILE="personal")
    line = prime(user)
    assert "hooks used the graph of profile work before" in line and "the note of" not in line
    assert "the note of work" in prime(user, KIN_PROFILE="work")
    user.kin(*[word.replace("NAME", name) for word in command_in(line)])
    assert f"the note of {name}" in prime(user)


def test_an_explicit_config_file_is_the_one_the_command_names(user):
    user.configure(TWO)
    graphs(user, "personal", "work")
    other = user.home / "my kin.yaml"
    user.config.rename(other)
    line = user.kin("prime", "--for", "hook", "--config", str(other)).stdout
    user.kin(*[word.replace("NAME", "work") for word in command_in(line)])
    assert "the note of work" in user.kin("prime", "--for", "hook", "--config", str(other)).stdout


def test_commands_and_the_scheduler_go_on(user):
    user.configure(TWO)
    graphs(user, "personal", "work")
    assert "the note of personal" in user.kin("search", "note").stdout
    assert "degraded" not in user.kin("cron").stderr
    assert "profile: work" in user.kin("cron").stdout


def test_a_project_store_does_not_read_the_unchosen_graph_beside_it(user):
    user.configure({"profiles": {"work": TWO["profiles"]["work"]}})
    graphs(user, "work", legacy="the old note")
    subprocess.run(["git", "init", "-q", str(user.project)], check=True)
    user.kin("add", "the project's note", "--data-dir", str(user.project / ".kin/local"))
    assert "project's note" in prime(user)
    assert "project's note" in call_mcp(user, "search", {"query": "note", "graph": "project"})
    assert "default_graph_confirmed true" in call_mcp(user, "search", {"query": "note"})
    user.kin("config", "set", "--global", "default_graph_confirmed", "true")
    both = call_mcp(user, "search", {"query": "note"})
    assert "project's note" in both and "the old note" in both


# ── The name of the agent ─────────────────────────────────────────────


def lock(user, holder, old=True):
    """An open lock, as 0.57.0 recorded it unless ``old`` is false."""
    user.kin("add", "the shared note")
    user.kin("lock", "the shared note", KIN_AGENT_ID=holder)
    if old:
        with sqlite3.connect(user.home / ".kindex/kindex.db") as conn:
            conn.execute("UPDATE nodes SET extra = json_remove(extra, '$.lock.expires_at_epoch')")
    user.kin("add", "another note")


def test_an_open_lock_under_an_earlier_name_is_not_joined_by_a_new_one(user):
    lock(user, "agent-1")
    refused, locked = call_mcp(user, "lock_acquire", {"node_id": "another note"},
                               save=["config", "set", "--global", "agent_id", "agent-1"])
    assert command_in(refused) == ["config", "set", "--global", "agent_id", "NAME"] and "\n" not in refused
    assert "agent-1" in refused
    assert "agent-1" in locked and "Error" not in locked


def test_the_session_start_says_it_and_still_gives_the_context(user):
    lock(user, "agent-1")
    shown = prime(user)
    assert "another note" in shown and "agent_id NAME" in shown
    user.kin("config", "set", "--global", "agent_id", "agent-1")
    assert "agent_id NAME" not in prime(user)


@pytest.mark.parametrize("holder, old", [("agent-1", False), ("someone@another-machine", True), (None, True)])
def test_other_locks_say_nothing_about_this_agent(user, holder, old):
    """A later lock may be an agent's with a name of its own, working beside this one."""
    lock(user, holder or user.kin("whoami").stdout.split("Agent: ")[1].strip(), old)
    assert "agent_id" not in prime(user)
    assert "Error" not in call_mcp(user, "lock_acquire", {"node_id": "another note"})
