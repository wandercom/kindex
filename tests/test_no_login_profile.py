"""No agent hook Kindex installs loads the user's shell profile."""
import json
import re
import shlex
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from kindex import claude_install, cli, setup
from kindex.config import Config

ROOT = Path(__file__).resolve().parents[1]
CLIENTS = {
    "claude": (claude_install.install, "claude/settings.json"),
    "codex": (setup.install_codex_hooks, "codex/hooks.json"),
    "antigravity": (setup.install_antigravity_hooks, "antigravity/hooks.json"),
    "cursor": (setup.install_cursor_hooks, "cursor/hooks.json"),
    "grok": (setup.install_grok_hooks, "grok/hooks/kindex.json"),
}


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A home whose profile leaves a mark, and a `kin` that records its calls."""
    for name in (".profile", ".bash_profile", ".bash_login"):
        (tmp_path / name).write_text('touch "$HOME/profile-ran"\n')
    kin = tmp_path / "bin of mine" / "kin"
    kin.parent.mkdir()
    kin.write_text('#!/bin/sh\ncat >/dev/null\necho "$@" >> "$HOME/kin-ran"\n')
    kin.chmod(0o755)
    monkeypatch.setattr(setup, "_find_kin_path", lambda: str(kin))
    config = Config(data_dir=str(tmp_path / "data"), **{
        f"{name}_dir": str(tmp_path / name) for name in (*CLIENTS, "opencode", "gemini")})
    return SimpleNamespace(path=tmp_path, kin=str(kin), config=config,
                           env={"HOME": str(tmp_path), "PATH": "/usr/bin:/bin"})


def hook_commands(node):
    if isinstance(node, dict):
        return ([node["command"]] if "command" in node else []) + [
            command for value in node.values() for command in hook_commands(value)]
    return [command for value in node for command in hook_commands(value)] if isinstance(node, list) else []


def as_0_57_0_wrote_it(command):
    """The same hook as 0.57.0 and earlier installed it, spelled out here."""
    load = "source ~/.profile >/dev/null 2>&1 || true; "
    if command.startswith("/bin/bash -c 'payload="):
        return command.replace("/bin/bash -c", "/bin/bash -lc", 1).replace(
            "then exit 0; fi; ", "then exit 0; fi; " + load, 1)
    return "/bin/bash -lc '" + (load + "exec " + command).replace("'", "'\"'\"'") + "'"


def calls(home):
    ran = home.path / "kin-ran"
    return ran.read_text().splitlines() if ran.exists() else []


@pytest.mark.parametrize("client", CLIENTS)
def test_no_installed_hook_loads_the_profile(home, client):
    install, file = CLIENTS[client]
    install(home.config)
    commands = hook_commands(json.loads((home.path / file).read_text()))
    assert commands
    for command in commands:
        subprocess.run(["sh", "-c", command], check=True, input="{}", text=True, env=home.env)
    assert len(calls(home)) == len(commands)
    assert not (home.path / "profile-ran").exists()


@pytest.mark.parametrize("client", CLIENTS)
def test_setup_replaces_the_hooks_that_did_and_nothing_else(home, client):
    install, file = CLIENTS[client]
    path = home.path / file
    install(home.config)
    fresh = json.loads(path.read_text())

    def old(node):
        if isinstance(node, dict):
            return {key: as_0_57_0_wrote_it(value) if key == "command" else old(value)
                    for key, value in node.items()}
        return [old(value) for value in node] if isinstance(node, list) else node

    path.write_text(json.dumps(old(fresh)))
    for record in path.parent.glob("kindex-*.json"):   # earlier releases left no record
        record.unlink()
    assert any(".profile" in command for command in hook_commands(json.loads(path.read_text())))
    foreign = None
    if client in ("claude", "codex"):
        foreign = "source ~/.profile; my-own-hook"
        data = json.loads(path.read_text())
        next(iter(data["hooks"].values())).append({"matcher": "", "hooks": [
            {"type": "command", "command": foreign}]})
        path.write_text(json.dumps(data))

    install(home.config)
    left = hook_commands(json.loads(path.read_text()))
    assert sorted(left) == sorted(hook_commands(fresh) + ([foreign] if foreign else []))


def test_the_opencode_plugin_does_not_load_the_profile(home):
    runtime = shutil.which("bun") or shutil.which("node")
    if not runtime:
        pytest.skip("needs bun or node")
    setup.install_opencode_hooks(home.config)
    plugin = home.path / "opencode/plugin/kindex.js"
    module = home.path / "plugin.mjs"
    module.write_text(plugin.read_text())
    (home.path / "run.mjs").write_text("""
import { spawnSync } from "node:child_process";
import { KindexPlugin } from "./plugin.mjs";
// What Bun's shell does with an interpolated array: one word per item.
const $ = (_text, words) => {
  const run = async () => {const r = spawnSync(words[0], words.slice(1), {input: ""});
    return {exitCode: r.status, stdout: r.stdout};};
  const call = {cwd: () => call, quiet: () => call, nothrow: run};
  return call;
};
const hooks = await KindexPlugin({directory: process.cwd(), $, client: {}});
const user = {info: {id: "m", role: "user", sessionID: "s"}, parts: [{type: "text", text: "hi"}]};
await hooks["chat.message"]({sessionID: "s"}, {message: user.info, parts: user.parts});
await hooks["experimental.chat.messages.transform"]({}, {messages: [user]});
await hooks["experimental.chat.system.transform"]({sessionID: "s"}, {system: []});
await hooks["experimental.session.compacting"]({sessionID: "s"}, {context: []});
""")
    done = subprocess.run([runtime, "run.mjs"], cwd=home.path, env=home.env,
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    assert sorted(calls(home)) == [
        "compact-hook --emit-context",
        "prime --for hook --adapter opencode",
        "supervisor-hook --adapter opencode --json",
    ]
    assert not (home.path / "profile-ran").exists()


def test_setup_replaces_an_opencode_plugin_that_did(home):
    plugin = home.path / "opencode/plugin/kindex.js"
    plugin.parent.mkdir(parents=True)
    plugin.write_text('spawn("bash", ["-lc", "source ~/.profile"])')
    assert setup.install_opencode_hooks(home.config)[0].startswith("Updated")
    assert ".profile" not in plugin.read_text()
    assert json.dumps([home.kin]) in plugin.read_text()


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
@pytest.mark.parametrize("heading", ["## Kindex memory", "## Kindex (REQUIRED -- follow these in every session)"])
@pytest.mark.parametrize("command, file", [
    (["setup-agents-md", "--install", "--global"], ".codex/AGENTS.md"),
    (["setup-gemini-md", "--install"], ".gemini/GEMINI.md"),
    (["setup-antigravity-md", "--install"], ".gemini/GEMINI.md"),
    (["setup-cursor-rules", "--install"], ".cursor/rules/kindex.mdc"),
    (["setup-grok-rules", "--install"], ".grok/rules/kindex.md"),
])
def test_setup_takes_the_profile_out_of_installed_instructions(tmp_path, monkeypatch, command, file, heading, newline):
    monkeypatch.setenv("HOME", str(tmp_path))
    path = tmp_path / file
    monkeypatch.setattr("sys.argv", ["kin", *command])
    cli.main()
    section = ("### Startup environment\n- At the start of each session, source `~/.profile` into the shell "
               "environment before running project commands when feasible.\n\n")
    # The same words outside Kindex's own section are the user's, before the block and after it.
    same = section + "### Session lifecycle\n- Mine.\n\n"
    mine = "# Mine\n\n- I source `~/.profile` myself. Don’t.\n\n" + same
    after = "\n" + same + "# Also mine\n\n" + same
    installed = path.read_text(encoding="utf-8").replace("## Kindex memory", heading)
    assert installed.count("### Session lifecycle\n") == 1
    wanted = (mine + installed + after).replace("\n", newline).encode()
    path.write_bytes((mine + installed.replace("### Session lifecycle\n", section + "### Session lifecycle\n")
                      + after).replace("\n", newline).encode())
    cli.main()
    assert path.read_bytes() == wanted
    cli.main()
    assert path.read_bytes() == wanted


def plugin_commands():
    """Every command the packaged Claude plugin starts: its hooks and its MCP server."""
    server = json.loads((ROOT / ".claude-plugin/plugin.json").read_text())["mcpServers"]["kindex"]
    return [*hook_commands(json.loads((ROOT / "hooks/hooks.json").read_text())),
            shlex.join([server["command"].replace("${CLAUDE_PLUGIN_ROOT}", str(ROOT)), *server["args"]])]


@pytest.mark.parametrize("command, name", [
    *((command, "kin-mcp" if command.endswith("kin-mcp") else "kin") for command in plugin_commands()),
    (plugin_commands()[-1], "uvx"),
])
@pytest.mark.parametrize("where", ["bin", ".local/bin"])
def test_the_packaged_plugin_runs_without_the_profile(home, command, name, where):
    """`where` is on PATH or is not, as in an app started from the desktop."""
    program = home.path / where / name
    program.parent.mkdir(parents=True, exist_ok=True)
    program.write_text(f'#!/bin/sh\ncat >/dev/null\necho "{name} $@" >> "$HOME/kin-ran"\n')
    program.chmod(0o755)
    env = {**home.env, "CLAUDE_PLUGIN_ROOT": str(ROOT)}
    if where == "bin":
        env["PATH"] = f"{program.parent}:{env['PATH']}"
    subprocess.run(["sh", "-c", command], check=True, input="{}", text=True, env=env)
    ran = calls(home)
    assert len(ran) == 1 and ran[0].split()[0] == name
    if name == "uvx":
        assert re.fullmatch(r"uvx --from kindex\[mcp\]==[0-9.]+ kin-mcp", ran[0])
    assert not (home.path / "profile-ran").exists()


def test_the_packaged_mcp_server_prefers_an_installed_kindex_to_uvx(home):
    for name in ("kin-mcp", "uvx"):
        program = home.path / ".local/bin" / name
        program.parent.mkdir(parents=True, exist_ok=True)
        program.write_text(f'#!/bin/sh\necho "{name}" >> "$HOME/kin-ran"\n')
        program.chmod(0o755)
    subprocess.run([ROOT / "scripts/claude-plugin/kin-mcp"], check=True, env=home.env)
    assert calls(home) == ["kin-mcp"]
