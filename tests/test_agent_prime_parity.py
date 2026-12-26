"""Every supported agent gets the session-start prime, and the Claude plugin can start."""
import json
import os
import subprocess
import sys
from pathlib import Path

from kindex.config import Config
from kindex.setup import install_cursor_hooks, uninstall_cursor_hooks

ROOT = Path(__file__).resolve().parents[1]


def test_claude_plugin_launchers_are_executable():
    # Claude Code spawns the plugin's MCP command directly: without the exec bit it fails
    # with EACCES and agents report that Kindex is down.
    manifest = json.loads((ROOT / ".claude-plugin/plugin.json").read_text())
    command = manifest["mcpServers"]["kindex"]["command"].replace("${CLAUDE_PLUGIN_ROOT}", str(ROOT))
    for path in [Path(command), *(ROOT / "scripts/claude-plugin").iterdir()]:
        assert os.access(path, os.X_OK), f"{path} is not executable"


def test_cursor_install_adds_the_session_start_prime_once_and_uninstall_removes_it(tmp_path):
    config = Config(cursor_dir=str(tmp_path / "cursor"))
    install_cursor_hooks(config)
    install_cursor_hooks(config)
    hooks = json.loads((tmp_path / "cursor/hooks.json").read_text())["hooks"]
    start = [_kin_args(entry["command"]) for entry in hooks["sessionStart"]]
    assert start.count(["prime", "--for", "hook", "--adapter", "cursor"]) == 1
    assert start.count(["supervisor-hook", "--adapter", "cursor"]) == 1
    assert all(_kin_args(e["command"])[0] != "prime" for e in hooks["stop"])
    uninstall_cursor_hooks(config)
    after = json.loads((tmp_path / "cursor/hooks.json").read_text()).get("hooks", {})
    assert "sessionStart" not in after


def test_cursor_install_leaves_a_users_own_prime_hook_on_other_events(tmp_path):
    (tmp_path / "cursor").mkdir()
    config = Config(cursor_dir=str(tmp_path / "cursor"))
    mine = {"command": "kin prime --for hook --adapter cursor", "timeout": 5}
    (tmp_path / "cursor/hooks.json").write_text(json.dumps(
        {"version": 1, "hooks": {"postToolUse": [mine]}}))
    install_cursor_hooks(config)
    uninstall_cursor_hooks(config)
    hooks = json.loads((tmp_path / "cursor/hooks.json").read_text())["hooks"]
    assert hooks["postToolUse"] == [mine]


def _kin_args(command):
    """The kin arguments of an installed hook, for either supported launcher:
    `kin ...` or `<python> -m kindex.cli ...`."""
    import shlex
    parts = shlex.split(shlex.split(command)[-1].split("exec ", 1)[1])
    if parts[1:3] == ["-m", "kindex.cli"]:
        return parts[3:]
    assert Path(parts[0]).name == "kin", parts
    return parts[1:]


def test_cursor_prime_installed_without_kin_on_path_runs_through_python(tmp_path, monkeypatch):
    import shutil
    monkeypatch.setattr(shutil, "which", lambda name, *a, **k: None)
    config = Config(cursor_dir=str(tmp_path / "cursor"))
    install_cursor_hooks(config)
    hooks = json.loads((tmp_path / "cursor/hooks.json").read_text())["hooks"]
    prime = next(e["command"] for e in hooks["sessionStart"]
                 if _kin_args(e["command"])[0] == "prime")
    assert "-m kindex.cli" in prime
    project = tmp_path / "project"
    (project / ".git").mkdir(parents=True)
    home = tmp_path / "home"
    home.mkdir()
    done = subprocess.run(
        prime, shell=True, cwd=config.cursor_path, capture_output=True, text=True, timeout=60,
        input=json.dumps({"hook_event_name": "sessionStart", "workspace_roots": [str(project)]}),
        env={"HOME": str(home), "PATH": "/usr/bin:/bin"})
    assert done.returncode == 0, done.stderr
    assert "Kindex" in json.loads(done.stdout)["additional_context"]


def test_cursor_prime_relative_config_matches_absolute_from_a_separate_hook_dir(tmp_path):
    hook_dir = tmp_path / "hookdir"
    hook_dir.mkdir()
    (hook_dir / "kin.yaml").write_text(f"data_dir: {tmp_path / 'graph'}\n")
    project = tmp_path / "project"
    (project / ".git").mkdir(parents=True)
    payload = json.dumps({"hook_event_name": "sessionStart", "workspace_roots": [str(project)]})
    env = dict(os.environ, HOME=str(tmp_path / "home"))

    def prime(*config):
        done = subprocess.run(
            [sys.executable, "-m", "kindex.cli", "prime", "--for", "hook", "--adapter", "cursor",
             *config], input=payload, cwd=hook_dir, capture_output=True, text=True, env=env,
            timeout=60)
        assert done.returncode == 0, done.stderr
        return json.loads(done.stdout)["additional_context"]

    relative = prime("--config", "kin.yaml", "--data-dir", "graph")
    absolute = prime("--config", str(hook_dir / "kin.yaml"), "--data-dir", str(hook_dir / "graph"))
    assert "degraded" not in relative
    assert relative == absolute


def _prime_args(tmp_path, **extra):
    from argparse import Namespace
    return Namespace(output_for="hook", adapter="cursor", project_path=None, config=None,
                     profile=None, data_dir=str(tmp_path / "graph"), codebook=False,
                     topic=None, tokens=750, conversation_id=None, agent_instance=None,
                     command="prime", **extra)


def test_cursor_prime_uses_the_native_workspace_not_the_hook_cwd(tmp_path, monkeypatch):
    import io
    from kindex import cli, hooks
    project = tmp_path / "project"
    (project / ".git").mkdir(parents=True)
    cursor_home = tmp_path / "home" / ".cursor"
    cursor_home.mkdir(parents=True)
    seen = {}

    def fake_prime(store, **kwargs):
        seen.update(project_path=kwargs.get("project_path"), cwd=os.getcwd())
        return "## Kindex Context"
    monkeypatch.setattr(hooks, "prime_context", fake_prime)
    monkeypatch.chdir(cursor_home)
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(
        {"hook_event_name": "sessionStart", "workspace_roots": [str(project)]})))
    cli.cmd_prime(_prime_args(tmp_path))
    assert Path(seen["project_path"]).resolve() == project.resolve()
    assert Path(seen["cwd"]).resolve() == project.resolve()


def test_cursor_prime_refuses_ambiguous_workspaces(tmp_path, monkeypatch, capsys):
    import io
    from kindex import cli
    roots = []
    for name in ("a", "b"):
        (tmp_path / name / ".git").mkdir(parents=True)
        roots.append(str(tmp_path / name))
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps({"workspace_roots": roots})))
    cli.cmd_prime(_prime_args(tmp_path))
    assert json.loads(capsys.readouterr().out) == {}


def test_degraded_cursor_prime_is_still_json(tmp_path):
    from kindex import cli
    out = cli._degraded_hook_output(_prime_args(tmp_path), RuntimeError("db corrupt"))
    assert "degraded" in json.loads(out)["additional_context"]


def test_prime_renders_cursor_session_start_context(tmp_path):
    env = dict(os.environ, HOME=str(tmp_path / "home"))
    done = subprocess.run(
        [sys.executable, "-m", "kindex.cli", "prime", "--for", "hook", "--adapter", "cursor",
         "--data-dir", str(tmp_path / "graph")],
        input=json.dumps({"workspace_roots": [str(tmp_path)]}),
        capture_output=True, text=True, env=env, timeout=60, cwd=tmp_path)
    assert done.returncode == 0, done.stderr
    assert "Kindex" in json.loads(done.stdout)["additional_context"]
