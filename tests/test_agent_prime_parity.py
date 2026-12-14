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
    start = [entry["command"] for entry in hooks["sessionStart"]]
    assert sum("prime --for hook --adapter cursor" in c for c in start) == 1
    assert sum("supervisor-hook --adapter cursor" in c for c in start) == 1
    assert not any("prime" in entry["command"] for entry in hooks["stop"])
    uninstall_cursor_hooks(config)
    after = json.loads((tmp_path / "cursor/hooks.json").read_text()).get("hooks", {})
    assert "sessionStart" not in after


def test_prime_renders_cursor_session_start_context(tmp_path):
    env = dict(os.environ, HOME=str(tmp_path / "home"))
    done = subprocess.run(
        [sys.executable, "-m", "kindex.cli", "prime", "--for", "hook", "--adapter", "cursor",
         "--data-dir", str(tmp_path / "graph")],
        capture_output=True, text=True, env=env, timeout=60, cwd=tmp_path)
    assert done.returncode == 0, done.stderr
    assert "Kindex" in json.loads(done.stdout)["additional_context"]
