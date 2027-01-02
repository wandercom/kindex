"""Release surfaces that must move together."""

from __future__ import annotations

import ast
import asyncio
import json
import re
import tomllib
from pathlib import Path

import pytest

import kindex
from kindex.archive import DEFAULT_ARCHIVE_MIN_AGE_DAYS
from kindex.cli import build_parser


ROOT = Path(__file__).resolve().parents[1]


def test_source_distribution_explicitly_excludes_private_runtime_state():
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    excluded = config["tool"]["hatch"]["build"]["targets"]["sdist"]["exclude"]
    assert "/.kin/local" in excluded
    assert "/.kin/local/**" in excluded


def test_version_is_consistent_across_release_surfaces():
    version = kindex.__version__
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    registry = json.loads((ROOT / "server.json").read_text(encoding="utf-8"))
    card = json.loads(
        (ROOT / "docs/.well-known/mcp/server-card.json").read_text(encoding="utf-8")
    )
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    docs = (ROOT / "docs/index.html").read_text(encoding="utf-8")
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")

    assert project["version"] == version
    assert registry["version"] == version
    assert registry["packages"][0]["version"] == version
    assert card["serverInfo"]["version"] == version
    for manifest in (
        ".claude-plugin/plugin.json",
        "src/kindex/claude_modern/.claude-plugin/plugin.json",
        "src/kindex/claude_crib/.claude-plugin/plugin.json",
    ):
        assert json.loads((ROOT / manifest).read_text(encoding="utf-8"))["version"] == version
    launcher = (ROOT / "scripts/claude-plugin/kin-mcp").read_text(encoding="utf-8")
    assert re.findall(r"kindex\[mcp\]==([0-9.]+)", launcher) == [version]
    assert f"version-{version}-purple" in readme
    assert f"v{version}" in docs
    assert re.search(rf"^## \[{re.escape(version)}\]", changelog, re.MULTILINE)


def test_public_command_counts_match_registered_surfaces():
    docs = (ROOT / "docs/index.html").read_text(encoding="utf-8")
    mcp_source = (ROOT / "src/kindex/mcp_server.py").read_text(encoding="utf-8")
    mcp_tree = ast.parse(mcp_source)
    tool_names = [
        node.name
        for node in ast.walk(mcp_tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and any(
            (
                isinstance(decorator, ast.Call)
                and (
                    isinstance(decorator.func, ast.Name)
                    and decorator.func.id in {"_tool", "_readonly_query_tool"}
                    or isinstance(decorator.func, ast.Attribute)
                    and isinstance(decorator.func.value, ast.Name)
                    and decorator.func.value.id == "mcp"
                    and decorator.func.attr == "tool"
                )
            )
            or (
                isinstance(decorator, ast.Name)
                and decorator.id == "_readonly_query_tool"
            )
            for decorator in node.decorator_list
        )
    ]
    tool_count = len(tool_names)
    card = json.loads(
        (ROOT / "docs/.well-known/mcp/server-card.json").read_text(encoding="utf-8")
    )
    card_tools = card["capabilities"]["tools"]
    choices = next(
        action.choices
        for action in build_parser()._actions
        if getattr(action, "choices", None)
    )

    assert f"{tool_count} MCP Tools" in docs
    assert f"full MCP server exposes {tool_count} tools" in (ROOT / "README.md").read_text()
    assert tool_count == 88
    assert "candidate_replay" in card_tools
    assert "context_evidence_manifest" in card_tools
    assert len(card_tools) == len(set(card_tools)), "Server card lists duplicate MCP tools"
    assert set(card_tools) == set(tool_names)
    assert "context-evidence" in choices
    assert len(choices) >= 80
    assert "80+ CLI Commands" in docs


def test_full_mcp_catalog_matches_server_card():
    """Check what full clients can actually discover, including both read tools."""
    pytest.importorskip("mcp")
    from kindex.mcp_server import mcp

    card = json.loads((ROOT / "docs/.well-known/mcp/server-card.json").read_text())
    tools = asyncio.run(mcp.list_tools())
    assert sorted(tool.name for tool in tools) == sorted(card["capabilities"]["tools"])
    by_name = {tool.name: tool for tool in tools}
    for name in ("candidate_replay", "context_evidence_manifest"):
        assert by_name[name].annotations.readOnlyHint is True
        assert by_name[name].inputSchema["additionalProperties"] is False


def test_documented_archive_age_matches_the_runtime_default():
    age = f"{DEFAULT_ARCHIVE_MIN_AGE_DAYS} days"

    assert age in (ROOT / "README.md").read_text(encoding="utf-8")
    assert age in (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert age in (ROOT / "docs/human-guide.md").read_text(encoding="utf-8")
    assert age in (ROOT / "docs/llms-full.txt").read_text(encoding="utf-8")


def test_documented_migration_snapshots_are_outside_merge_rotation():
    for relative_path in (
        "README.md",
        "CHANGELOG.md",
        "docs/human-guide.md",
        "docs/llms-full.txt",
    ):
        text = (ROOT / relative_path).read_text(encoding="utf-8")
        assert "migrations/" in text
        assert "ten-file" in text


def _tracked_files(directory: str) -> list[Path]:
    """The files Git tracks under `directory`; every file when ROOT is not
    the top of its own Git checkout (an unpacked sdist, possibly inside some
    other repository, where Git would list nothing)."""
    import subprocess

    everything = list((ROOT / directory).rglob("*"))
    try:
        top = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"], cwd=ROOT,
            capture_output=True, text=True, check=True, timeout=30,
        ).stdout.strip()
        if Path(top).resolve() != ROOT.resolve():
            return everything
        listed = subprocess.run(
            ["git", "ls-files", "-z", "--", directory], cwd=ROOT,
            capture_output=True, check=True, timeout=30,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return everything
    return [ROOT / name for name in listed.decode().split("\0") if name]


def test_published_pages_leave_out_internal_reviews_and_home_paths():
    workflow = (ROOT / ".github" / "workflows" / "pages.yml").read_text(encoding="utf-8")
    assert 'rm -rf "$RUNNER_TEMP/site/reviews"' in workflow
    assert "path: docs\n" not in workflow
    # Examples name a made-up user; no tracked doc carries a real home path.
    # Untracked and ignored files (a local review draft) are not published.
    for path in _tracked_files("docs"):
        if path.is_file() and path.suffix in {".md", ".html", ".json", ".txt"}:
            homes = set(re.findall(r"/Users/([A-Za-z0-9._-]+)/", path.read_text(errors="replace")))
            assert homes <= {"alice"}, (path, homes)


def test_a_nested_unpacked_tree_is_checked_whole(tmp_path, monkeypatch):
    """ROOT inside another repository is not that repository: every file is read."""
    import subprocess
    import sys

    outer = tmp_path / "outer"
    inner = outer / "vendor" / "kindex"
    (inner / "docs").mkdir(parents=True)
    (inner / "docs" / "page.md").write_text("x")
    subprocess.run(["git", "init", "-q", str(outer)], check=True)
    monkeypatch.setattr(sys.modules[__name__], "ROOT", inner)
    assert _tracked_files("docs") == [inner / "docs" / "page.md"]


def _sync_repo(tmp_path):
    import shutil
    import subprocess
    repo = tmp_path / "repo"
    (repo / "scripts/claude-plugin").mkdir(parents=True)
    (repo / "src/kindex").mkdir(parents=True)
    shutil.copy(ROOT / "scripts/sync-version.sh", repo / "scripts/sync-version.sh")
    (repo / "pyproject.toml").write_text('[project]\nversion = "9.9.9"\n')
    (repo / "CHANGELOG.md").write_text("## [9.9.9] - 2099-01-01\n")
    (repo / "src/kindex/mcp_server.py").write_text("")
    (repo / "src/kindex/__init__.py").write_text('__version__ = "0.0.1"\n')
    launcher = repo / "scripts/claude-plugin/kin-mcp"
    launcher.write_text("exec uvx --from 'kindex[mcp]==0.0.1' kin-mcp \"$@\"\n")
    launcher.chmod(0o755)
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", "-A"], check=True)
    subprocess.run([*git, "commit", "-qm", "init"], check=True)
    return repo, launcher


def _sync(repo):
    import subprocess
    return subprocess.run(["bash", "scripts/sync-version.sh"], cwd=repo,
                          capture_output=True, text=True, timeout=60)


def test_sync_version_updates_versions_and_keeps_the_launcher_executable(tmp_path):
    import os
    repo, launcher = _sync_repo(tmp_path)
    done = _sync(repo)
    assert done.returncode == 0, done.stderr
    assert "kindex[mcp]==9.9.9" in launcher.read_text()
    assert '"9.9.9"' in (repo / "src/kindex/__init__.py").read_text()
    assert os.access(launcher, os.X_OK)
    assert not [p for p in launcher.parent.iterdir() if p.name != "kin-mcp"]


def test_sync_version_fails_when_a_file_cannot_be_rewritten(tmp_path):
    repo, launcher = _sync_repo(tmp_path)
    version = repo / "src/kindex/__init__.py"
    version.chmod(0o000)
    try:
        done = _sync(repo)
    finally:
        version.chmod(0o644)
    assert done.returncode != 0
    assert "could not update" in done.stderr
    assert version.read_text() == '__version__ = "0.0.1"\n'
