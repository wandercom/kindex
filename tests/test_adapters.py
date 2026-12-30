"""Tests for adapters (GitHub, git hooks, file watcher) and adapter protocol."""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest
from kindex.adapters.base import Adapter, AdapterMeta, AdapterOption, IngestResult
from kindex.config import Config
from kindex.store import Store


@pytest.fixture
def store(tmp_path):
    cfg = Config(data_dir=str(tmp_path))
    s = Store(cfg)
    yield s
    s.close()


class TestGitHubAdapter:
    def test_gh_not_available(self):
        from kindex.adapters.github import is_gh_available
        with patch("subprocess.run", side_effect=FileNotFoundError):
            assert is_gh_available() is False

    def test_ingest_issues_mock(self, store):
        """Mock gh CLI to test issue ingestion."""
        from kindex.adapters.github import ingest_issues

        mock_issues = [
            {
                "number": 1,
                "title": "Test issue",
                "body": "Issue body text",
                "state": "OPEN",
                "labels": [{"name": "bug"}],
                "author": {"login": "testuser"},
                "createdAt": "2026-02-24T10:00:00Z",
                "url": "https://github.com/test/repo/issues/1"
            }
        ]

        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = json.dumps(mock_issues)

        with patch("subprocess.run", return_value=mock_result):
            count = ingest_issues(store, "test/repo")

        assert count == 1
        node = store.get_node("gh-issue-test-repo-1")
        assert node is not None
        assert "#1: Test issue" in node["title"]
        assert "github" in node.get("domains", [])

    def test_ingest_prs_mock(self, store):
        from kindex.adapters.github import ingest_prs

        mock_prs = [
            {
                "number": 10,
                "title": "Add feature",
                "body": "PR description",
                "state": "MERGED",
                "labels": [],
                "author": {"login": "dev"},
                "createdAt": "2026-02-23T10:00:00Z",
                "url": "https://github.com/test/repo/pulls/10",
                "mergedAt": "2026-02-24T10:00:00Z"
            }
        ]

        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = json.dumps(mock_prs)

        with patch("subprocess.run", return_value=mock_result):
            count = ingest_prs(store, "test/repo")

        assert count == 1
        node = store.get_node("gh-pr-test-repo-10")
        assert node is not None
        assert node["status"] == "archived"  # merged

    def test_ingest_issues_skips_existing(self, store):
        """Already-ingested issues should be skipped."""
        from kindex.adapters.github import ingest_issues

        # Pre-create the node
        store.add_node("Test issue", node_id="gh-issue-test-repo-1")

        mock_issues = [{"number": 1, "title": "Test issue", "body": "",
                        "state": "OPEN", "labels": [], "author": {"login": "x"},
                        "createdAt": "2026-02-24T10:00:00Z", "url": ""}]

        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = json.dumps(mock_issues)

        with patch("subprocess.run", return_value=mock_result):
            count = ingest_issues(store, "test/repo")

        assert count == 0  # skipped

    def test_ingest_issues_returns_zero_on_failure(self, store):
        """If gh command fails, return 0."""
        from kindex.adapters.github import ingest_issues

        mock_result = MagicMock()
        mock_result.returncode = 1
        mock_result.stdout = ""

        with patch("subprocess.run", return_value=mock_result):
            count = ingest_issues(store, "test/repo")

        assert count == 0

    def test_ingest_prs_closed_is_archived(self, store):
        """CLOSED PRs should have status=archived."""
        from kindex.adapters.github import ingest_prs

        mock_prs = [
            {
                "number": 5,
                "title": "Closed PR",
                "body": "",
                "state": "CLOSED",
                "labels": [],
                "author": {"login": "dev"},
                "createdAt": "2026-02-20T10:00:00Z",
                "url": "https://github.com/test/repo/pulls/5",
                "mergedAt": None
            }
        ]

        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = json.dumps(mock_prs)

        with patch("subprocess.run", return_value=mock_result):
            count = ingest_prs(store, "test/repo")

        assert count == 1
        node = store.get_node("gh-pr-test-repo-5")
        assert node["status"] == "archived"

    def test_ingest_prs_open_is_active(self, store):
        """OPEN PRs should have status=active."""
        from kindex.adapters.github import ingest_prs

        mock_prs = [
            {
                "number": 7,
                "title": "Open PR",
                "body": "WIP",
                "state": "OPEN",
                "labels": [{"name": "enhancement"}],
                "author": {"login": "dev"},
                "createdAt": "2026-02-24T10:00:00Z",
                "url": "https://github.com/test/repo/pulls/7",
                "mergedAt": None
            }
        ]

        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = json.dumps(mock_prs)

        with patch("subprocess.run", return_value=mock_result):
            count = ingest_prs(store, "test/repo")

        assert count == 1
        node = store.get_node("gh-pr-test-repo-7")
        assert node["status"] == "active"

    def test_gh_available_when_authenticated(self):
        """When gh auth status succeeds, is_gh_available returns True."""
        from kindex.adapters.github import is_gh_available

        mock_result = MagicMock()
        mock_result.returncode = 0

        with patch("subprocess.run", return_value=mock_result):
            assert is_gh_available() is True

    def test_gh_timeout_returns_false(self):
        """Timeout during gh auth check returns False."""
        from kindex.adapters.github import is_gh_available

        with patch("subprocess.run", side_effect=subprocess.TimeoutExpired(cmd="gh", timeout=5)):
            assert is_gh_available() is False


class TestGitHooksAdapter:
    def test_install_hooks(self, tmp_path):
        """Install git hooks in a mock repo."""
        from kindex.adapters.git_hooks import install_hooks

        # Create a mock git repo structure
        git_dir = tmp_path / ".git" / "hooks"
        git_dir.mkdir(parents=True)

        cfg = Config(data_dir=str(tmp_path))
        actions = install_hooks(str(tmp_path), cfg)

        assert any("post-commit" in a for a in actions)
        assert any("pre-push" in a for a in actions)

        # Verify hooks are executable
        assert (git_dir / "post-commit").exists()
        assert (git_dir / "pre-push").exists()

    def test_install_hooks_idempotent(self, tmp_path):
        from kindex.adapters.git_hooks import install_hooks

        git_dir = tmp_path / ".git" / "hooks"
        git_dir.mkdir(parents=True)

        cfg = Config(data_dir=str(tmp_path))
        install_hooks(str(tmp_path), cfg)
        actions2 = install_hooks(str(tmp_path), cfg)

        assert any("already" in a for a in actions2)

    def test_uninstall_hooks(self, tmp_path):
        from kindex.adapters.git_hooks import install_hooks, uninstall_hooks

        git_dir = tmp_path / ".git" / "hooks"
        git_dir.mkdir(parents=True)

        cfg = Config(data_dir=str(tmp_path))
        install_hooks(str(tmp_path), cfg)
        actions = uninstall_hooks(str(tmp_path))

        assert any("Removed" in a for a in actions)

    def test_install_hooks_not_git_repo(self, tmp_path):
        """Should return error if not a git repo."""
        from kindex.adapters.git_hooks import install_hooks

        cfg = Config(data_dir=str(tmp_path))
        actions = install_hooks(str(tmp_path), cfg)

        assert any("not a git repository" in a for a in actions)

    def test_ingest_recent_commits_mock(self, store):
        from kindex.adapters.git_hooks import ingest_recent_commits

        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = "abc12345|Add feature X|John Doe|2026-02-24T10:00:00-05:00\ndef67890|Fix bug in Y|Jane|2026-02-23T10:00:00-05:00\n"

        with patch("subprocess.run", return_value=mock_result):
            count = ingest_recent_commits(store, "/tmp/fake-repo")

        assert count == 2
        assert store.get_node("commit-abc12345") is not None
        assert store.get_node("commit-def67890") is not None

    def test_ingest_commits_skips_existing(self, store):
        """Already-ingested commits should be skipped."""
        from kindex.adapters.git_hooks import ingest_recent_commits

        # Pre-create the node
        store.add_node("Add feature X", node_id="commit-abc12345")

        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = "abc12345|Add feature X|John Doe|2026-02-24T10:00:00-05:00\n"

        with patch("subprocess.run", return_value=mock_result):
            count = ingest_recent_commits(store, "/tmp/fake-repo")

        assert count == 0

    def test_ingest_commits_git_not_available(self, store):
        """Should return 0 if git is not available."""
        from kindex.adapters.git_hooks import ingest_recent_commits

        with patch("subprocess.run", side_effect=FileNotFoundError):
            count = ingest_recent_commits(store, "/tmp/fake-repo")

        assert count == 0

    def test_uninstall_no_hooks(self, tmp_path):
        """Uninstall when no hooks exist should report nothing found."""
        from kindex.adapters.git_hooks import uninstall_hooks

        git_dir = tmp_path / ".git" / "hooks"
        git_dir.mkdir(parents=True)

        actions = uninstall_hooks(str(tmp_path))
        assert any("No Kindex hooks found" in a for a in actions)


class TestFileAdapter:
    def test_sha256_file(self, tmp_path):
        from kindex.adapters.files import sha256_file

        f = tmp_path / "test.txt"
        f.write_text("hello world")

        h = sha256_file(f)
        assert len(h) == 64  # SHA-256 hex digest

        # Same content = same hash
        f2 = tmp_path / "test2.txt"
        f2.write_text("hello world")
        assert sha256_file(f2) == h

    def test_sha256_different_content(self, tmp_path):
        from kindex.adapters.files import sha256_file

        f1 = tmp_path / "a.txt"
        f1.write_text("hello")

        f2 = tmp_path / "b.txt"
        f2.write_text("world")

        assert sha256_file(f1) != sha256_file(f2)

    def test_scan_registered_files(self, store, tmp_path):
        from kindex.adapters.files import scan_registered_files

        # Create a file and register it
        test_file = tmp_path / "notes.txt"
        test_file.write_text("Initial content")

        nid = store.add_node("My Notes",
                             extra={"file_paths": [str(test_file)]})

        # First scan should detect the file
        count = scan_registered_files(store)
        assert count == 1

        # Same content, no change
        count2 = scan_registered_files(store)
        assert count2 == 0

        # Modify the file
        test_file.write_text("Updated content!!!")
        count3 = scan_registered_files(store)
        assert count3 == 1

    def test_scan_registered_files_missing_file(self, store, tmp_path):
        """Missing files should not crash the scan."""
        from kindex.adapters.files import scan_registered_files

        nid = store.add_node("Ghost Notes",
                             extra={"file_paths": [str(tmp_path / "nonexistent.txt")]})

        count = scan_registered_files(store)
        assert count == 0

    def test_ingest_directory(self, store, tmp_path):
        from kindex.adapters.files import ingest_directory

        # Create some test files
        (tmp_path / "notes.md").write_text("# My Notes\nSome content")
        (tmp_path / "todo.txt").write_text("TODO: finish tests")
        (tmp_path / "code.py").write_text("# Not included by default")

        count = ingest_directory(store, tmp_path)
        assert count == 2  # md and txt only

        # Verify node content
        nodes = store.all_nodes(node_type="document")
        titles = [n["title"] for n in nodes]
        assert any("Notes" in t for t in titles)

    def test_ingest_directory_custom_extensions(self, store, tmp_path):
        from kindex.adapters.files import ingest_directory

        (tmp_path / "script.py").write_text("print('hello')")

        count = ingest_directory(store, tmp_path, extensions=[".py"])
        assert count == 1

    def test_ingest_directory_skips_hidden(self, store, tmp_path):
        """Hidden/dot directories should be skipped."""
        from kindex.adapters.files import ingest_directory

        hidden_dir = tmp_path / ".hidden"
        hidden_dir.mkdir()
        (hidden_dir / "secret.md").write_text("secret")
        (tmp_path / "visible.md").write_text("visible")

        count = ingest_directory(store, tmp_path)
        assert count == 1  # only visible.md

    def test_ingest_directory_idempotent(self, store, tmp_path):
        """Running ingest twice should not create duplicate nodes."""
        from kindex.adapters.files import ingest_directory

        (tmp_path / "notes.md").write_text("# Notes")

        count1 = ingest_directory(store, tmp_path)
        assert count1 == 1

        count2 = ingest_directory(store, tmp_path)
        assert count2 == 0  # already exists

    def test_ingest_directory_nonexistent(self, store, tmp_path):
        """Non-existent directory should return 0."""
        from kindex.adapters.files import ingest_directory

        count = ingest_directory(store, tmp_path / "does-not-exist")
        assert count == 0

    def test_ingest_directory_stores_file_hash(self, store, tmp_path):
        """Ingested files should have file_hashes in extra."""
        from kindex.adapters.files import ingest_directory

        (tmp_path / "readme.md").write_text("Hello")
        ingest_directory(store, tmp_path)

        nodes = store.all_nodes(node_type="document")
        assert len(nodes) == 1
        extra = nodes[0].get("extra", {})
        assert "file_hashes" in extra
        assert "file_paths" in extra


class TestIngestCLI:
    def test_ingest_files(self, tmp_path, monkeypatch):
        repo = tmp_path / "canonical"
        repo.mkdir()
        subprocess.run(["git", "init", "-q", str(repo)], check=True, capture_output=True)
        (repo / "README.md").write_text("Synthetic canonical project source.\n")
        monkeypatch.setenv("PYTHONPATH", str(Path(__file__).resolve().parents[1] / "src"))
        d = str(tmp_path / "data")

        def run(*args, data_dir=None):
            cmd = [sys.executable, "-m", "kindex.cli", *args]
            if data_dir:
                cmd.extend(["--data-dir", data_dir])
            return subprocess.run(cmd, cwd=repo, capture_output=True, text=True, timeout=30)

        run("init", data_dir=d)
        r = run("ingest", "files", data_dir=d)
        assert r.returncode == 0

    def test_ingest_commits(self, tmp_path, monkeypatch):
        repo = tmp_path / "canonical"
        repo.mkdir()
        subprocess.run(["git", "init", "-q", str(repo)], check=True, capture_output=True)
        subprocess.run(
            ["git", "-C", str(repo), "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
             "-c", "core.hooksPath=/dev/null", "commit", "--allow-empty", "-q", "-m", "Synthetic canonical commit"],
            check=True, capture_output=True,
        )
        monkeypatch.setenv("PYTHONPATH", str(Path(__file__).resolve().parents[1] / "src"))
        d = str(tmp_path / "data")

        def run(*args, data_dir=None):
            cmd = [sys.executable, "-m", "kindex.cli", *args]
            if data_dir:
                cmd.extend(["--data-dir", data_dir])
            # `ingest commits` loads the local embedding model and indexes every
            # commit node, which can take well over 30s on a cold/loaded machine
            # (and on CI). Give the subprocess generous headroom to avoid flakes.
            return subprocess.run(cmd, cwd=repo, capture_output=True, text=True, timeout=180)

        run("init", data_dir=d)
        r = run("ingest", "commits", data_dir=d)
        assert r.returncode == 0


class TestGitHookCLI:
    def test_git_hook_install(self, tmp_path):
        # Create mock git repo
        git_dir = tmp_path / ".git" / "hooks"
        git_dir.mkdir(parents=True)

        d = str(tmp_path)

        def run(*args, data_dir=None):
            cmd = [sys.executable, "-m", "kindex.cli", *args]
            if data_dir:
                cmd.extend(["--data-dir", data_dir])
            return subprocess.run(cmd, capture_output=True, text=True, timeout=30)

        run("init", data_dir=d)
        r = run("git-hook", "install", "--repo-path", str(tmp_path), data_dir=d)
        assert r.returncode == 0
        assert (git_dir / "post-commit").exists()

    def test_git_hook_uninstall(self, tmp_path):
        """Install then uninstall should work."""
        git_dir = tmp_path / ".git" / "hooks"
        git_dir.mkdir(parents=True)

        d = str(tmp_path)

        def run(*args, data_dir=None):
            cmd = [sys.executable, "-m", "kindex.cli", *args]
            if data_dir:
                cmd.extend(["--data-dir", data_dir])
            return subprocess.run(cmd, capture_output=True, text=True, timeout=30)

        run("init", data_dir=d)
        run("git-hook", "install", "--repo-path", str(tmp_path), data_dir=d)
        r = run("git-hook", "uninstall", "--repo-path", str(tmp_path), data_dir=d)
        assert r.returncode == 0


# ── Adapter protocol tests ───────────────────────────────────────────


class _StubAdapter:
    """Minimal adapter that satisfies the protocol."""

    meta = AdapterMeta(name="stub", description="Stub for testing")

    def is_available(self) -> bool:
        return True

    def ingest(self, store, *, limit=50, since=None, verbose=False, **kwargs):
        return IngestResult(created=1)


class _UnavailableAdapter:
    meta = AdapterMeta(
        name="unavailable",
        description="Always unavailable",
        requires_auth=True,
        auth_hint="Set FAKE_KEY env var",
    )

    def is_available(self) -> bool:
        return False

    def ingest(self, store, *, limit=50, since=None, verbose=False, **kwargs):
        return IngestResult()


class TestIngestResult:
    def test_defaults(self):
        r = IngestResult()
        assert r.created == 0 and r.updated == 0 and r.skipped == 0
        assert r.total == 0

    def test_total(self):
        r = IngestResult(created=5, updated=3, skipped=2)
        assert r.total == 8

    def test_str_empty(self):
        assert str(IngestResult()) == "no changes"

    def test_str_with_counts(self):
        r = IngestResult(created=3, skipped=1)
        assert "3 created" in str(r) and "1 skipped" in str(r)

    def test_str_with_errors(self):
        assert "2 errors" in str(IngestResult(errors=["a", "b"]))

    def test_str_with_warnings(self):
        r = IngestResult(created=1, warnings=["limit 2 reached after 2 of 5 files"])
        s = str(r)
        assert "1 created" in s
        assert "WARNING: limit 2 reached" in s


class TestUnlimitedLimitAtApiBoundaries:
    def test_linear_first_clamped_to_api_max(self, store, monkeypatch):
        from kindex.adapters import linear as klinear

        captured = {}

        def fake_query(query, variables):
            captured.update(variables)
            return {"data": {"issues": {"nodes": []}}}

        monkeypatch.setattr(klinear, "_linear_query", fake_query)
        klinear.ingest_issues(store, limit=sys.maxsize)
        assert captured["first"] == 250

    def test_github_commits_per_page_clamped(self, store):
        from kindex.adapters.github import ingest_commits

        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = "[]"
        with patch("subprocess.run", return_value=mock_result) as mock_run:
            ingest_commits(store, "o/r", limit=sys.maxsize)
        cmd = mock_run.call_args[0][0]
        assert "per_page=100" in cmd[-1]


class TestAdapterProtocol:
    def test_stub_is_adapter(self):
        assert isinstance(_StubAdapter(), Adapter)

    def test_unavailable_is_adapter(self):
        assert isinstance(_UnavailableAdapter(), Adapter)

    def test_non_adapter(self):
        assert not isinstance("not an adapter", Adapter)


class TestAdapterMeta:
    def test_defaults(self):
        meta = AdapterMeta(name="test", description="Test")
        assert meta.version == "0.1.0"
        assert meta.requires_auth is False
        assert meta.options == []

    def test_with_options(self):
        meta = AdapterMeta(
            name="x", description="X",
            options=[AdapterOption("repo", "owner/repo", required=True)],
        )
        assert meta.options[0].required is True


class TestRegistry:
    def test_register_and_get(self):
        from kindex.adapters.registry import get, register, reset

        reset()
        stub = _StubAdapter()
        register(stub)
        assert get("stub") is stub
        reset()

    def test_discover_returns_builtins(self):
        from kindex.adapters.registry import discover, reset

        reset()
        adapters = discover()
        assert isinstance(adapters, dict)
        # files and projects have no external deps, should always load
        assert "files" in adapters
        assert "projects" in adapters
        reset()

    def test_available_filters_unavailable(self):
        from kindex.adapters.registry import available, register, reset

        reset()
        register(_StubAdapter())
        register(_UnavailableAdapter())
        avail = available()
        assert "stub" in avail
        assert "unavailable" not in avail
        reset()

    def test_get_nonexistent(self):
        from kindex.adapters.registry import get, reset

        reset()
        assert get("nonexistent_adapter_xyz") is None
        reset()


class TestPipeline:
    def test_run_adapter_unavailable(self, tmp_path):
        from kindex.adapters.pipeline import IngestConfig, run_adapter

        # The pipeline's declared Store argument also supplies workspace policy.
        store = Store(Config(data_dir=str(tmp_path)))
        try:
            result = run_adapter(_UnavailableAdapter(), store, IngestConfig())
        finally:
            store.close()
        assert len(result.errors) == 1
        assert "unavailable" in result.errors[0]

    def test_run_adapter_success(self, tmp_path):
        from kindex.adapters.pipeline import IngestConfig, run_adapter

        cfg = Config(data_dir=str(tmp_path))
        s = Store(cfg)
        result = run_adapter(_StubAdapter(), s, IngestConfig())
        assert result.created == 1
        s.close()

    def test_run_adapter_dry_run(self, tmp_path):
        from kindex.adapters.pipeline import IngestConfig, run_adapter

        cfg = Config(data_dir=str(tmp_path))
        s = Store(cfg)
        result = run_adapter(_StubAdapter(), s, IngestConfig(dry_run=True))
        assert result.created == 0
        s.close()


class TestBuiltinAdapters:
    def test_github_adapter(self):
        from kindex.adapters.github import adapter
        assert isinstance(adapter, Adapter)
        assert adapter.meta.name == "github"
        assert adapter.meta.requires_auth is True

    def test_linear_adapter(self):
        from kindex.adapters.linear import adapter
        assert isinstance(adapter, Adapter)
        assert adapter.meta.name == "linear"

    def test_commits_adapter(self):
        from kindex.adapters.git_hooks import adapter
        assert isinstance(adapter, Adapter)
        assert adapter.meta.name == "commits"

    def test_files_adapter(self):
        from kindex.adapters.files import adapter
        assert isinstance(adapter, Adapter)
        assert adapter.meta.name == "files"
        assert adapter.is_available() is True

    def test_projects_adapter(self):
        from kindex.adapters.projects import adapter
        assert isinstance(adapter, Adapter)
        assert adapter.meta.name == "projects"

    def test_sessions_adapter(self):
        from kindex.adapters.sessions import adapter
        assert isinstance(adapter, Adapter)
        assert adapter.meta.name == "sessions"


def test_linear_key_travels_in_a_header_not_argv(monkeypatch):
    import io
    import subprocess
    import urllib.request

    from kindex.adapters import linear as klinear

    monkeypatch.setenv("LINEAR_API_KEY", "lin_api_example")
    seen = {}

    class _Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def fake_urlopen(request, timeout):
        seen["authorization"] = request.get_header("Authorization")
        seen["timeout"] = timeout
        return _Response(b'{"data": {}}')

    def no_subprocess(*args, **kwargs):
        raise AssertionError("the key must not reach a command line")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(subprocess, "run", no_subprocess)
    assert klinear._linear_query("query { viewer { id } }") == {"data": {}}
    assert seen == {"authorization": "lin_api_example", "timeout": 30}


def test_github_fetch_failures(store):
    from kindex.adapters.github import adapter

    empty = subprocess.CompletedProcess([], 0, "[]")
    failed = subprocess.CompletedProcess([], 1, "")
    for index, step in enumerate(("issues", "pull requests", "commits")):
        responses = [empty, empty, empty]
        responses[index] = failed
        with patch("subprocess.run", side_effect=responses):
            result = adapter.ingest(store, repo="test/repo")
        assert len(result.errors) == 1
        assert step in result.errors[0]
        assert "exit 1" in result.errors[0]


def test_github_preserves_pull_request_failure_on_commit_timeout():
    from kindex.adapters.github import adapter
    from kindex.adapters.pipeline import run_adapter

    ok = subprocess.CompletedProcess([], 0, "[]")
    responses = [
        ok, ok,
        subprocess.CompletedProcess([], 1, ""),
        subprocess.TimeoutExpired(["gh", "api", "repos/test/repo/commits"], 30),
    ]
    with patch("subprocess.run", side_effect=responses):
        result = run_adapter(adapter, MagicMock(config=None), repo="test/repo")
    assert any("pull requests" in e and "exit 1" in e for e in result.errors), result.errors
    assert any("commits" in e and "timed out" in e for e in result.errors)


def test_github_partial_fetch(store):
    from kindex.adapters.github import adapter

    responses = [
        subprocess.CompletedProcess([], 0, '[{"number":7,"title":"Sample"}]'),
        subprocess.CompletedProcess([], 1, ""),
        subprocess.CompletedProcess([], 0, "[]"),
    ]
    with patch("subprocess.run", side_effect=responses):
        result = adapter.ingest(store, repo="test/repo")
    assert store.get_node("gh-issue-test-repo-7")
    assert result.created == 1
    assert result.errors and "pull requests" in result.errors[0]


def test_linear_fetch_failures(store):
    from urllib.error import HTTPError, URLError
    from kindex.adapters.linear import adapter

    for error in (URLError("offline"), HTTPError("https://example.invalid", 503, "", {}, None)):
        with patch.dict("os.environ", LINEAR_API_KEY="dummy"), patch(
            "urllib.request.urlopen", side_effect=error
        ) as fetch:
            result = adapter.ingest(store)
        fetch.assert_called_once()
        assert result.errors and "issues" in result.errors[0]


def test_empty_fetches(store):
    from kindex.adapters import github, linear

    with patch("subprocess.run", return_value=subprocess.CompletedProcess([], 0, "[]")):
        gh_result = github.adapter.ingest(store, repo="test/repo")
    with patch.object(linear, "_linear_query", return_value={"data": {"issues": {"nodes": []}}}):
        linear_result = linear.adapter.ingest(store)
    for result in (gh_result, linear_result):
        assert result.created == 0
        assert not result.errors


@pytest.mark.parametrize("source", ["github", "linear"])
def test_fetch_exit_codes(tmp_path, source):
    failed = _run_ingest_cli(tmp_path, source, "issues")
    assert failed.returncode == 1, failed.stderr
    assert f"Error: {source}: fetching issues failed" in failed.stderr

    empty = _run_ingest_cli(tmp_path, source, "empty")
    assert empty.returncode == 0, empty.stderr
    assert "Error:" not in empty.stderr


def test_linear_partial_response(store):
    from kindex.adapters import linear

    response = {
        "data": {"issues": {"nodes": [
            {"identifier": "T-1", "title": "A"},
            {"identifier": "T-2", "title": "B", "assignee": None},
        ]}},
        "errors": [{"message": "Unavailable", "path": ["issues", "nodes", 1, "assignee"]}],
    }
    with patch.object(linear, "_linear_query", return_value=response):
        result = linear.adapter.ingest(store)
    assert result.created == 2
    assert store.get_node("linear-T-1")
    assert store.get_node("linear-T-2")
    assert result.errors == ["linear: fetching issues failed"]


def test_github_empty_repository(store):
    from kindex.adapters.github import adapter

    empty = subprocess.CompletedProcess([], 0, "[]")
    for message in ("Git Repository is empty.", "Conflict"):
        failed = subprocess.CompletedProcess([], 1, "", f"gh: {message} (HTTP 409)\n")
        with patch("subprocess.run", side_effect=[empty, empty, failed]):
            result = adapter.ingest(store, repo="test/repo")
        assert result.created == 0
        if message == "Conflict":
            assert result.errors == ["github: fetching commits failed (gh exit 1)"]
        else:
            assert not result.errors


def test_github_empty_repository_does_not_hide_another_error(store):
    from kindex.adapters.github import adapter

    empty = subprocess.CompletedProcess([], 0, "[]")
    conflict = "gh: Git Repository is empty. (HTTP 409)"
    unauthorized = "gh: Bad credentials (HTTP 401)"
    for stderr in (f"{conflict}\n{unauthorized}", f"{unauthorized}\n{conflict}"):
        commits = subprocess.CompletedProcess([], 1, "", stderr)
        with patch("subprocess.run", side_effect=[empty, empty, commits]):
            result = adapter.ingest(store, repo="test/repo")
        assert result.errors == ["github: fetching commits failed (gh exit 1)"]


@pytest.mark.parametrize("code,extra", [
    (1, "\nfailed to read response body: unexpected EOF"),
    (-9, ""),
])
def test_github_empty_repository_requires_clean_failure(store, code, extra):
    from kindex.adapters.github import adapter

    empty = subprocess.CompletedProcess([], 0, "[]")
    commits = subprocess.CompletedProcess([], code, "", "gh: Git Repository is empty. (HTTP 409)" + extra)
    with patch("subprocess.run", side_effect=[empty, empty, commits]):
        result = adapter.ingest(store, repo="test/repo")
    assert result.errors == [f"github: fetching commits failed (gh exit {code})"]


def test_github_empty_repository_with_request_diagnostic(store):
    from kindex.adapters.github import adapter

    empty = subprocess.CompletedProcess([], 0, "[]")
    stderr = (
        "* Request to https://api.github.com/repos/test/repo/commits?per_page=50\n"
        "gh: Git Repository is empty. (HTTP 409)\n"
    )
    commits = subprocess.CompletedProcess([], 1, "", stderr)
    with patch("subprocess.run", side_effect=[empty, empty, commits]):
        result = adapter.ingest(store, repo="test/repo")
    assert result.created == 0
    assert not result.errors


def test_github_empty_repository_with_http_trace(store):
    from kindex.adapters.github import adapter

    empty = subprocess.CompletedProcess([], 0, "[]")
    stderr = (
        "> GET /repos/test/repo/commits?per_page=50 HTTP/1.1\n"
        "< HTTP/1.1 409 Conflict\n"
        '{"message":"Git Repository is empty."}\n'
        "gh: Git Repository is empty. (HTTP 409)\n"
    )
    commits = subprocess.CompletedProcess([], 1, "", stderr)
    with patch("subprocess.run", side_effect=[empty, empty, commits]):
        result = adapter.ingest(store, repo="test/repo")
    assert result.created == 0
    assert not result.errors


def _run_ingest_cli(tmp_path, source, scenario):
    # Install offline fetch doubles only in the isolated CLI interpreter.
    (tmp_path / "sitecustomize.py").write_text("""
import os
import subprocess
from unittest.mock import patch
from urllib.error import HTTPError, URLError

scenario = os.environ["FETCH_SCENARIO"]

def gh(cmd, **kwargs):
    if (cmd[1], scenario) in (("issue", "issues"), ("pr", "failure")):
        return subprocess.CompletedProcess(cmd, 1, "")
    if cmd[1] == "api" and scenario == "empty_repo":
        return subprocess.CompletedProcess(cmd, 1, "", "gh: Git Repository is empty. (HTTP 409)")
    return subprocess.CompletedProcess(cmd, 0, "[]")

patch("subprocess.run", gh).start()
fetch = patch("urllib.request.urlopen").start()
if scenario == "failure":
    fetch.side_effect = HTTPError("https://example.invalid", 503, "Offline", {}, None)
elif scenario == "issues":
    fetch.side_effect = URLError("offline")
else:
    fetch.return_value.__enter__.return_value.read.return_value = b'{"data":{"issues":{"nodes":[]}}}'
""")
    env = {
        "HOME": str(tmp_path),
        "PYTHONPATH": os.pathsep.join([str(tmp_path), str(Path(__file__).resolve().parents[1] / "src")]),
        "LINEAR_API_KEY": "dummy",
        "FETCH_SCENARIO": scenario,
    }
    return subprocess.run(
        [sys.executable, "-B", "-m", "kindex.cli", "ingest", source,
         "--repo", "test/repo", "--data-dir", str(tmp_path / "data")],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30,
    )


def test_ingest_cli_fetch_results(tmp_path):
    for source, diagnostic in (
        ("github", "Error: github: fetching pull requests failed (gh exit 1)"),
        ("linear", "Error: linear: fetching issues failed"),
    ):
        failed = _run_ingest_cli(tmp_path, source, "failure")
        assert failed.returncode == 1, failed.stderr
        assert diagnostic in failed.stderr, failed.stderr

        empty = _run_ingest_cli(tmp_path, source, "empty_repo")
        assert empty.returncode == 0, empty.stderr
        assert "Error:" not in empty.stderr


def test_github_empty_repository_spaced_trace(store):
    from kindex.adapters.github import adapter

    empty = subprocess.CompletedProcess([], 0, "[]")
    for body in ('{"message": "Git Repository is empty."}',
                 '{\n  "message": "Git Repository is empty."\n}'):
        stderr = f"< HTTP/1.1 409 Conflict\n{body}\ngh: Git Repository is empty. (HTTP 409)\n"
        commits = subprocess.CompletedProcess([], 1, "", stderr)
        with patch("subprocess.run", side_effect=[empty, empty, commits]):
            result = adapter.ingest(store, repo="test/repo")
        assert result.created == 0
        assert not result.errors


def test_github_non_list_response(store):
    from kindex.adapters.github import adapter

    empty = subprocess.CompletedProcess([], 0, "[]")
    for index, step in enumerate(("issues", "pull requests", "commits")):
        responses = [empty] * 3
        responses[index] = subprocess.CompletedProcess([], 0, "{}")
        with patch("subprocess.run", side_effect=responses):
            result = adapter.ingest(store, repo="test/repo")
        assert result.created == 0
        assert len(result.errors) == 1
        assert step in result.errors[0]


def test_linear_partial_null_labels(store):
    from kindex.adapters import linear
    from kindex.adapters.pipeline import run_adapter

    response = {
        "data": {"issues": {"nodes": [
            {"identifier": "T-1", "title": "Valid", "labels": {"nodes": []}},
            {"identifier": "T-2", "title": "Incomplete", "labels": None},
        ]}},
        "errors": [{"message": "Unavailable", "path": ["issues", "nodes", 1, "labels"]}],
    }
    with patch.object(linear.adapter, "is_available", return_value=True), \
            patch.object(linear, "_linear_query", return_value=response):
        result = run_adapter(linear.adapter, store)
    assert store.get_node("linear-T-1")
    assert not store.get_node("linear-T-2")
    assert result.created == 1
    assert "linear: fetching issues failed" in result.errors
    assert any("T-2" in error and "labels" in error for error in result.errors)


def test_github_empty_repository_with_status_metadata():
    from kindex.adapters.github import _empty_repository

    assert _empty_repository(
        '{"message":"Git Repository is empty.","status":"409"}\n'
        'gh: Git Repository is empty. (HTTP 409)\n'
    )


def test_github_empty_repository_rejects_conflicting_metadata():
    from kindex.adapters.github import _empty_repository

    for extra in ({"status": "401"}, {"error": "Unauthorized"}, {"errors": ["Unavailable"]}):
        body = json.dumps({"message": "Git Repository is empty.", **extra})
        assert not _empty_repository(f"{body}\ngh: Git Repository is empty. (HTTP 409)")
