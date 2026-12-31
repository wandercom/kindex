"""Compare staged and batch imports against the fields in local Git history."""

import locale
import os
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from random import Random
from string import ascii_letters
from unittest.mock import patch

import pytest

from kindex.adapters.git_hooks import ingest_recent_commits
from kindex.config import Config
from kindex.store import Store


def git(repo, *args):
    return subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True, timeout=10,
    ).stdout


@pytest.fixture
def repo(tmp_path, monkeypatch):
    for key in (
        "GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR",
        "GIT_CONFIG_COUNT", "GIT_CONFIG_PARAMETERS",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    for role in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{role}_NAME", "7")
        monkeypatch.setenv(f"GIT_{role}_EMAIL", "fixture@example.invalid")
        monkeypatch.setenv(f"GIT_{role}_DATE", "2024-04-12T03:00:00Z")
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    return repo


def git_revisions(repo):
    # Pin the reference read independently of the configured log encoding.
    # Read bytes so universal newline translation cannot change Git's %s.
    raw = git(
        repo, "log", "--reverse", "--encoding=UTF-8", "--pretty=format:%H%x00%s%x00%an%x00%aI",
    )
    return [row.split("\0") for row in raw.decode("utf-8").split("\n")]


def attribution_links(store, revisions):
    assert len(store.all_nodes(node_type="session")) == len(revisions)
    links = []
    for sha, subject, author, date in revisions:
        node = store.get_node(f"commit-{sha[:8]}")
        assert node is not None, f"Missing imported revision {sha}"
        assert node["extra"]["sha"] == sha
        assert (node["title"], node["prov_who"], node["prov_when"]) == (
            subject[:80], [author], date,
        )
        for edge in store.edges_from(node["id"]):
            target = store.get_node(edge["to_id"])
            links.append((sha, edge["type"], target["type"], target["title"]))
    assert [p["title"] for p in store.all_nodes(node_type="person")] == ["7"]
    return links


def assert_revision_imports(tmp_path, repo, subjects):
    with (
        closing(Store(Config(data_dir=str(tmp_path / "staged")))) as staged,
        closing(Store(Config(data_dir=str(tmp_path / "batch")))) as batch,
    ):
        for subject in subjects:
            git(repo, "commit", "-q", "--allow-empty", "-m", subject)
            assert ingest_recent_commits(staged, repo) == 1
        assert ingest_recent_commits(batch, repo) == 2

        revisions = git_revisions(repo)
        assert [subject for _, subject, _, _ in revisions] == subjects
        expected = [(sha, "context_of", "person", "7") for sha, *_ in revisions]
        assert attribution_links(staged, revisions) == attribution_links(batch, revisions) == expected

        for store in (staged, batch):
            assert ingest_recent_commits(store, repo) == 0
            assert attribution_links(store, revisions) == expected


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("reverse", [False, True], ids=["forward", "reverse"])
@pytest.mark.parametrize("separator", ["|", ","], ids=["pipe", "comma"])
def test_revision_attribution(tmp_path, repo, seed, reverse, separator):
    # Seed zero reproduces the short subject. The others span 77–85 characters.
    label = "Arc" if seed == 0 else "".join(Random(seed).choices(ascii_letters, k=69 + seed))
    subjects = ["none", f"“{label}”{separator}none"]
    if reverse:
        subjects.reverse()
    assert_revision_imports(tmp_path, repo, subjects)


@pytest.mark.parametrize("reverse", [False, True], ids=["forward", "reverse"])
@pytest.mark.parametrize("separator", ["|", ","], ids=["pipe", "comma"])
@pytest.mark.parametrize("python_encoding", ["CP1251", "UTF-8"])
def test_log_in_locale_encoding(tmp_path, repo, monkeypatch, reverse, separator, python_encoding):
    # Git emits real CP1251 bytes even on CI hosts without a CP1251 locale.
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "i18n.logOutputEncoding")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", "CP1251")
    monkeypatch.setattr(locale, "getpreferredencoding", lambda do_setlocale=True: python_encoding)
    subjects = ["none", f"“Arc”{separator}none"]
    if reverse:
        subjects.reverse()
    assert_revision_imports(tmp_path, repo, subjects)
    raw = git(repo, "log", "--reverse", "--pretty=format:%s")
    assert raw == "\n".join(subjects).encode("cp1251")


@pytest.mark.parametrize("separator", ["|", ","], ids=["pipe", "comma"])
def test_cli_batch_attribution(tmp_path, repo, monkeypatch, separator):
    subjects = ["none", f"“Arc”{separator}none"]
    for subject in subjects:
        git(repo, "commit", "-q", "--allow-empty", "-m", subject)

    data_dir = str(tmp_path / "cli")
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).resolve().parents[1] / "src"))
    result = subprocess.run(
        [sys.executable, "-m", "kindex.cli", "ingest", "commits", "--data-dir", data_dir],
        cwd=repo, capture_output=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr
    revisions = git_revisions(repo)
    assert [subject for _, subject, _, _ in revisions] == subjects
    with closing(Store(Config(data_dir=data_dir))) as store:
        expected = [(sha, "context_of", "person", "7") for sha, *_ in revisions]
        assert attribution_links(store, revisions) == expected


def test_bounded_import_keeps_the_selected_revisions_when_head_advances(tmp_path, repo):
    subjects = ["outside limit", "none", "“Arc”|none"]
    for subject in subjects:
        git(repo, "commit", "-q", "--allow-empty", "-m", subject)
    selected = git_revisions(repo)[-2:]
    run = subprocess.run

    def advance_after_log(args, **kwargs):
        result = run(args, **kwargs)
        if "log" in args:
            git(repo, "commit", "-q", "--allow-empty", "-m", "later")
        return result

    with closing(Store(Config(data_dir=str(tmp_path / "graph")))) as store:
        with patch("subprocess.run", side_effect=advance_after_log):
            assert ingest_recent_commits(store, repo, limit=2) == 2
        assert attribution_links(store, selected) == [
            (sha, "context_of", "person", "7") for sha, *_ in selected
        ]
    assert [subject for _, subject, _, _ in git_revisions(repo)] == [*subjects, "later"]


def test_failed_reread_leaves_even_the_first_revision_unwritten(tmp_path):
    log = "12345678|none|7|2024-04-12T03:00:00Z\nabcdef01|“Arc”|none|7|2024-04-12T03:00:00Z"
    results = [
        subprocess.CompletedProcess(["git"], 0, stdout=log),
        subprocess.CompletedProcess(["git"], 1, stdout=""),
    ]
    with closing(Store(Config(data_dir=str(tmp_path)))) as store:
        with patch("subprocess.run", side_effect=results):
            assert ingest_recent_commits(store, tmp_path, limit=2) == 0
        assert store.all_nodes() == []


@pytest.mark.parametrize("reverse", [False, True], ids=["forward", "reverse"])
@pytest.mark.parametrize("neighbor", ["none", "“Arc”|none"], ids=["plain", "piped"])
@pytest.mark.parametrize("gap", [" ", "\r"], ids=["space", "carriage-return"])
def test_mixed_pipe_history_matches_git_bytes(tmp_path, repo, reverse, neighbor, gap):
    """Git preserves a lone carriage return within a pipe-delimited subject."""
    subjects = [neighbor, f"build|none|pending{gap}done"]
    if reverse:
        subjects.reverse()
    assert_revision_imports(tmp_path, repo, subjects)
