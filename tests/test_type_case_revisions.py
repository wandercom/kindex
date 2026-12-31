"""Compare staged and batch imports against the fields in local Git history."""

import subprocess
from contextlib import closing
from random import Random
from string import ascii_letters
from unittest.mock import patch

import pytest

from kindex.adapters.git_hooks import ingest_recent_commits
from kindex.config import Config
from kindex.store import Store


def git(repo, *args):
    return subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True, text=True, timeout=10,
    ).stdout


def attribution_links(store, revisions):
    assert len(store.all_nodes(node_type="session")) == len(revisions)
    links = []
    for sha, subject, author, date in revisions:
        node = store.get_node(f"commit-{sha[:8]}")
        assert node["extra"]["sha"] == sha
        assert (node["title"], node["prov_who"], node["prov_when"]) == (
            subject[:80], [author], date,
        )
        for edge in store.edges_from(node["id"]):
            target = store.get_node(edge["to_id"])
            links.append((sha, edge["type"], target["type"], target["title"]))
    assert [p["title"] for p in store.all_nodes(node_type="person")] == ["7"]
    return links


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("reverse", [False, True], ids=["forward", "reverse"])
@pytest.mark.parametrize("separator", ["|", ","], ids=["pipe", "comma"])
def test_revision_attribution(tmp_path, monkeypatch, seed, reverse, separator):
    for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR"):
        monkeypatch.delenv(key, raising=False)
    for role in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{role}_NAME", "7")
        monkeypatch.setenv(f"GIT_{role}_EMAIL", "fixture@example.invalid")
        monkeypatch.setenv(f"GIT_{role}_DATE", "2024-04-12T03:00:00Z")
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q")

    # Seed zero reproduces the short subject. The others span 77–85 characters.
    label = "Arc" if seed == 0 else "".join(Random(seed).choices(ascii_letters, k=69 + seed))
    subjects = ["none", f"“{label}”{separator}none"]
    if reverse:
        subjects.reverse()

    with (
        closing(Store(Config(data_dir=str(tmp_path / "staged")))) as staged,
        closing(Store(Config(data_dir=str(tmp_path / "batch")))) as batch,
    ):
        for subject in subjects:
            git(repo, "commit", "-q", "--allow-empty", "-m", subject)
            assert ingest_recent_commits(staged, repo) == 1
        assert ingest_recent_commits(batch, repo) == 2

        source = git(repo, "log", "--reverse", "--format=%H%x00%s%x00%an%x00%aI")
        revisions = [line.split("\0") for line in source.splitlines()]
        assert [subject for _, subject, _, _ in revisions] == subjects
        expected = [(sha, "context_of", "person", "7") for sha, *_ in revisions]
        assert attribution_links(staged, revisions) == attribution_links(batch, revisions) == expected

        for store in (staged, batch):
            assert ingest_recent_commits(store, repo) == 0
            assert attribution_links(store, revisions) == expected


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
def test_mixed_pipe_history_matches_git_bytes(tmp_path, monkeypatch, reverse, neighbor, gap):
    """Git preserves a lone carriage return within a pipe-delimited subject."""
    for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR"):
        monkeypatch.delenv(key, raising=False)
    for role in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{role}_NAME", "7")
        monkeypatch.setenv(f"GIT_{role}_EMAIL", "fixture@example.invalid")
        monkeypatch.setenv(f"GIT_{role}_DATE", "2024-04-12T03:00:00Z")
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    subjects = [neighbor, f"build|none|pending{gap}done"]
    if reverse:
        subjects.reverse()

    with (
        closing(Store(Config(data_dir=str(tmp_path / "staged")))) as staged,
        closing(Store(Config(data_dir=str(tmp_path / "batch")))) as batch,
    ):
        staged_counts = []
        for subject in subjects:
            git(repo, "commit", "-q", "--allow-empty", "-m", subject)
            staged_counts.append(ingest_recent_commits(staged, repo))
        batch_count = ingest_recent_commits(batch, repo)

        # Read bytes so universal newline translation cannot change Git's %s.
        raw = subprocess.run(
            ["git", "log", "--reverse", "--pretty=format:%H%x00%s%x00%an%x00%aI"],
            cwd=repo, check=True, capture_output=True, timeout=10,
        ).stdout
        revisions = [row.split("\0") for row in raw.decode("utf-8").split("\n")]
        assert [title for _, title, _, _ in revisions] == subjects
        assert (staged_counts, batch_count) == ([1, 1], 2)
        expected = [(sha, "context_of", "person", "7") for sha, *_ in revisions]
        for store in (staged, batch):
            assert attribution_links(store, revisions) == expected
            assert ingest_recent_commits(store, repo) == 0
            assert attribution_links(store, revisions) == expected
