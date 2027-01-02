"""Filter flower notes by the time Git recorded them, independent of placement day."""

import os
import subprocess
import sys
from contextlib import closing
from datetime import datetime
from pathlib import Path
from random import Random

import pytest

from kindex.adapters.git_hooks import adapter
from kindex.config import Config
from kindex.store import Store


SNAPDRAGON = ("snapdragon placement 2028-02-27", "2028-02-29")
LUPIN = ("lupin placement 2028-02-28", "2028-02-27")
POPPY = ("poppy placement 2028-02-26", "2028-03-01")
SINCE = "2028-02-28"

# Each history runs once with plain subjects and once with pipes.
HISTORIES = [
    ((SNAPDRAGON, LUPIN), SINCE, [1, 0]),
    ((LUPIN, SNAPDRAGON), SINCE, [0, 1]),
    ((LUPIN,), SINCE, [0]),
    ((SNAPDRAGON, POPPY), SINCE, [1, 1]),
    ((SNAPDRAGON, LUPIN), None, [1, 1]),
]


class Collector(dict):
    def __init__(self, data_dir):
        super().__init__()
        self.config = Config(data_dir=str(data_dir))

    get_node = dict.get

    def add_node(self, *, node_id, title, extra, prov_when, prov_who, **kwargs):
        assert node_id not in self
        self[node_id] = (extra["sha"], title, prov_when, prov_who)
        return node_id


def git(repo, *args, **env):
    return subprocess.run(
        ["git", *args], cwd=repo, env={**os.environ, **env},
        check=True, capture_output=True, text=True, timeout=5,
    ).stdout.strip()


def record_placement(repo, subject, timestamp, *, authored=None):
    git(
        repo, "commit", "-q", "--allow-empty", "-m", subject,
        GIT_AUTHOR_NAME="Test Gardener", GIT_COMMITTER_NAME="Test Gardener",
        GIT_AUTHOR_EMAIL="garden@example.invalid", GIT_COMMITTER_EMAIL="garden@example.invalid",
        GIT_AUTHOR_DATE=authored or timestamp, GIT_COMMITTER_DATE=timestamp,
    )


@pytest.fixture
def repo(tmp_path, monkeypatch):
    for key in tuple(os.environ):
        if key.startswith("GIT_"):
            monkeypatch.delenv(key)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("TZ", "UTC")
    root = tmp_path / "placements"
    root.mkdir()
    git(root, "init", "-q", "--template=")
    return root


@pytest.mark.parametrize("seed", range(10))
def test_flower_placement_since(tmp_path, repo, seed):
    history, since, counts = HISTORIES[seed // 2]
    options = {"since": since} if since else {}
    separator = " | " if seed % 2 else " "
    random = Random(seed)
    staged = Collector(tmp_path / "staged")
    expected = {}
    latest = {}
    for (placement, recorded), created in zip(history, counts, strict=True):
        subject = f"{placement}{separator}bed {random.randrange(100)}"
        timestamp = f"{recorded}T12:00:00+00:00"
        record_placement(repo, subject, timestamp)
        sha, authored = git(repo, "show", "-s", "--format=%H%x00%aI", "HEAD").split("\0")
        # Git versions render the same UTC offset as either Z or +00:00.
        assert authored in (timestamp, f"{recorded}T12:00:00Z")
        if created:
            latest = {f"commit-{sha[:8]}": (sha, subject, authored, ["test-gardener"])}
            expected.update(latest)
        assert adapter.ingest(staged, repo_path=repo, limit=1, **options).created == created
        assert staged == expected

    batch = Collector(tmp_path / "batch")
    assert adapter.ingest(batch, repo_path=repo, limit=1, **options).created == len(latest)
    assert batch == latest
    assert adapter.ingest(batch, repo_path=repo, limit=1, **options).created == 0
    assert batch == latest
    assert adapter.ingest(staged, repo_path=repo, limit=1, **options).created == 0
    assert staged == expected

    full = Collector(tmp_path / "full")
    assert adapter.ingest(full, repo_path=repo, limit=2, **options).created == len(expected)
    assert full == expected


def check_cli_import(repo, data_dir, since, expected, tip):
    src = str(Path(__file__).resolve().parents[1] / "src")
    result = subprocess.run(
        [sys.executable, "-m", "kindex.cli", "ingest", "commits",
         "--since", since, "--limit", "1", "--data-dir", data_dir],
        cwd=repo, env={**os.environ, "PYTHONPATH": src},
        capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0, result.stderr
    assert f"commits: {expected}" in result.stdout
    with closing(Store(Config(data_dir=data_dir))) as store:
        assert [node["extra"]["sha"] for node in store.all_nodes(node_type="session")] == [tip]


@pytest.mark.parametrize("since", ["2024-02-28", " 2024-02-28 "])
def test_date_only_since_replay_across_tip_time(tmp_path, repo, monkeypatch, since):
    record_placement(repo, "snapdragon", "2024-02-29T12:00:00Z")
    record_placement(repo, "lupin", "2024-02-28T09:21:36Z")
    tip = git(repo, "rev-parse", "HEAD")
    data_dir = str(tmp_path / "graph")

    # Move Git's clock past the tip's time of day without sleeping or changing HEAD.
    for now, expected in [("09:21:32", "1 created"), ("09:21:37", "no changes")]:
        clock = datetime.fromisoformat(f"2024-02-28T{now}+00:00")
        monkeypatch.setenv("GIT_TEST_DATE_NOW", str(int(clock.timestamp())))
        check_cli_import(repo, data_dir, since, expected, tip)


def test_cli_comma_since_matches_isoformat(tmp_path, repo):
    noon = datetime.fromisoformat("2028-02-28T12:00:00+00:00")
    record_placement(repo, "snapdragon | bed 1", "2028-02-28T12:00:01Z")
    record_placement(repo, "lupin", noon.isoformat())
    tip = git(repo, "rev-parse", "HEAD")
    data_dir = str(tmp_path / "graph")
    check_cli_import(repo, data_dir, noon.isoformat(sep=","), "1 created", tip)
    check_cli_import(repo, data_dir, noon.isoformat(), "no changes", tip)


@pytest.fixture(params=["native", "pre-2.37"])
def cutoff_repo(repo, monkeypatch, request):
    """Simulate only the missing option. All history reads still use real Git."""
    run = subprocess.run

    def older_git(args, **kwargs):
        for arg in args:
            if arg.startswith("--since-as-filter="):
                error = f"fatal: unrecognized argument: {arg}\n".encode()
                return subprocess.CompletedProcess(args, 128, stdout=b"", stderr=error)
        return run(args, **kwargs)

    if request.param == "pre-2.37":
        monkeypatch.setattr(subprocess, "run", older_git)
    return repo


@pytest.mark.parametrize("since, expected", [
    # datetime.isoformat(sep=...) can put a comma or dot before the hour.
    ("2028-02-28T12:00:00+00:00", ["lupin"]),
    ("2028-02-28,12:00:00+00:00", ["lupin"]),
    ("2028-02-28.12:00:00+00:00", ["lupin"]),
    ("20280228,120000Z", ["lupin"]),
    ("20280228.120000Z", ["lupin"]),
    ("2028-02-28,12:00:00.000000000Z", ["lupin"]),
    ("2028-02-28.12:00:00,000000001Z", ["snapdragon | bed 1"]),
    ("2028-02-28T12:00:00.000Z", ["lupin"]),
    ("2028-02-28T12:00:00.5Z", ["snapdragon | bed 1"]),
    ("2028-02-28T07:00:00.000001-05:00", ["snapdragon | bed 1"]),
    ("2028-02-28T12:00:00.000000001Z", ["snapdragon | bed 1"]),
    ("2028-02-28T12:00:01.1Z", []),
])
def test_fractional_since_before_limit(tmp_path, cutoff_repo, since, expected):
    record_placement(cutoff_repo, "snapdragon | bed 1", "2028-02-28T12:00:01Z")
    record_placement(cutoff_repo, "lupin", "2028-02-28T12:00:00Z")
    batch = Collector(tmp_path / "batch")
    result = adapter.ingest(batch, repo_path=cutoff_repo, limit=1, since=since)
    assert result.created == len(expected)
    assert [row[1] for row in batch.values()] == expected
    assert adapter.ingest(batch, repo_path=cutoff_repo, limit=1, since=since).created == 0


def test_since_uses_committer_time_and_preserves_author_time(tmp_path, cutoff_repo):
    early, late = "2028-02-27T12:00:00Z", "2028-02-29T12:00:00Z"
    record_placement(cutoff_repo, "poppy", "2028-03-01T12:00:00Z")
    record_placement(cutoff_repo, "snapdragon | bed 1", late, authored=early)
    sha, authored = git(cutoff_repo, "show", "-s", "--format=%H%x00%aI", "HEAD").split("\0")
    record_placement(cutoff_repo, "lupin", early, authored=late)

    batch = Collector(tmp_path / "batch")
    assert adapter.ingest(batch, repo_path=cutoff_repo, limit=1, since=SINCE).created == 1
    assert batch == {f"commit-{sha[:8]}": (sha, "snapdragon | bed 1", authored, ["test-gardener"])}
    assert adapter.ingest(batch, repo_path=cutoff_repo, limit=1, since=SINCE).created == 0

    full = Collector(tmp_path / "full")
    assert adapter.ingest(full, repo_path=cutoff_repo, limit=2, since=SINCE).created == 2
    assert [row[1] for row in full.values()] == ["snapdragon | bed 1", "poppy"]
