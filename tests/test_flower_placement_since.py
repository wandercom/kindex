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


def record_placement(repo, subject, timestamp):
    git(
        repo, "commit", "-q", "--allow-empty", "-m", subject,
        GIT_AUTHOR_NAME="Test Gardener", GIT_COMMITTER_NAME="Test Gardener",
        GIT_AUTHOR_EMAIL="garden@example.invalid", GIT_COMMITTER_EMAIL="garden@example.invalid",
        GIT_AUTHOR_DATE=timestamp, GIT_COMMITTER_DATE=timestamp,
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


def test_date_only_since_replay_across_tip_time(tmp_path, repo, monkeypatch):
    record_placement(repo, "snapdragon", "2024-02-29T12:00:00Z")
    record_placement(repo, "lupin", "2024-02-28T09:21:36Z")
    tip = git(repo, "rev-parse", "HEAD")
    data_dir = str(tmp_path / "graph")
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).resolve().parents[1] / "src"))

    # Move Git's clock past the tip's time of day without sleeping or changing HEAD.
    for now, expected in [("09:21:32", "1 created"), ("09:21:37", "no changes")]:
        clock = datetime.fromisoformat(f"2024-02-28T{now}+00:00")
        monkeypatch.setenv("GIT_TEST_DATE_NOW", str(int(clock.timestamp())))
        result = subprocess.run(
            [sys.executable, "-m", "kindex.cli", "ingest", "commits",
             "--since", "2024-02-28", "--limit", "1", "--data-dir", data_dir],
            cwd=repo, capture_output=True, text=True, timeout=10,
        )
        assert result.returncode == 0, result.stderr
        assert f"commits: {expected}" in result.stdout

    with closing(Store(Config(data_dir=data_dir))) as store:
        assert [node["extra"]["sha"] for node in store.all_nodes(node_type="session")] == [tip]
