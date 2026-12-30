"""Compare reopened task lists with a record of the requested mutations."""

import random
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone

import pytest

from kindex import tasks
from kindex.config import Config
from kindex.store import Store
from kindex.vectors import PROVIDER_DEFAULTS


DATES = (
    "2040-06-02T00:15:00+01:00",
    "2040-06-01T23:45:00+00:00",
    "2040-06-01T23:15:00+00:00",
    "2040-06-01T22:05:00-02:00",
    None,
)


@pytest.fixture(autouse=True)
def hermetic_provider_env(monkeypatch):
    """Mirror tests/conftest.py because its fixtures do not extend to checks/."""
    keys = {"ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"}
    keys.update(d["api_key_env"] for d in PROVIDER_DEFAULTS.values() if d.get("api_key_env"))
    for key in keys:
        monkeypatch.delenv(key, raising=False)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("limit", [None, 1])
@pytest.mark.parametrize("wind_due, gauge_due", [
    ("2040-06-02T00:15:00+01:00", "2040-06-01T23:45:00+00:00"),
    ("2040-06-01T23:15:00+00:00", "2040-06-01T23:45:00+00:00"),
    ("2040-06-02T05:30:00+05:45", "2040-06-01T23:55:00+00:00"),
])
def test_earlier_deadline_first(tmp_path, monkeypatch, reverse, limit, wind_due, gauge_due):
    config = Config(data_dir=str(tmp_path))
    # Isolate the due-date tie breaker from clock-dependent urgency bonuses.
    monkeypatch.setattr(tasks, "compute_task_weight", lambda priority, due=None: 0.5)
    pair = [("Log wind", wind_due), ("Read gauge", gauge_due)]
    with closing(Store(config)) as store:
        for title, due in reversed(pair) if reverse else pair:
            tasks.create_task(store, title, priority=3, due=due)

    with closing(Store(config)) as store:
        both = tasks.list_tasks(store, limit=None)
        assert len(both) == 2
        assert both[0]["weight"] == both[1]["weight"]
        rows = both if limit is None else tasks.list_tasks(store, limit=limit)
        assert [row["title"] for row in rows] == ["Log wind", "Read gauge"][:limit]


@pytest.mark.parametrize("limit", [None, 1])
def test_weight_precedes_deadline(tmp_path, limit):
    config = Config(data_dir=str(tmp_path))
    with closing(Store(config)) as store:
        early = tasks.create_task(store, "Log wind", priority=5, due="2040-06-01T23:15:00+00:00")
        late = tasks.create_task(store, "Read gauge", priority=1, due="2040-06-01T23:45:00+00:00")

    with closing(Store(config)) as store:
        rows = tasks.list_tasks(store, limit=limit)
        assert [row["id"] for row in rows] == [late, early][:limit]
        if limit is None:
            assert rows[0]["weight"] > rows[1]["weight"]


@dataclass
class Expected:
    project: str
    due: str | None
    completed: str | None = None

    @property
    def instant(self):
        if self.due is None:
            return datetime.max.replace(tzinfo=timezone.utc)
        return datetime.fromisoformat(self.due).astimezone(timezone.utc)


def check_listing(store, expected, status, project):
    selected = {
        key: task for key, task in expected.items()
        if (project is None or task.project == project)
        and (task.completed is not None) == (status == "done")
    }
    filters = dict(status=status, project_path=project)
    rows = tasks.list_tasks(store, limit=None, **filters)
    first = tasks.list_tasks(store, limit=1, **filters)
    assert sorted(row["id"] for row in rows) == sorted(selected)
    assert len(first) == min(1, len(rows))
    for row in rows + first:
        task = selected[row["id"]]
        extra = row["extra"]
        assert extra.get("completed_at") == task.completed
        assert extra.get("due") == task.due
        assert extra["project_path"] == task.project

    # Compare instants within each weight group, never IDs at a tie.
    weights = {row["id"]: row["weight"] for row in rows}
    def rank(key):
        return -weights[key], selected[key].instant

    wanted = sorted(map(rank, selected))
    for limit, result in ((None, rows), (1, first)):
        actual = [rank(row["id"]) for row in result]
        if actual != wanted[:limit]:
            return f"{status=} {project=} {limit=}: {actual} expected {wanted[:limit]}"


@pytest.mark.parametrize("seed", range(10))
def test_reopened_task_sequence(tmp_path, monkeypatch, seed):
    rng = random.Random(seed)
    config = Config(data_dir=str(tmp_path))
    projects = [str((tmp_path / name).resolve()) for name in ("ridge", "bay")]
    expected = {}
    failures = []
    # Force a tie, reschedule across midnight, then complete on either side of midnight.
    initial = ["create", "create", "create", "create", "create", "move", "finish", "finish"]
    for step in range(50):
        active = [key for key, task in expected.items() if task.completed is None]
        action = initial[step] if step < len(initial) else rng.choice(
            ["create", "create", "move", "finish"] if active else ["create"]
        )
        with closing(Store(config)) as store:
            if action == "create":
                due = DATES[step] if step < len(DATES) else rng.choice(DATES)
                project = projects[step % 2] if step < len(DATES) else rng.choice(projects)
                key = tasks.create_task(store, f"Reading {step}", project_path=project, due=due)
                expected[key] = Expected(project, due)
            elif action == "move":
                key = active[2] if step == 5 else rng.choice(active)
                due = DATES[3] if step == 5 else rng.choice(DATES)
                tasks.update_task(store, key, due=due)
                expected[key].due = due
            else:
                key = active[0] if step < len(initial) else rng.choice(active)
                now = "2039-12-31T23:59:59" if step == 6 else "2040-01-01T00:00:01"
                monkeypatch.setattr(tasks, "_now", lambda: now)
                tasks.complete_task(store, key)
                expected[key].completed = now

        with closing(Store(config)) as store:
            for status in ("open", "done"):
                for project in (None, *projects):
                    error = check_listing(store, expected, status, project)
                    if error:
                        failures.append(f"step {step} {action}: {error}")

    # Exercise all 50 mutations even when an early listing is out of order.
    assert not failures, failures[0]
