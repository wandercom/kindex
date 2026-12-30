"""Chronological task ordering across writes, transactions and store reopens."""

import json
import random
import time
from contextlib import closing, nullcontext
from datetime import datetime, timezone
from typing import NamedTuple

import pytest

from kindex import tasks
from kindex.config import Config
from kindex.store import Store

LATER = "2090-05-01T08:00:00+00:00"
EARLIER = "2090-05-01T09:00:00+02:00"
DATES = (LATER, EARLIER, "2090-05-01T05:30:00-04:00", None)
DOMAINS = ("loop", "spur")


@pytest.mark.parametrize("dates", [(LATER, EARLIER), (EARLIER, LATER)])
def test_first_departure_after_reopen(tmp_path, dates):
    config = Config(data_dir=str(tmp_path))
    with closing(Store(config)) as store:
        ids = {
            due: tasks.create_task(store, "Check departure", priority=3, domains=["loop"], due=due)
            for due in dates
        }

    with closing(Store(config)) as store:
        first = tasks.list_tasks(store, domain="loop", limit=1)
        assert [(row["id"], row["extra"]["due"]) for row in first] == [(ids[EARLIER], EARLIER)]


def test_earliest_local_date_keeps_overdue_weight_and_order(tmp_path):
    config = Config(data_dir=str(tmp_path))
    dates = ["0001-01-01", "0001-01-02", None]
    with closing(Store(config)) as store:
        for due in reversed(dates):
            key = tasks.create_task(store, "Check departure", priority=3, due=due)
            tasks.complete_task(store, key)

    with closing(Store(config)) as store:
        rows = tasks.list_tasks(store, status="done")
        assert [row["extra"].get("due") for row in rows] == dates
    assert tasks.compute_task_weight(3, dates[0]) == 0.7


def test_local_due_dates_among_utc_instants(tmp_path, monkeypatch):
    # In May, local midnight and 09:00 fall at 07:00 and 16:00 UTC.
    expected = [
        "2090-05-01T06:00:00+00:00",
        "2090-05-01",
        "2090-05-01T10:00:00+00:00",
        "2090-05-01T09:00:00",
        "2090-05-01T17:00:00+00:00",
    ]
    try:
        with monkeypatch.context() as env:
            env.setenv("TZ", "America/Los_Angeles")
            time.tzset()
            config = Config(data_dir=str(tmp_path))
            with closing(Store(config)) as store:
                for due in reversed(expected):
                    tasks.create_task(store, "Check departure", priority=3, due=due)
            with closing(Store(config)) as store:
                rows = tasks.list_tasks(store, limit=None)
                assert [row["extra"]["due"] for row in rows] == expected
    finally:
        time.tzset()


class Departure(NamedTuple):
    domain: str
    due: str | None
    priority: int
    status: str = "open"
    version: int = 1

    def order(self):
        # Far-future tasks have no urgency boost. Completed tasks share one weight.
        rank = self.priority if self.status == "open" else 6
        instant = datetime.fromisoformat(self.due) if self.due else datetime.max.replace(tzinfo=timezone.utc)
        return rank, instant


def sequences(seed, model):
    rng = random.Random(seed)
    yield [("loop", LATER, 3), ("loop", EARLIER, 3), ("spur", None, 3)]
    yield [(0, None), (0, None), (0, EARLIER)]
    yield [(1, "done"), (2, LATER)]
    yield [("spur", None, 2)]
    yield [(3, LATER), (3, "done")]
    for _ in range(45):
        changes = []
        for _ in range(rng.randint(1, 4)):
            if rng.random() < 0.25:
                changes.append((rng.choice(DOMAINS), rng.choice(DATES), rng.choice((2, 3))))
            else:
                changes.append((rng.randrange(len(model)), rng.choice((*DATES, "done", "open"))))
        yield changes


def apply(store, model, change):
    if len(change) == 3:
        domain, due, priority = change
        key = tasks.create_task(store, "Check departure", domains=[domain], due=due, priority=priority)
        model[key] = Departure(domain, due, priority)
        return

    index, value = change
    key = list(model)[index]
    old = model[key]
    if value in ("done", "open"):
        tasks.update_task(store, key, task_status=value)
        new = old._replace(status=value)
    else:
        tasks.update_task(store, key, due=value)
        new = old._replace(due=value)
    if new != old:
        model[key] = new._replace(version=old.version + 1)


def check(store, model, where, errors):
    rows = tasks.list_tasks(store, status="all", limit=None)
    assert {row["id"] for row in rows} == set(model), where
    observed = [model[row["id"]].order() for row in rows]
    expected = sorted(item.order() for item in model.values())
    if observed != expected:
        errors.append((where, "all statuses", None, observed, expected))
    for row in rows:
        extra = row["extra"]
        assert Departure(
            *row["domains"], extra.get("due"), extra["priority"],
            extra["task_status"], extra["task_version"],
        ) == model[row["id"]], where

    # IDs and timestamps differ between stores. Check each task's own audit trail.
    history = store.conn.execute(
        "SELECT target_id, action, details FROM activity_log ORDER BY rowid"
    )
    actual = {}
    for key, action, details in history:
        actual.setdefault(key, []).append((action, json.loads(details)["task_version"]))
    assert actual == {
        key: [("add_node", 1)] + [("update_node", n) for n in range(2, item.version + 1)]
        for key, item in model.items()
    }, where

    for domain in DOMAINS:
        eligible = {key for key, item in model.items() if item.domain == domain and item.status == "open"}
        expected = sorted(model[key].order() for key in eligible)
        for limit in (None, 1):
            result = tasks.list_tasks(store, domain=domain, limit=limit)
            ids = [row["id"] for row in result]
            assert set(ids) <= eligible and len(set(ids)) == len(ids), where
            # Equal instants (including multiple missing dates) may appear in either order.
            observed = [model[key].order() for key in ids]
            if observed != expected[:limit]:
                errors.append((where, domain, limit, observed, expected[:limit]))


class Interrupted(Exception):
    pass


@pytest.mark.parametrize("seed", range(10))
def test_departure_sequences(tmp_path, seed):
    errors = []
    for mode in ("individual", "batch"):
        config = Config(data_dir=str(tmp_path / mode))
        model = {}
        for step, changes in enumerate(sequences(seed, model)):
            rollback = step % 10 == 7
            # Check every commit separately. Interrupted groups roll back as a unit.
            batch = mode == "batch" or rollback
            groups = [changes] if batch else [[change] for change in changes]
            for index, group in enumerate(groups):
                where = (seed, mode, step, index, group)
                pending = model.copy()
                with closing(Store(config)) as store:
                    with pytest.raises(Interrupted) if rollback else nullcontext():
                        with tasks.transaction(store) if batch else nullcontext():
                            for change in group:
                                apply(store, pending, change)
                            if rollback:
                                raise Interrupted
                    if not rollback:
                        model.update(pending)
                    check(store, model, (*where, "live"), errors)
                with closing(Store(config)) as reopened:
                    check(reopened, model, (*where, "reopened"), errors)

    assert not errors, f"{len(errors)} ordering mismatches, first: {errors[0]}"
