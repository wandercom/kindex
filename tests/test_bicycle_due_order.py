"""Equal-weight task deadlines must be ordered by instant before limiting."""

from contextlib import closing
from datetime import datetime, timezone
from random import Random

import pytest

from kindex.config import Config
from kindex.store import Store
from kindex.tasks import complete_task, create_task, get_task, list_tasks, update_task

PAIR = ("2090-05-02T08:00:00+00:00", "2090-05-02T09:00:00+02:00")


def utc_instant(due):
    if due is None:
        return datetime.max.replace(tzinfo=timezone.utc)
    return datetime.fromisoformat(due).astimezone(timezone.utc)


def check_listings(store, domain, deadlines, phase, errors):
    records = {key: get_task(store, key) for key in deadlines}
    assert len({row["weight"] for row in records.values()}) == 1
    for key, row in records.items():
        assert row["extra"]["task_status"] == "open"
        assert domain in row["domains"]
        assert row["extra"].get("due") == deadlines[key]

    expected = sorted(deadlines, key=lambda key: utc_instant(deadlines[key]))
    for limit in (None, 1):
        rows = list_tasks(store, status="open", domain=domain, limit=limit)
        for row in rows:
            assert row == records[row["id"]]
        actual = [row["id"] for row in rows]
        # Keep exercising subsequent reads and lifecycle changes on a broken build.
        if actual != expected[:limit]:
            errors.append((phase, domain, limit, [deadlines[key] for key in actual],
                           [deadlines[key] for key in expected[:limit]]))


@pytest.mark.parametrize("dates", [
    pytest.param(PAIR, id="offsets"),
    pytest.param(PAIR[::-1], id="reversed"),
    pytest.param(("2090-05-01T23:30:00-03:00", "2090-05-02T01:00:00+00:00"),
                 id="across-midnight"),
    pytest.param(("2090-05-02T10:00:00+02:00", PAIR[1]), id="same-offset"),
    pytest.param(PAIR[:1], id="single"),
])
def test_open_rims_order(tmp_path, dates):
    config = Config(data_dir=str(tmp_path))
    errors = []
    with closing(Store(config)) as store:
        deadlines = {
            create_task(store, f"Inspect rim {i}", domains=["rims"], due=due): due
            for i, due in enumerate(dates)
        }
        check_listings(store, "rims", deadlines, "initial", errors)
        check_listings(store, "rims", deadlines, "repeat", errors)
    with closing(Store(config)) as store:
        check_listings(store, "rims", deadlines, "reopened", errors)
    assert not errors


@pytest.mark.parametrize("seed", range(10))
def test_order_after_task_changes(tmp_path, seed):
    rng = Random(seed)
    config = Config(data_dir=str(tmp_path))
    tasks = [
        ("Polish", "rims", PAIR[0]),
        ("Inspect", "rims", PAIR[1]),
        ("Measure", "rims", None),
        ("Clean", "hubs", "2090-05-01T12:00:00+00:00"),
        ("Grease", "hubs", None),
    ]
    rng.shuffle(tasks)
    errors = []
    open_tasks = {"rims": {}, "hubs": {}}
    ids = {}
    with closing(Store(config)) as store:
        for title, domain, due in tasks:
            key = create_task(store, title, domains=[domain], due=due)
            ids[title] = key
            open_tasks[domain][key] = due
        for domain, deadlines in open_tasks.items():
            check_listings(store, domain, deadlines, "initial", errors)

        due = f"2090-05-02T10:{rng.randrange(60):02d}:00+04:00"
        update_task(store, ids["Polish"], due=due)
        open_tasks["rims"][ids["Polish"]] = due
        check_listings(store, "rims", open_tasks["rims"], "rescheduled", errors)

    with closing(Store(config)) as store:
        check_listings(store, "rims", open_tasks["rims"], "reopened after reschedule", errors)
        complete_task(store, ids["Polish"])
        del open_tasks["rims"][ids["Polish"]]
        check_listings(store, "rims", open_tasks["rims"], "completed", errors)

    with closing(Store(config)) as store:
        for domain, deadlines in open_tasks.items():
            check_listings(store, domain, deadlines, "reopened", errors)
    assert not errors
