"""Small reproducer for deadline ordering across local midnight."""

from contextlib import closing

import pytest

from kindex.config import Config
from kindex.store import Store
from kindex.tasks import create_task, list_tasks


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("limit", [None, 1])
@pytest.mark.parametrize("wind_due", ["2040-06-02T00:15:00+01:00", "2040-06-01T23:15:00+00:00"])
def test_earlier_deadline_first(tmp_path, reverse, limit, wind_due):
    config = Config(data_dir=str(tmp_path))
    tasks = [("Log wind", wind_due), ("Read gauge", "2040-06-01T23:45:00+00:00")]
    with closing(Store(config)) as store:
        for title, due in reversed(tasks) if reverse else tasks:
            create_task(store, title, priority=3, due=due)

    with closing(Store(config)) as store:
        rows = list_tasks(store, limit=limit)
        assert [row["title"] for row in rows] == ["Log wind", "Read gauge"][:limit]
