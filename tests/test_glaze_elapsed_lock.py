"""A ten-minute tile lock must survive a forward change of local time."""

from contextlib import closing
from datetime import datetime
from random import Random
from zoneinfo import ZoneInfo

import pytest

from kindex import locks, store
from kindex.config import Config
from kindex.graph_transfer import export_record


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("day", [8, 9], ids=["spring-forward", "ordinary"])
def test_elapsed_tile_lock(tmp_path, monkeypatch, seed, day):
    zone = ZoneInfo("America/Chicago")
    start = datetime(2026, 3, day, 1, 59, tzinfo=zone).timestamp()
    elapsed = 0

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls.fromtimestamp(start + elapsed, tz)

        @classmethod
        def fromtimestamp(cls, seconds, tz=None):
            instant = super().fromtimestamp(seconds, tz or zone)
            return instant if tz else instant.replace(tzinfo=None)

        def timestamp(self):
            return datetime.timestamp(self if self.tzinfo else self.replace(tzinfo=zone))

    monkeypatch.setattr(locks, "datetime", Clock)
    monkeypatch.setattr(store, "datetime", Clock)
    with closing(store.Store(Config(data_dir=str(tmp_path)))) as notebook:
        tile = notebook.add_node("Tile observation", content="matte")
        locks.lock_node(notebook, tile, "kiln", ttl_minutes=10)

        def check_observation(expected, absent):
            assert notebook.get_node(tile)["content"] == expected
            assert [n["id"] for n in notebook.fts_search(expected)] == [tile]
            assert not notebook.fts_search(absent)
            records = [export_record(n, [], {tile}, public=False)
                       for n in notebook.all_nodes()]
            assert [(r["id"], r["content"]) for r in records] == [(tile, expected)]

        # Seed 2 keeps just the minimized 01:59 -> 03:00 competing edit.
        probes = [60]
        if seed != 2:
            probes.extend([Random(seed).randrange(61, 599), 599])
        for elapsed in probes:
            with pytest.raises(store.LockHeldError):
                notebook.edit_node(tile, actor="wheel", content="glossy")
            check_observation("matte", "glossy")

        elapsed = 600
        notebook.edit_node(tile, actor="wheel", content="glossy")
        check_observation("glossy", "matte")
