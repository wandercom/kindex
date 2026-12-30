"""A ten-minute tile lock must survive seasonal changes of local time."""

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
    # Seed 2 keeps just the minimized 01:59 -> 03:00 competing edit.
    probes = [60]
    if seed != 2:
        probes.extend([Random(seed).randrange(61, 599), 599])
    _check_tile_lock(tmp_path, monkeypatch, 3, day, probes, 600)


@pytest.mark.parametrize("day", [8, 9], ids=["spring-forward", "ordinary"])
def test_fractional_start_keeps_full_ttl(tmp_path, monkeypatch, day):
    _check_tile_lock(tmp_path, monkeypatch, 3, day, [60, 599.5, 599.999999], 600,
                     microsecond=750_000)


def test_rollback_keeps_foreign_edit_blocked(tmp_path, monkeypatch):
    # The first 01:59 must not see a second-hour 01:09 as already past.
    # The legacy local deadline of 02:09 is 70 elapsed minutes later.
    _check_tile_lock(tmp_path, monkeypatch, 11, 1, [1, 60, 599], 70 * 60)


def test_longer_refresh_preserves_rollback_deadline(tmp_path, monkeypatch):
    # From the first 01:59, 61 elapsed minutes lands at 02:00, outside
    # the repeated hour. The legacy refreshed deadline is 03:00.
    _check_tile_lock(tmp_path, monkeypatch, 11, 1, [61 * 60, 121 * 60 - 1],
                     121 * 60, ttl=60, refresh=61)


@pytest.mark.parametrize("ttl", [-1, 0])
def test_nonpositive_ttl_in_second_hour(tmp_path, monkeypatch, ttl):
    # One minute after the first 01:59 is the second 01:00.
    _check_tile_lock(tmp_path, monkeypatch, 11, 1, [], 0, ttl=ttl, offset=60)


def test_reader_without_spring_transition(tmp_path, monkeypatch):
    # Both start at UTC-7. Only the writer advances to UTC-6.
    _check_tile_lock(tmp_path, monkeypatch, 3, 8, [60, 599], 600,
                     writer="America/Denver", reader="America/Phoenix")


def _check_tile_lock(tmp_path, monkeypatch, month, day, probes, release_at, *,
                     microsecond=0, ttl=10, refresh=None, offset=0,
                     writer="America/Chicago", reader=None):
    zone = ZoneInfo(writer)
    start = datetime(2026, month, day, 1, 59, microsecond=microsecond, tzinfo=zone).timestamp() + offset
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
        locks.lock_node(notebook, tile, "kiln", ttl_minutes=ttl)
        if refresh is not None:
            locks.lock_node(notebook, tile, "kiln", ttl_minutes=refresh)
        if reader is not None:
            zone = ZoneInfo(reader)

        def check_observation(expected, absent):
            assert notebook.get_node(tile)["content"] == expected
            assert [n["id"] for n in notebook.fts_search(expected)] == [tile]
            assert not notebook.fts_search(absent)
            records = [export_record(n, [], {tile}, public=False)
                       for n in notebook.all_nodes()]
            assert [(r["id"], r["content"]) for r in records] == [(tile, expected)]

        for elapsed in probes:
            with pytest.raises(store.LockHeldError):
                notebook.edit_node(tile, actor="wheel", content="glossy")
            check_observation("matte", "glossy")

        elapsed = release_at
        notebook.edit_node(tile, actor="wheel", content="glossy")
        check_observation("glossy", "matte")
