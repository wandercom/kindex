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


def test_half_hour_spring_transition(tmp_path, monkeypatch):
    # At this transition 01:59 is followed by 02:30.
    _check_tile_lock(tmp_path, monkeypatch, 10, 4, [60, 599], 600,
                     writer="Australia/Lord_Howe")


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


def test_negative_ttl_just_after_spring_transition(tmp_path, monkeypatch):
    # At 03:00, the previous minute was 01:59. A naive 02:59 never occurred.
    _check_tile_lock(tmp_path, monkeypatch, 3, 8, [], 0, ttl=-1, offset=60)


def test_reader_without_spring_transition(tmp_path, monkeypatch):
    # Both start at UTC-7. Only the writer advances to UTC-6.
    _check_tile_lock(tmp_path, monkeypatch, 3, 8, [60, 599], 600,
                     writer="America/Denver", reader="America/Phoenix")


def test_only_reader_springs_forward(tmp_path, monkeypatch):
    # The reader's 03:00 must not expire the writer's 02:09 deadline.
    _check_tile_lock(tmp_path, monkeypatch, 3, 8, [60, 599.999999], 600,
                     writer="America/Phoenix", reader="America/Denver")


def test_lock_acquired_in_second_hour(tmp_path, monkeypatch):
    # Both 01:00 and 01:10 occur twice. This lock starts in the second pair.
    _check_tile_lock(tmp_path, monkeypatch, 11, 1, [60, 599], 600, offset=60)


def test_expired_lock_stays_expired_when_hour_repeats(tmp_path, monkeypatch):
    # A lock from the first 01:00 to 01:10 is gone by the second 01:00.
    _check_tile_lock(tmp_path, monkeypatch, 11, 1, [60, 599], 3600, offset=-59 * 60)


def test_sweep_with_new_and_legacy_locks(tmp_path, monkeypatch):
    start = datetime(2026, 3, 8, 1, 59, tzinfo=ZoneInfo("America/Phoenix"))
    clock = _install_clock(monkeypatch, start)
    with closing(store.Store(Config(data_dir=str(tmp_path)))) as notebook:
        tile = notebook.add_node("Tile observation")
        locks.lock_node(notebook, tile, "kiln", ttl_minutes=10)
        legacy = notebook.add_node("Previous firing", extra={
            "lock": {"agent": "kiln", "expires_at": "2026-03-08T03:10:00"},
        })

        clock.zone = ZoneInfo("America/Denver")
        clock.elapsed = 60  # 03:00 for the reader
        assert locks.cleanup_expired_locks(notebook) == 0
        with pytest.raises(store.LockHeldError):
            locks.unlock_node(notebook, tile, "wheel")
        with pytest.raises(store.LockHeldError):
            locks.lock_node(notebook, tile, "wheel")

        clock.elapsed = 600  # 03:09 for the reader
        assert locks.cleanup_expired_locks(notebook) == 1
        assert "lock" not in notebook.get_node(tile)["extra"]
        assert store.active_lock(notebook.get_node(legacy))["agent"] == "kiln"
        clock.elapsed = 660
        assert locks.cleanup_expired_locks(notebook) == 1
        assert "lock" not in notebook.get_node(legacy)["extra"]


def _install_clock(monkeypatch, start, offset=0):
    initial = start.timestamp() + offset

    class Clock(datetime):
        zone = start.tzinfo
        elapsed = 0

        @classmethod
        def now(cls, tz=None):
            return cls.fromtimestamp(initial + cls.elapsed, tz)

        @classmethod
        def fromtimestamp(cls, seconds, tz=None):
            instant = super().fromtimestamp(seconds, tz or cls.zone)
            return instant if tz else instant.replace(tzinfo=None)

        def timestamp(self):
            return datetime.timestamp(self if self.tzinfo else self.replace(tzinfo=self.zone))

    monkeypatch.setattr(locks, "datetime", Clock)
    monkeypatch.setattr(store, "datetime", Clock)
    return Clock


def _check_tile_lock(tmp_path, monkeypatch, month, day, probes, release_at, *,
                     microsecond=0, ttl=10, refresh=None, offset=0,
                     writer="America/Chicago", reader=None):
    start = datetime(2026, month, day, 1, 59, microsecond=microsecond, tzinfo=ZoneInfo(writer))
    clock = _install_clock(monkeypatch, start, offset)
    with closing(store.Store(Config(data_dir=str(tmp_path)))) as notebook:
        tile = notebook.add_node("Tile observation", content="matte")
        locks.lock_node(notebook, tile, "kiln", ttl_minutes=ttl)
        if refresh is not None:
            locks.lock_node(notebook, tile, "kiln", ttl_minutes=refresh)
        if reader is not None:
            clock.zone = ZoneInfo(reader)

        def check_observation(expected, absent):
            assert notebook.get_node(tile)["content"] == expected
            assert [n["id"] for n in notebook.fts_search(expected)] == [tile]
            assert not notebook.fts_search(absent)
            records = [export_record(n, [], {tile}, public=False)
                       for n in notebook.all_nodes()]
            assert [(r["id"], r["content"]) for r in records] == [(tile, expected)]

        for elapsed in probes:
            clock.elapsed = elapsed
            with pytest.raises(store.LockHeldError):
                notebook.edit_node(tile, actor="wheel", content="glossy")
            check_observation("matte", "glossy")

        clock.elapsed = release_at
        notebook.edit_node(tile, actor="wheel", content="glossy")
        check_observation("glossy", "matte")
