"""Offline calibration sequences checked against a ledger of intended saves."""

import json
import random
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timedelta
from math import sqrt
from threading import Barrier
from types import SimpleNamespace

import pytest

from kindex import grounding, vectors
from kindex.config import Config
from kindex.store import Store


class Clock:
    instant = datetime(2025, 1, 1)

    def now(self):
        return self.instant


class Collection:
    def __init__(self, path, clock):
        self.config = Config(data_dir=str(path))
        self.clock = clock
        self.history = []
        self.current = None
        self.store = Store(self.config)
        self.store.conn.execute("CREATE TABLE node_vector_meta (node_id TEXT)")
        self.store.conn.execute("INSERT INTO node_vector_meta VALUES ('sample')")
        self.store.conn.commit()

    def reopen(self):
        self.store.close()
        self.store = Store(self.config)

    def remember(self, expected):
        if expected not in self.history:
            self.history.append(expected)
        self.current = expected

    def measure(self, score):
        self.score = score
        record = grounding.calibrate(
            self.store, self.config, queries=("sample",), percentile=100
        )
        expected = grounding.CalibrationRecord(
            provider="synthetic", model="test", floor=score, percentile=100,
            sample_size=1, corpus_node_count=0, embedding_count=1,
            calibrated_at=self.clock.now().isoformat(),
        )
        assert record == expected
        self.remember(expected)

    def copy_from(self, source):
        record = grounding.load_calibration(source.store, "synthetic", "test")
        assert record == source.current
        if record is not None:
            grounding.save_calibration(self.store, record)
            self.remember(source.current)

    def check(self):
        rows = []
        while True:
            page = self.store.conn.execute(
                "SELECT value FROM meta WHERE key LIKE ? ORDER BY rowid LIMIT 2 OFFSET ?",
                ("grounding.calibration.history.synthetic:test.%", len(rows)),
            ).fetchall()
            if not page:
                break
            rows.extend(json.loads(row[0]) for row in page)
        assert rows == [record.to_dict() for record in self.history]
        assert grounding.load_calibration(self.store, "synthetic", "test") == self.current
        verdict = grounding.evaluate(
            self.store, self.config, [("sample", 0.625)], provider="synthetic", model="test"
        )
        if self.current is None:
            assert verdict.verdict == grounding.UNCALIBRATED
            assert "uncalibrated" in verdict.note()
            return
        assert verdict.best_similarity == 0.625
        assert verdict.floor == self.current.floor
        if self.current.floor > 0.625:
            assert verdict.verdict == grounding.UNGROUNDED
            assert "best similarity 0.625" in verdict.note()
            assert f"floor {self.current.floor:.3f}" in verdict.note()
        else:
            assert verdict.is_grounded
            assert not verdict.reason


@pytest.fixture
def collections(tmp_path, monkeypatch):
    clock = Clock()
    pair = [Collection(tmp_path / name, clock) for name in ("first", "second")]

    def search(store, query, top_k):
        score = next(c.score for c in pair if c.store is store)
        if score is None:
            raise InterruptedError("measurement interrupted")
        return [{"vec_distance": sqrt(2 * (1 - score))}]

    monkeypatch.setattr(grounding, "datetime", clock)
    monkeypatch.setattr(vectors, "_resolve_embedding_config",
                        lambda config: ("synthetic", "test", None, None))
    monkeypatch.setattr(vectors, "vector_search", search)
    yield pair
    for collection in pair:
        collection.store.close()


@pytest.mark.parametrize("scores", [(0.50, 0.75), (0.75, 0.50)])
def test_same_second(collections, scores):
    source, target = collections
    source.check()
    for score in scores:
        source.measure(score)
        source.check()
        target.copy_from(source)
    source.reopen()
    source.check()
    target.reopen()
    target.check()
    source.measure(scores[0])
    source.check()
    target.check()


@pytest.mark.parametrize("elapsed_seconds", [0, 1])
def test_save_with_pending_write_survives_reopen(collections, elapsed_seconds):
    source, _ = collections
    source.measure(0.50)
    source.clock.instant += timedelta(seconds=elapsed_seconds)
    source.store.conn.execute("INSERT INTO meta (key, value) VALUES ('unrelated', 'keep')")
    assert source.store.conn.in_transaction
    source.measure(0.75)
    source.reopen()
    source.check()
    assert source.store.get_meta("unrelated") == "keep"


def test_adjacent_seconds_retry_and_interruption(collections):
    source, _ = collections
    source.measure(0.5)
    source.measure(0.5)
    source.check()
    source.clock.instant += timedelta(seconds=1)
    source.measure(0.5)
    source.check()
    with pytest.raises(InterruptedError):
        source.measure(None)
    source.reopen()
    source.check()
    source.measure(0.75)
    source.check()


def test_unreadable_history_preserved_across_save_and_retry(collections):
    source, _ = collections
    source.clock.instant -= timedelta(seconds=1)
    source.measure(0.50)
    source.clock.instant += timedelta(seconds=1)
    key = "grounding.calibration.history.synthetic:test.2025-01-01T00:00:00"
    source.store.set_meta(key, "")

    for _ in range(2):
        source.measure(0.75)
        source.reopen()
        assert grounding.load_calibration(source.store, "synthetic", "test") == source.current
        assert source.store.get_meta(key) == ""
        rows = source.store.conn.execute(
            "SELECT value FROM meta WHERE key LIKE ? AND key != ? ORDER BY rowid",
            ("grounding.calibration.history.synthetic:test.%", key),
        )
        assert [json.loads(row[0]) for row in rows] == [r.to_dict() for r in source.history]


def test_null_history_is_occupied(collections):
    source, _ = collections
    key = "grounding.calibration.history.synthetic:test.2025-01-01T00:00:00"
    with source.store.conn as conn:
        conn.execute("INSERT INTO meta (key, value) VALUES (?, NULL)", (key,))
    source.measure(0.5)
    source.measure(0.5)
    source.reopen()
    rows = source.store.conn.execute(
        "SELECT key, value FROM meta WHERE key LIKE ? ORDER BY rowid", (key + "%",)
    ).fetchall()
    assert len(rows) == 2
    assert tuple(rows[0]) == (key, None)
    assert json.loads(rows[1][1]) == source.current.to_dict()
    assert grounding.load_calibration(source.store, "synthetic", "test") == source.current


def test_secret_in_generated_suffix_rolls_back(collections, monkeypatch):
    from kindex import privacy

    source, _ = collections
    source.measure(0.5)
    monkeypatch.setattr(privacy, "mask_known_secrets",
                        lambda text: text.replace("00:00:00.000001", "$SAMPLE"))
    with pytest.raises(ValueError, match="Metadata keys"):
        source.measure(0.75)
    source.reopen()
    source.check()


def test_concurrent_saves_share_history(collections):
    source, target = collections
    source.measure(0.5)
    records = [source.current, replace(source.current, floor=0.75)]
    ready = Barrier(2, timeout=10)

    def save(record):
        store = Store(target.config)
        try:
            ready.wait()
            grounding.save_calibration(store, record)
        finally:
            store.close()

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(save, records))
    target.reopen()
    rows = target.store.conn.execute(
        "SELECT value FROM meta WHERE key LIKE ? ORDER BY rowid",
        ("grounding.calibration.history.synthetic:test.%",),
    )
    history = [json.loads(row[0]) for row in rows]
    expected = [record.to_dict() for record in records]
    assert history in (expected, expected[::-1])
    current = grounding.load_calibration(target.store, "synthetic", "test")
    assert current.to_dict() == history[-1]


@pytest.mark.parametrize("pending", [False, True])
def test_interrupt_after_savepoint(collections, pending):
    source, _ = collections
    source.measure(0.50)
    conn = source.store.conn
    if pending:
        conn.execute("INSERT INTO meta (key, value) VALUES ('unrelated', 'keep')")
    assert conn.in_transaction is pending

    class InterruptingConnection:
        def __getattr__(self, name):
            return getattr(conn, name)

        def execute(self, sql, *args):
            cursor = conn.execute(sql, *args)
            if sql.startswith("SAVEPOINT "):
                self.acquired = sql.split()[1]
                raise KeyboardInterrupt("after savepoint")
            return cursor

    wrapped = InterruptingConnection()
    updated = replace(source.current, floor=0.75)
    with pytest.raises(KeyboardInterrupt, match="after savepoint"):
        grounding.save_calibration(SimpleNamespace(conn=wrapped), updated)
    assert conn.in_transaction is pending
    with pytest.raises(sqlite3.OperationalError, match="no such savepoint"):
        conn.execute(f"RELEASE {wrapped.acquired}")
    if pending:
        assert source.store.get_meta("unrelated") == "keep"
        conn.rollback()
        assert source.store.get_meta("unrelated") is None
    source.check()


def test_failed_savepoint_acquisition_preserves_caller_savepoint(collections):
    source, _ = collections
    source.measure(0.50)
    conn = source.store.conn
    conn.execute("SAVEPOINT save_calibration")
    conn.execute("INSERT INTO meta (key, value) VALUES ('unrelated', 'keep')")

    def execute(sql, *args):
        if sql.startswith("SAVEPOINT "):
            raise KeyboardInterrupt("before savepoint")
        return conn.execute(sql, *args)

    wrapped = SimpleNamespace(execute=execute, in_transaction=True)
    with pytest.raises(KeyboardInterrupt, match="before savepoint"):
        grounding.save_calibration(SimpleNamespace(conn=wrapped), source.current)
    assert source.store.get_meta("unrelated") == "keep"
    conn.execute("ROLLBACK TO save_calibration")
    conn.execute("RELEASE save_calibration")
    assert source.store.get_meta("unrelated") is None
    source.check()


@pytest.mark.parametrize("pending", [False, True])
def test_interrupted_history_write_keeps_previous_current(collections, pending):
    source, _ = collections
    source.measure(0.5)
    source.store.conn.execute("""
        CREATE TEMP TRIGGER interrupt_history BEFORE INSERT ON meta
        WHEN NEW.key LIKE 'grounding.calibration.history.%'
        BEGIN SELECT RAISE(ABORT, 'history interrupted'); END
    """)
    if pending:
        source.store.conn.execute("INSERT INTO meta (key, value) VALUES ('unrelated', 'keep')")
    with pytest.raises(sqlite3.IntegrityError, match="history interrupted"):
        source.measure(0.75)
    source.check()
    if pending:
        source.store.conn.commit()
        source.store.conn.execute("DROP TRIGGER interrupt_history")
        source.measure(0.75)
    source.reopen()
    source.check()
    if pending:
        assert source.store.get_meta("unrelated") == "keep"


@pytest.mark.parametrize("seed", range(10))
def test_calibration_sequence(collections, seed):
    rng = random.Random(seed)
    actions = rng.choices(
        ["measure", "tick", "copy", "retry", "interrupt", "reopen"],
        weights=[40, 15, 15, 10, 10, 10], k=50,
    )
    for action in actions:
        source, target = rng.sample(collections, 2)
        if action == "measure":
            source.measure(rng.choice([0.25, 0.5, 0.75, 0.875]))
        elif action == "tick":
            source.clock.instant += timedelta(seconds=1)
        elif action == "copy":
            target.copy_from(source)
        elif action == "retry":
            source.copy_from(source)
        elif action == "interrupt":
            with pytest.raises(InterruptedError):
                source.measure(None)
        else:
            source.reopen()
        for collection in collections:
            collection.check()
