"""Attachment reports must tolerate damaged receipts and reject stale WAL reads."""

import json
import os
import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from kindex import attach, supervisor_health
from kindex.config import Config


class TestRegistryResilience(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name).resolve()
        self.health = self.home / "health"
        self.db = self.health / attach.REGISTRY_FILE
        env = patch.dict(os.environ, HOME=str(self.home), KIN_HEALTH_DIR=str(self.health))
        env.start()
        self.addCleanup(env.stop)
        self.cfg = Config(data_dir=str(self.home / "data"))
        scope = dict(project_path=str(self.home), agent="codex", session_id="example")
        supervisor_health.record(scope, "use", dict(timestamp=100, outcome="success", tool="search"))

    def report(self):
        return attach.check(self.cfg, self.home, self.health, now=200, days=1, markers=())

    def assert_one_call(self, searches):
        report = self.report()
        self.assertEqual(report.registry.state, "present")
        self.assertEqual(report.summary.used, 1)
        use = next(h.use for h in report.harnesses if h.harness == "codex")
        self.assertEqual(use.model_dump(), dict(
            state="used", why="", sessions=1, hook_events=0, tool_calls=1,
            session_tags=0, searches=searches, captures=0, last_use_at="1970-01-01T00:01:40+00:00",
        ))

    def test_invalid_details_do_not_count_or_move_last_use(self):
        # events.details is TEXT NOT NULL without a JSON constraint. Bypass
        # the writer's filtering to exercise the report's own input boundary.
        with closing(sqlite3.connect(self.db)) as conn:
            for raw in ('{"outcome":', '[{"outcome":"success"}]', 'null'):
                with self.subTest(raw=raw):
                    with conn:
                        conn.execute("DELETE FROM events WHERE at=150")
                        conn.execute(
                            "INSERT INTO events(scope_id, kind, at, details) "
                            "SELECT scope_id, 'use', 150, ? FROM events WHERE at=100", (raw,))
                    self.assert_one_call(searches=1)

    def test_non_string_tool_counts_once_without_a_category(self):
        with closing(sqlite3.connect(self.db)) as conn:
            for tool in (["search"], {"tool": "add"}):
                with self.subTest(tool=tool):
                    raw = json.dumps(dict(outcome="success", initiator="agent", tool=tool))
                    with conn:
                        conn.execute("UPDATE events SET details=?", (raw,))
                    self.assert_one_call(searches=0)

    def snapshot(self):
        return {p.name: p.read_bytes() for p in self.health.iterdir()}

    def assert_unreadable(self, report):
        self.assertEqual(report.registry.state, "unreadable")
        self.assertEqual(report.summary.used, 0)
        for harness in report.harnesses:
            reason = "not-attributed" if harness.harness == "muse" else "registry-unreadable"
            self.assertEqual(harness.use.model_dump(), dict(
                state="no-evidence", why=reason, sessions=0, hook_events=0, tool_calls=0,
                session_tags=0, searches=0, captures=0, last_use_at=None,
            ))

    def test_pending_frames_before_open_reject_even_if_checkpointed_at_open(self):
        with closing(sqlite3.connect(self.db)) as writer:
            self.assertEqual(writer.execute("PRAGMA journal_mode=WAL").fetchone(), ("wal",))
            with writer:
                writer.execute("UPDATE events SET at=150")
            wal = self.health / (self.db.name + "-wal")
            self.assertGreater(wal.stat().st_size, 0)
            before = self.snapshot()
            connect = sqlite3.connect

            def checkpoint_at_open(*args, **kwargs):
                # Only reached if the first guard lets the reader through.
                writer.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
                self.assertEqual(wal.stat().st_size, 0)
                return connect(*args, **kwargs)

            with patch.object(sqlite3, "connect", checkpoint_at_open):
                report = self.report()
            self.assert_unreadable(report)
            self.assertEqual(self.snapshot(), before)

    def test_frames_committed_after_open_invalidate_the_query(self):
        self.assert_commit_invalidates_query(after_fetch=False)

    def test_frames_committed_after_fetch_invalidate_the_query(self):
        self.assert_commit_invalidates_query(after_fetch=True)

    def assert_commit_invalidates_query(self, *, after_fetch):
        with closing(sqlite3.connect(self.db)) as writer:
            self.assertEqual(writer.execute("PRAGMA journal_mode=WAL").fetchone(), ("wal",))
            before = self.snapshot()
            connect = sqlite3.connect
            after_commit = {}

            def commit_update():
                self.assertEqual(self.snapshot(), before)
                with writer:
                    writer.execute("UPDATE events SET at=150")
                after_commit.update(self.snapshot())

            class EventCursor(sqlite3.Cursor):
                def fetchall(cursor):
                    rows = super().fetchall()
                    self.assertEqual([row[3] for row in rows], [100])
                    commit_update()
                    return rows

            class EventReader(sqlite3.Connection):
                def execute(reader, *args, **kwargs):
                    return reader.cursor(factory=EventCursor).execute(*args, **kwargs)

            def open_reader(*args, **kwargs):
                if after_fetch:
                    return connect(*args, factory=EventReader, **kwargs)
                reader = connect(*args, **kwargs)
                commit_update()
                return reader

            with patch.object(sqlite3, "connect", open_reader):
                report = self.report()
            self.assertTrue(after_commit[self.db.name + "-wal"])
            self.assert_unreadable(report)
            self.assertEqual(self.snapshot(), after_commit)
