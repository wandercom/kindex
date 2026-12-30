"""Task claims across clock changes and datetime limits."""

import datetime as dt
import tempfile
import unittest
from unittest.mock import patch
from zoneinfo import ZoneInfo

from kindex import tasks
from kindex.config import Config
from kindex.store import Store


class ClaimExpiryClock(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.store = Store(Config(data_dir=directory.name), manage_project_storage=False)
        self.addCleanup(self.store.close)
        self.task = tasks.create_task(self.store, "Check sample report")
        chicago = ZoneInfo("America/Chicago")
        self.start = dt.datetime(2026, 11, 1, 1, 50, tzinfo=chicago, fold=0)
        self.elapsed = 0

        class Clock(dt.datetime):
            @classmethod
            def now(cls, tz=None):
                instant = self.start.astimezone(dt.timezone.utc) + dt.timedelta(minutes=self.elapsed)
                if tz is None:
                    return instant.astimezone(self.start.tzinfo).replace(tzinfo=None)
                return instant.astimezone(tz)

        clock = patch.object(tasks, "datetime", wraps=dt, datetime=Clock, timezone=dt.timezone)
        clock.start()
        self.addCleanup(clock.stop)
        tasks.claim_task(self.store, self.task, "A", ttl_minutes=20)

    def test_active_at_19_minutes(self):
        self.elapsed = 19
        self.assertEqual(tasks.cleanup_expired_claims(self.store), 0)
        with self.assertRaisesRegex(ValueError, "already claimed by A"):
            tasks.claim_task(self.store, self.task, "B")

    def test_fractional_second_expiry(self):
        self.start = self.start.replace(microsecond=900000)
        tasks.claim_task(self.store, self.task, "A", ttl_minutes=20)
        self.elapsed = 19.99  # 19 minutes and 59.4 seconds
        self.assertEqual(tasks.cleanup_expired_claims(self.store), 0)
        self.elapsed = 20
        self.assertEqual(tasks.cleanup_expired_claims(self.store), 1)

    def test_renewal_beyond_utc_year_limit(self):
        ttl = 4193479980
        task = tasks.claim_task(self.store, self.task, "A", ttl_minutes=ttl)
        expiry = dt.datetime.fromisoformat(task["extra"]["claim"]["expires_at"])
        self.assertEqual(expiry - self.start, dt.timedelta(minutes=ttl))
        self.assertEqual(tasks.cleanup_expired_claims(self.store), 0)

    def test_renewal_before_utc_year_one(self):
        self.start = dt.datetime(2026, 11, 1, 9, tzinfo=ZoneInfo("Asia/Tokyo"))
        ttl = -1065484860
        for _ in range(2):
            task = tasks.claim_task(self.store, self.task, "A", ttl_minutes=ttl)
            expiry = dt.datetime.fromisoformat(task["extra"]["claim"]["expires_at"])
            self.assertEqual(expiry - self.start, dt.timedelta(minutes=ttl))
        self.assertEqual(tasks.cleanup_expired_claims(self.store), 1)

    def test_renewal_at_local_year_limits(self):
        for hours, limit in (
            (-13, dt.datetime(9999, 12, 31, 23, 59)),
            (15, dt.datetime.min),
        ):
            with self.subTest(hours=hours):
                zone = dt.timezone(dt.timedelta(hours=hours))
                self.start = dt.datetime(2026, 11, 1, 12, tzinfo=zone)
                duration = limit.replace(tzinfo=zone) - self.start
                ttl = duration // dt.timedelta(minutes=1)
                task = tasks.claim_task(self.store, self.task, "A", ttl_minutes=ttl)
                expiry = dt.datetime.fromisoformat(task["extra"]["claim"]["expires_at"])
                self.assertEqual(expiry - self.start, duration)
                self.assertEqual(tasks.cleanup_expired_claims(self.store), int(ttl < 0))

    def test_reclaim_at_expiry(self):
        self.elapsed = 20
        task = tasks.claim_task(self.store, self.task, "B")
        self.assertEqual(task["extra"]["claim"]["agent"], "B")

    def test_reclaim_one_minute_later(self):
        self.elapsed = 21
        task = tasks.claim_task(self.store, self.task, "B")
        self.assertEqual(task["extra"]["claim"]["agent"], "B")

    def test_sweep_reopens_unclaimed_task(self):
        self.elapsed = 20
        self.assertEqual(tasks.cleanup_expired_claims(self.store), 1)
        extra = tasks.get_task(self.store, self.task)["extra"]
        self.assertNotIn("claim", extra)
        self.assertEqual(extra["task_status"], "open")

    def test_legacy_local_expiry(self):
        self.elapsed = 21
        self.assertFalse(tasks._claim_expired({"expires_at": "2026-11-01T01:12:00"}))
        self.assertTrue(tasks._claim_expired({"expires_at": "2026-11-01T01:11:00"}))


if __name__ == "__main__":
    unittest.main()
