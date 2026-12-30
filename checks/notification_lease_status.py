"""Run with PYTHONPATH=src python -m unittest checks.notification_lease_status."""
import sqlite3
import unittest
from unittest.mock import patch

from kindex import supervisor_notifications as notifications


class NotificationLeaseStatus(unittest.TestCase):
    def setUp(self):
        self.conn = sqlite3.connect(":memory:")
        self.addCleanup(self.conn.close)
        self.conn.row_factory = sqlite3.Row
        notifications.ensure_schema(self.conn)
        self.conn.execute(
            """INSERT INTO health_alert_transports
               (alert_id, name, attempted_at, claim_until, claim_token)
               VALUES ('sample', 'desktop', 1000, 1020, 'first')"""
        )
        self.conn.commit()

    def state_at(self, now):
        cfg = {"enabled": True, "desktop_enabled": True, "mail_enabled": False}
        changes = self.conn.total_changes
        with patch.object(notifications.time, "time", return_value=now), \
             patch.object(notifications, "submit_desktop") as submit:
            snapshot = notifications.transport_snapshot(self.conn, cfg)
        submit.assert_not_called()
        self.assertEqual(self.conn.total_changes, changes)
        return snapshot["desktop"]["state"]

    def test_live_claim(self):
        self.assertEqual(self.state_at(1019), "attempting")

    def test_expiry_boundary(self):
        self.assertEqual(self.state_at(1020), "expired")

    def test_abandoned_claim(self):
        self.assertEqual(self.state_at(1100), "expired")

    def test_replacement_claim(self):
        self.conn.execute(
            """UPDATE health_alert_transports
               SET attempted_at=1100, claim_until=1120, claim_token='replacement'"""
        )
        self.conn.commit()
        self.assertEqual(self.state_at(1101), "attempting")
