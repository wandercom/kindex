"""Regression checks for desktop notification lease status."""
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

    def desktop_at(self, now):
        cfg = {"enabled": True, "desktop_enabled": True, "mail_enabled": False}
        changes = self.conn.total_changes
        with patch.object(notifications.time, "time", return_value=now), \
             patch.object(notifications, "submit_desktop") as submit:
            snapshot = notifications.transport_snapshot(self.conn, cfg)
        submit.assert_not_called()
        self.assertEqual(self.conn.total_changes, changes)
        return snapshot["desktop"]

    def state_at(self, now):
        return self.desktop_at(now)["state"]

    def test_newer_unread_failure_remains_visible_after_expiry(self):
        self.conn.execute(
            """INSERT INTO health_alerts VALUES
               ('sample', 'a', 1000, 1000, NULL, NULL, '{}'),
               ('other', 'b', 1001, 1001, NULL, NULL, '{}')"""
        )
        self.conn.execute(
            """INSERT INTO health_alert_transports
               (alert_id, name, attempted_at, error)
               VALUES ('other', 'desktop', 1001, 'unsupported_platform')"""
        )
        self.conn.commit()
        self.assertEqual(self.state_at(1019), "attempting")
        for now in (1020, 1100):
            desktop = self.desktop_at(now)
            self.assertEqual(desktop["state"], "failed")
            self.assertEqual(desktop["error"], "unsupported_platform")

    def test_abandoned_unread_claim_survives_newer_success(self):
        self.conn.execute(
            """INSERT INTO health_alerts VALUES
               ('sample', 'a', 1000, 1000, NULL, NULL, '{}'),
               ('other', 'b', 1001, 1001, NULL, NULL, '{}')"""
        )
        self.conn.execute(
            """INSERT INTO health_alert_transports
               (alert_id, name, attempted_at, accepted_at)
               VALUES ('other', 'desktop', 1001, 1001)"""
        )
        self.conn.commit()
        self.assertEqual(self.state_at(1020), "expired")
        self.assertEqual(self.state_at(1019), "attempting")
        self.assertEqual(self.state_at(1100), "expired")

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

    def test_replacement_after_timeout(self):
        self.conn.execute(
            """UPDATE health_alert_transports SET error='timeout',
               attempted_at=1100, claim_until=1120, claim_token='replacement'"""
        )
        self.conn.commit()
        self.assertEqual(self.state_at(1101), "attempting")
        self.assertEqual(self.state_at(1120), "expired")

    def test_retry_after_previous_submission(self):
        self.conn.execute("UPDATE health_alert_transports SET accepted_at=500")
        self.assertEqual(self.state_at(1019), "attempting")
        self.assertEqual(self.state_at(1020), "expired")

    def test_completed_attempts(self):
        self.conn.execute(
            """UPDATE health_alert_transports
               SET claim_until=NULL, claim_token=NULL, error='timeout'"""
        )
        self.assertEqual(self.state_at(1100), "failed")
        self.conn.execute("UPDATE health_alert_transports SET error=NULL, accepted_at=1001")
        self.assertEqual(self.state_at(1100), "submitted")

    def test_missing_lease(self):
        self.conn.execute("UPDATE health_alert_transports SET claim_until=NULL, claim_token=NULL")
        self.assertEqual(self.state_at(1019), "expired")

    def test_tied_acknowledged_success_does_not_hide_expiry(self):
        self.check_acknowledged_success(1000)

    def test_newer_acknowledged_success_does_not_hide_expiry(self):
        self.check_acknowledged_success(1001)

    def check_acknowledged_success(self, attempted_at):
        self.conn.execute(
            """INSERT INTO health_alerts VALUES
               ('sample', 'a', 1000, 1000, NULL, NULL, '{}'),
               ('old', 'b', 1000, 1002, 1002, NULL, '{}')"""
        )
        self.conn.execute(
            """INSERT INTO health_alert_transports
               (alert_id, name, attempted_at, accepted_at)
               VALUES ('old', 'desktop', ?, ?)""",
            (attempted_at, attempted_at),
        )
        self.conn.commit()
        self.assertEqual(self.state_at(1019), "attempting")
        self.assertEqual(self.state_at(1020), "expired")
        self.assertEqual(self.state_at(1100), "expired")

    def test_live_replacement_wins_tied_diagnostic_time(self):
        # The acknowledged alert still has its abandoned transport row.
        self.conn.execute(
            """INSERT INTO health_alerts VALUES
               ('sample', 'a', 1000, 1002, 1002, NULL, '{}'),
               ('other', 'b', 1000, 1000, NULL, NULL, '{}')"""
        )
        self.conn.execute(
            """INSERT INTO health_alert_transports
               (alert_id, name, attempted_at, claim_until, claim_token)
               VALUES ('other', 'desktop', 1000, 1120, 'replacement')"""
        )
        self.conn.commit()
        self.assertEqual(self.state_at(1101), "attempting")
        self.assertEqual(self.state_at(1120), "expired")

    def test_completed_alert_wins_tie_between_transports_without_inbox_rows(self):
        self.conn.execute(
            """INSERT INTO health_alert_transports
               (alert_id, name, attempted_at, error, claim_until, claim_token)
               VALUES ('retry', 'desktop', 1000, 'timeout', 1120, 'replacement')"""
        )
        self.conn.commit()
        self.assertEqual(self.state_at(1101), "attempting")
        self.conn.execute(
            """UPDATE health_alert_transports SET accepted_at=1000, error=NULL,
               claim_until=NULL, claim_token=NULL WHERE alert_id='retry'"""
        )
        self.conn.commit()
        self.assertEqual(self.state_at(1102), "submitted")

    def test_live_replacement_wins_over_newer_diagnostic_time(self):
        self.conn.execute(
            """INSERT INTO health_alert_transports
               (alert_id, name, attempted_at, claim_until, claim_token)
               VALUES ('other', 'desktop', 900, 1120, 'replacement')"""
        )
        self.conn.commit()
        self.assertEqual(self.state_at(1101), "attempting")

    def test_unread_success_does_not_hide_tied_abandoned_claim(self):
        self.conn.execute(
            """INSERT INTO health_alerts VALUES
               ('old', 'a', 900, 1000, NULL, NULL, '{}'),
               ('sample', 'b', 950, 1000, NULL, NULL, '{}')"""
        )
        self.conn.execute(
            """INSERT INTO health_alert_transports
               (alert_id, name, attempted_at, accepted_at)
               VALUES ('old', 'desktop', 1000, 1000)"""
        )
        self.conn.commit()
        self.assertEqual(self.state_at(1019), "attempting")
        self.assertEqual(self.state_at(1020), "expired")
        self.assertEqual(self.state_at(1100), "expired")
