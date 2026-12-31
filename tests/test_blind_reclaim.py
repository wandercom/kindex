"""Exercise actual lease replacement independently of diagnostic timestamps."""
import sqlite3
from contextlib import closing
from unittest.mock import patch

import pytest

from kindex import supervisor_notifications as n


def test_claim_lifecycle():
    cfg = dict(enabled=True, desktop_enabled=True, mail_enabled=False,
               consecutive_checks=1, cooldown_seconds=300)
    issues = [dict(id="missing_hooks", code="missing_hooks", consecutive_checks=1)]
    with closing(sqlite3.connect(":memory:")) as db, patch.object(
        n.time, "time"
    ) as clock, patch.object(n, "submit_desktop", side_effect=SystemExit) as send:
        db.row_factory = sqlite3.Row
        n.ensure_schema(db)

        def claim():
            return tuple(db.execute(
                "SELECT * FROM health_alert_transports WHERE name='desktop'"
            ).fetchone())

        def abandon(wall, diagnostic):
            clock.return_value = wall
            with pytest.raises(SystemExit):
                n.reconcile(db, issues, diagnostic, cfg, True, None)
            assert not db.in_transaction
            return claim()

        first = abandon(1000, 1000)
        changes = db.total_changes
        for now in (1019, 1019.99999, 1020, 1100):
            clock.return_value = now
            state = n.transport_snapshot(db, cfg)["desktop"]
            assert state["state"] == "attempting" if now < 1020 else state["state"] == "expired"
            assert state["accepted_at"] is None
            assert claim() == first and db.total_changes == changes
            assert send.call_count == 1
        second = abandon(1100.25, 900)
        assert second[-1] != first[-1]
        assert n.transport_snapshot(db, cfg)["desktop"]["state"] == "attempting"
        clock.return_value = 1120.25
        assert n.transport_snapshot(db, cfg)["desktop"]["state"] == "expired"
        assert send.call_count == 2
