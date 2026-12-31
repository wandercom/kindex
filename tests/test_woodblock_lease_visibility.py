"""Transport status must keep unfinished attempts on unread alerts visible."""

import json
import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from datetime import datetime, timedelta, timezone
from random import Random
from unittest.mock import patch

import pytest

from kindex import supervisor_health as health
from kindex import supervisor_notifications as notifications


MIDNIGHT = datetime(2032, 3, 1, tzinfo=timezone.utc)
TICK = timedelta(microseconds=1)
CONFIG = {"enabled": True, "desktop_enabled": True, "mail_enabled": False}


@pytest.fixture
def inbox():
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.row_factory = sqlite3.Row
        notifications.ensure_schema(conn)
        with patch.object(notifications.time, "time", return_value=MIDNIGHT.timestamp()), \
             patch.object(notifications, "submit_desktop") as submit:
            yield conn
        submit.assert_not_called()


def _add(conn, drawer, label, at, *, submitted=False, lease=None, error=None):
    alert_id = f"{drawer}/{label}"
    payload = notifications._projection({
        "code": "missing_hooks",
        "scope": {"project_path": f"/{drawer}", "session_id": label},
    })
    stamp = at.timestamp()
    conn.execute(
        """INSERT INTO health_alerts (id, issue_id, created_at, updated_at, payload)
           VALUES (?, ?, ?, ?, ?)""",
        (alert_id, f"issue/{alert_id}", stamp, stamp, payload),
    )
    conn.execute(
        """INSERT INTO health_alert_transports
           (alert_id, name, attempted_at, accepted_at, error, claim_until, claim_token)
           VALUES (?, 'desktop', ?, ?, ?, ?, ?)""",
        (alert_id, stamp, stamp if submitted else None, error,
         lease.timestamp() if lease else None, "worker" if lease else None),
    )
    return alert_id


def _check(conn, unread, state, at, *, accepted_at=None, error=None):
    in_transaction = conn.in_transaction
    changes = conn.total_changes
    before = notifications.inbox_snapshot(conn)
    assert before["unread_count"] == unread
    desktop = notifications.transport_snapshot(conn, CONFIG)["desktop"]
    assert notifications.inbox_snapshot(conn) == before
    assert conn.total_changes == changes
    assert conn.in_transaction == in_transaction
    assert desktop["state"] == state
    assert desktop["attempted_at"] == at.isoformat()
    assert desktop["accepted_at"] == (accepted_at.isoformat() if accepted_at is not None else None)
    assert desktop["error"] == error


def _check_ack_during_status(tmp_path, at):
    cfg = {**CONFIG, "mail_enabled": True}
    with (
        patch.object(health, "health_dir", return_value=tmp_path / "health"),
        patch.object(health, "settings", return_value=cfg),
        patch.object(health, "_time", return_value=at.timestamp()),
    ):
        with health._db() as writer:
            # Let a second connection commit while the status reader is active.
            writer.execute("PRAGMA journal_mode=WAL")
            cedar = _add(writer, "cedar", "wave", at)
            _add(writer, "mulberry", "wave", MIDNIGHT, submitted=True)
            writer.execute(
                """INSERT INTO health_alert_transports (alert_id, name, attempted_at, accepted_at)
                   SELECT alert_id, 'mail', attempted_at, accepted_at
                   FROM health_alert_transports WHERE name='desktop'"""
            )

        def ack_on_first_receipt(cursor, values):
            # Commit exactly once, after SQLite has selected the first receipt.
            cursor.row_factory = sqlite3.Row
            ack = health.ack(cedar)
            assert ack["ok"]
            return sqlite3.Row(cursor, values)

        snapshot = notifications.transport_snapshot

        def read_during_ack(conn, cfg):
            with closing(conn.cursor()) as cursor:
                cursor.row_factory = ack_on_first_receipt
                return snapshot(cursor, cfg)

        with patch.object(notifications, "transport_snapshot", read_during_ack):
            during = health.status()
        after = health.status()

    assert during["unread_count"] == 2
    assert after["unread_count"] == 1
    for name in ("desktop", "mail"):
        assert during["transports"][name]["state"] == "expired"
        assert during["transports"][name]["attempted_at"] == MIDNIGHT.isoformat()
        assert during["transports"][name]["accepted_at"] is None
        assert after["transports"][name]["state"] == "submitted"
        assert after["transports"][name]["accepted_at"] == MIDNIGHT.isoformat()


def _check_ack_before_receipts(tmp_path, at):
    failed_at = MIDNIGHT + TICK
    with (
        patch.object(health, "health_dir", return_value=tmp_path / "before-receipts"),
        patch.object(health, "settings", return_value=CONFIG),
        patch.object(health, "_time", return_value=(failed_at + TICK).timestamp()),
    ):
        with health._db() as writer:
            writer.execute("PRAGMA journal_mode=WAL")
            _add(writer, "cedar", "wave", at)
            mulberry = _add(writer, "mulberry", "wave", failed_at, error="timeout")

        read_receipts = notifications.transport_snapshot

        def ack_then_read(conn, cfg):
            # status() has read the count, but neither receipt has been selected.
            ack = health.ack(mulberry)
            assert ack["ok"]
            assert ack["alert"]["state"] == "acknowledged"
            return read_receipts(conn, cfg)

        # Only a caller that explicitly starts a transaction should retain
        # the earlier unread failure across the acknowledgment.
        before = health.status()
        with health._db() as pinned:
            pinned.execute("BEGIN")
            assert notifications.inbox_snapshot(pinned)["unread_count"] == before["unread_count"]
            with patch.object(notifications, "transport_snapshot", ack_then_read):
                during = health.status()
            assert read_receipts(pinned, CONFIG) == before["transports"]
            assert pinned.in_transaction
        after = health.status()

    desktop = before["transports"]["desktop"]
    assert (before["unread_count"], desktop["state"]) == (2, "failed")
    assert desktop["attempted_at"] == failed_at.isoformat()
    assert desktop["error"] == "timeout"
    assert desktop["accepted_at"] is None
    # The ordinary status reader counted both entries before the commit,
    # then selected receipts when only cedar was still unread.
    assert during["unread_count"] == 2
    assert during["transports"] == after["transports"]
    desktop = after["transports"]["desktop"]
    assert (after["unread_count"], desktop["state"]) == (1, "expired")
    assert desktop["attempted_at"] == MIDNIGHT.isoformat()
    assert desktop["error"] is None
    assert desktop["accepted_at"] is None


def _check_reused_reader(tmp_path, at, seed):
    submitted_at = MIDNIGHT + TICK
    root = tmp_path / "reuse"
    wal = seed % 2 == 1
    with patch.object(health, "health_dir", return_value=root), health._db() as writer:
        # A leaked read blocks commits in the default journal and hides them in WAL.
        if wal:
            writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("PRAGMA busy_timeout=0")
        cedar = _add(writer, "cedar", "wave", at, error="timeout")
        _add(writer, "mulberry", "wave", submitted_at, submitted=True)
        writer.commit()

        path = root / "health.sqlite3"
        with (
            closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as reader,
            health._db() as other,
        ):
            reader.row_factory = sqlite3.Row
            if wal:
                other.execute("BEGIN")
            before = notifications.inbox_snapshot(reader)
            assert before["unread_count"] == 2
            assert notifications.inbox_snapshot(other) == before

            now = (submitted_at + TICK).timestamp()
            if seed % 4 < 2:
                assert notifications.acknowledge(writer, cedar, now)["ok"]
            else:
                writer.execute("UPDATE health_alerts SET resolved_at=? WHERE id=?", (now, cedar))
            writer.commit()

            _check(reader, 1, "submitted", submitted_at, accepted_at=submitted_at)
            assert not reader.in_transaction
            if wal:
                # The caller's explicit transaction must still see the old failure.
                assert other.in_transaction
                _check(other, 2, "failed", MIDNIGHT, error="timeout")
                other.rollback()
            _check(other, 1, "submitted", submitted_at, accepted_at=submitted_at)
            assert not other.in_transaction


def _check_completion_before_receipts(tmp_path, at):
    deadline = at + TICK
    with (
        patch.object(health, "health_dir", return_value=tmp_path / "completion"),
        patch.object(health, "settings", return_value=CONFIG),
        patch.object(notifications.time, "time", return_value=at.timestamp()) as clock,
    ):
        with health._db() as writer:
            writer.execute("PRAGMA journal_mode=WAL")
            cedar = _add(writer, "cedar", "wave", at, lease=deadline)

        assert health.status()["transports"]["desktop"]["state"] == "attempting"
        read_receipts = notifications.transport_snapshot

        def complete_then_read(conn, cfg):
            # Commit the worker's acceptance before expiry, then resume the
            # status reader one microsecond past the original deadline.
            with health._db() as worker:
                completed = worker.execute(
                    """UPDATE health_alert_transports
                       SET accepted_at=?, claim_until=NULL, claim_token=NULL
                       WHERE alert_id=? AND name='desktop' AND claim_token='worker'""",
                    (at.timestamp(), cedar),
                )
                assert completed.rowcount == 1
            clock.return_value = (deadline + TICK).timestamp()
            return read_receipts(conn, cfg)

        with patch.object(notifications, "transport_snapshot", complete_then_read):
            during = health.status()
        assert during["unread_count"] == 1
        desktop = during["transports"]["desktop"]
        assert desktop["state"] == "submitted"
        assert desktop["attempted_at"] == desktop["accepted_at"] == MIDNIGHT.isoformat()
        assert during == health.status()


def _check_ack_in_default_journal(tmp_path, at):
    root = tmp_path / "default-journal"
    with (
        patch.object(health, "health_dir", return_value=root),
        patch.object(health, "settings", return_value=CONFIG),
    ):
        with health._db() as writer:
            cedar = _add(writer, "cedar", "wave", at)
            _add(writer, "mulberry", "wave", at, submitted=True)

        read_receipts = notifications.transport_snapshot

        def ack_then_read(conn, cfg):
            # A paused status read must not prevent the CLI from committing.
            ack = subprocess.run(
                [sys.executable, "-m", "kindex.supervisor_health", "ack", "--id", cedar, "--json"],
                env={**os.environ, "KIN_HEALTH_DIR": str(root)},
                capture_output=True, text=True, timeout=20,
            )
            assert ack.returncode == 0, ack.stderr or ack.stdout
            alert = json.loads(ack.stdout)["alert"]
            assert (alert["id"], alert["state"]) == (cedar, "acknowledged")
            return read_receipts(conn, cfg)

        with patch.object(notifications, "transport_snapshot", ack_then_read):
            during = health.status()
        assert during["unread_count"] == 2
        assert during["transports"]["desktop"]["state"] == "submitted"
        assert health.status()["unread_count"] == 1


@pytest.mark.parametrize("seed", range(10))
def test_unread_attempt_without_lease(inbox, seed, tmp_path):
    rng = Random(seed)
    offset = timezone(timedelta(minutes=rng.choice((-480, -210, 60, 330, 525))))
    same_instant = MIDNIGHT.astimezone(offset)
    cedar = _add(inbox, "cedar", "wave", same_instant)
    # Check standalone reads both outside and inside a caller's transaction.
    inbox.commit()
    _check(inbox, 1, "expired", MIDNIGHT)

    # The adjacent earlier submission is the control for the exact tie and later success.
    success = MIDNIGHT + (0, 1, -1)[seed % 3] * TICK
    _add(inbox, "mulberry", "wave", success, submitted=True)
    _check(inbox, 2, "expired", MIDNIGHT)

    # A second shared label gives both drawers independent, competing receipts.
    older = MIDNIGHT - timedelta(seconds=20)
    lease = _add(inbox, "cedar", "crest", older, lease=same_instant)
    _check(inbox, 3, "expired", MIDNIGHT)
    latest = MIDNIGHT + rng.randint(1, 1000) * TICK
    failed = _add(inbox, "mulberry", "crest", latest, error="timeout")
    _check(inbox, 4, "failed", latest, error="timeout")
    inbox.execute(
        "UPDATE health_alert_transports SET claim_until=? WHERE alert_id=?",
        ((MIDNIGHT + TICK).timestamp(), lease),
    )
    _check(inbox, 4, "attempting", older)

    # Once these attempts finish, only the original unread attempt has no outcome.
    inbox.execute(
        """UPDATE health_alert_transports SET claim_until=NULL, claim_token=NULL,
           error=NULL, accepted_at=attempted_at WHERE alert_id IN (?, ?)""",
        (lease, failed),
    )
    _check(inbox, 4, "expired", MIDNIGHT)
    if seed % 3 == 0:
        inbox.execute("UPDATE health_alerts SET acknowledged_at=? WHERE id=?",
                      (MIDNIGHT.timestamp(), cedar))
    elif seed % 3 == 1:
        inbox.execute("UPDATE health_alerts SET resolved_at=? WHERE id=?",
                      (MIDNIGHT.timestamp(), cedar))
    else:
        inbox.execute("DELETE FROM health_alerts WHERE id=?", (cedar,))
    _check(inbox, 3, "submitted", latest, accepted_at=latest)

    # A failed retry retains its earlier acceptance. Only the error gives it
    # priority over the other drawer's success one microsecond later.
    retry = latest - TICK
    inbox.execute(
        """UPDATE health_alert_transports SET attempted_at=?, error='timeout'
           WHERE alert_id=? AND name='desktop'""",
        (retry.timestamp(), lease),
    )
    _check(inbox, 3, "failed", retry, accepted_at=older, error="timeout")

    # An unread alert with a fresh desktop receipt has no attempt to report.
    inbox.execute(
        """UPDATE health_alert_transports SET attempted_at=NULL, accepted_at=NULL, error=NULL
           WHERE alert_id=?""",
        (lease,),
    )
    _check(inbox, 3, "submitted", latest, accepted_at=latest)

    if seed == 0:
        _check_completion_before_receipts(tmp_path, same_instant)
    if seed == 1:
        _check_ack_in_default_journal(tmp_path, same_instant)
    _check_ack_during_status(tmp_path, same_instant)
    _check_ack_before_receipts(tmp_path, same_instant)
    _check_reused_reader(tmp_path, same_instant, seed)
