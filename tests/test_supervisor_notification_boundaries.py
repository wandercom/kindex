"""Offline regression tests for the supervisor notification inbox."""

import sqlite3
import subprocess
from contextlib import closing
from unittest.mock import Mock

import pytest

from kindex import supervisor_notifications as notifications


START = 1_700_000_000
DAY = 86_400
ISSUE = {"id": "issue-1", "code": "missing_hooks", "consecutive_checks": 2}
CONFIG = {
    "enabled": True,
    "consecutive_checks": 2,
    "desktop_enabled": True,
    "desktop_command": "fake-desktop",
    "mail_enabled": False,
    "cooldown_seconds": 600,
}


@pytest.fixture
def inbox():
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.row_factory = sqlite3.Row
        notifications.ensure_schema(conn)
        notifications.reconcile(conn, [ISSUE], START, CONFIG, notify=False, mail_sender=None)
        alert, = notifications.inbox_snapshot(conn)["alerts"]
        yield conn, alert


@pytest.mark.parametrize(
    "exit_code, accepted, error",
    [(0, True, None), (1, False, "desktop_exit_1")],
)
def test_desktop_exit_status(inbox, monkeypatch, exit_code, accepted, error):
    _, alert = inbox
    run = Mock(return_value=subprocess.CompletedProcess([], exit_code))
    monkeypatch.setattr(notifications.subprocess, "run", run)

    result = notifications.submit_desktop(alert, CONFIG)

    run.assert_called_once()
    assert result["accepted"] is accepted
    assert result["error"] == error


def test_second_acknowledgment_preserves_first_timestamp(inbox):
    conn, alert = inbox
    for now in (START + 10, START + 20):
        assert notifications.acknowledge(conn, alert["id"], now)["ok"]
        row = conn.execute(
            "SELECT acknowledged_at, updated_at FROM health_alerts WHERE id = ?",
            (alert["id"],),
        ).fetchone()
        assert tuple(row) == (START + 10, now)


@pytest.mark.parametrize("retry_delay", [0, 90])
def test_desktop_retry_at_cooldown_expiry(inbox, monkeypatch, retry_delay):
    conn, alert = inbox
    desktop = Mock(return_value={"accepted": True, "error": None})
    monkeypatch.setattr(notifications, "submit_desktop", desktop)
    first_send = START + 60
    cooldown = CONFIG["cooldown_seconds"]

    def check(now):
        notifications.reconcile(conn, [ISSUE], now, CONFIG, notify=True, mail_sender=None)

    check(first_send)
    desktop.assert_called_once()
    retry = first_send + cooldown + retry_delay
    for accepted_at, next_send in ((first_send, retry), (retry, retry + cooldown)):
        desktop.reset_mock()
        check(accepted_at + cooldown - 1)
        desktop.assert_not_called()
        check(next_send)
        desktop.assert_called_once()
        assert desktop.call_args.args[0]["id"] == alert["id"]


@pytest.mark.parametrize("acknowledged", [False, True])
def test_resolved_alert_and_transports_retained_through_day_30(inbox, acknowledged):
    conn, alert = inbox
    resolved = START + DAY

    def sweep(now):
        notifications.reconcile(conn, [], now, CONFIG, notify=False, mail_sender=None)
        conn.commit()
        alerts = conn.execute(
            "SELECT resolved_at FROM health_alerts WHERE id = ?", (alert["id"],)
        )
        transports = conn.execute(
            "SELECT name FROM health_alert_transports WHERE alert_id = ?", (alert["id"],)
        )
        return [row[0] for row in alerts], {row[0] for row in transports}

    retained = ([resolved], {"desktop", "mail"})
    assert sweep(resolved) == retained
    if acknowledged:
        assert notifications.acknowledge(conn, alert["id"], resolved + DAY)["ok"]
    row = conn.execute(
        "SELECT resolved_at, updated_at FROM health_alerts WHERE id = ?", (alert["id"],)
    ).fetchone()
    assert tuple(row) == (resolved, resolved + DAY if acknowledged else resolved)
    assert sweep(resolved + 29.5 * DAY) == retained
    assert sweep(resolved + 30 * DAY) == retained
    assert sweep(resolved + 30 * DAY + 1) == ([], set())
