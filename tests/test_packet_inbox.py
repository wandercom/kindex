"""Bounded health inbox ordering with retained occurrence history."""

import random
import sqlite3
from contextlib import closing

import pytest

from kindex import supervisor_notifications as notifications


@pytest.fixture
def inbox():
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.row_factory = sqlite3.Row
        notifications.ensure_schema(conn)
        yield conn


def occurrence(scope, created, *, resolved=False, acknowledged=False):
    payload = notifications._projection({"code": "missing_use", "scope": {"session_id": scope}})
    end = created + 0.5
    return (f"{scope}-{created}", scope, created, end if resolved or acknowledged else created,
            end if acknowledged else None, end if resolved else None, payload)


INSERT = "INSERT INTO health_alerts VALUES (?, ?, ?, ?, ?, ?, ?)"


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("active,history", [("radish", "pea"), ("pea", "radish")])
def test_retained_history_boundary(inbox, seed, active, history):
    unread = occurrence(active, 1)
    inbox.execute(INSERT, unread)
    rows = [occurrence(history, i, resolved=True) for i in range(2, 1002)]
    initial = rows[:-1]
    random.Random(seed).shuffle(initial)
    inbox.executemany(INSERT, initial)

    for count in (999, 1000):
        if count == 1000:
            inbox.execute(INSERT, rows[-1])
        snapshot = notifications.inbox_snapshot(inbox)
        assert snapshot["unread_count"] == 1
        alerts = snapshot["alerts"]
        assert alerts[0]["state"] == "unread"
        assert alerts[0]["scope"]["session_id"] == active
        assert [a["id"] for a in alerts] == [
            unread[0], *(row[0] for row in reversed(rows[count - 999:count]))
        ]

    result = notifications.acknowledge(inbox, alerts[0]["id"], 1002)
    assert result["alert"]["id"] == unread[0]
    assert notifications.inbox_snapshot(inbox)["unread_count"] == 0


def test_newer_acknowledgments_cannot_displace_unread(inbox):
    inbox.execute(INSERT, occurrence("radish", 1))
    inbox.executemany(INSERT, (occurrence(f"pea-{i}", i, acknowledged=True)
                               for i in range(2, 1002)))
    snapshot = notifications.inbox_snapshot(inbox)
    assert snapshot["unread_count"] == 1
    assert [a["id"] for a in snapshot["alerts"]] == [
        "radish-1", *(f"pea-{i}-{i}" for i in range(1001, 2, -1))
    ]


def test_unread_count_includes_occurrences_beyond_limit(inbox):
    inbox.executemany(INSERT, (occurrence(f"radish-{i}", i) for i in range(1, 1002)))
    snapshot = notifications.inbox_snapshot(inbox)
    assert snapshot["unread_count"] == 1001
    assert [a["id"] for a in snapshot["alerts"]] == [
        f"radish-{i}-{i}" for i in range(1001, 1, -1)
    ]


def test_history_orders_acknowledged_and_resolved_together(inbox):
    inbox.executemany(INSERT, [
        occurrence("pea", 4, resolved=True),
        occurrence("bean", 3, acknowledged=True),
        occurrence("radish", 1),
        occurrence("carrot", 4, acknowledged=True),
        occurrence("apple", 3, resolved=True),
        occurrence("turnip", 2, resolved=True),
    ])
    snapshot = notifications.inbox_snapshot(inbox)
    assert snapshot["unread_count"] == 1
    assert [(a["id"], a["state"]) for a in snapshot["alerts"]] == [
        ("radish-1", "unread"),
        ("carrot-4", "acknowledged"),
        ("pea-4", "resolved"),
        ("apple-3", "resolved"),
        ("bean-3", "acknowledged"),
        ("turnip-2", "resolved"),
    ]


def test_acknowledgment_after_first_read_keeps_snapshot_consistent():
    uri = "file:inbox-ack?mode=memory&cache=shared"
    with closing(sqlite3.connect(uri, uri=True)) as writer, closing(
        sqlite3.connect(uri, uri=True)
    ) as reader:
        reader.row_factory = writer.row_factory = sqlite3.Row
        notifications.ensure_schema(writer)
        writer.execute(INSERT, occurrence("radish", 1))
        writer.executemany(INSERT, (occurrence("pea", i, resolved=True)
                                    for i in range(2, 1002)))
        writer.commit()

        class AckAfterFetch(sqlite3.Cursor):
            acknowledged = False

            def acknowledge_once(self):
                if self.acknowledged:
                    return
                assert notifications.acknowledge(writer, "radish-1", 1003)["ok"]
                writer.commit()
                self.acknowledged = True

            def fetchone(self):
                row = super().fetchone()
                self.acknowledge_once()
                return row

            def fetchall(self):
                rows = super().fetchall()
                self.acknowledge_once()
                return rows

        snapshot = notifications.inbox_snapshot(reader.cursor(factory=AckAfterFetch))
        assert snapshot["alerts"][0]["id"] == "radish-1"
        assert snapshot["alerts"][0]["state"] == "unread"
        assert snapshot["unread_count"] == 1
        assert notifications.inbox_snapshot(reader)["unread_count"] == 0


def test_empty_inbox(inbox):
    assert notifications.inbox_snapshot(inbox) == {"alerts": [], "unread_count": 0}
