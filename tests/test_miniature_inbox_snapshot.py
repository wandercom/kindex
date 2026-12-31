"""Read occurrence evidence and receipts across a deterministic SQLite commit."""

import random
import sqlite3
from contextlib import closing
from datetime import datetime, timezone

import pytest

from kindex import supervisor_notifications as notifications


T = 1_700_000_000


def payload(label, reviews):
    return notifications._projection({
        "code": "review_failures",
        "scope": {"session_id": label},
        "evidence": {"counts": {"review": reviews}},
    })


def iso(timestamp):
    return datetime.fromtimestamp(timestamp, timezone.utc).isoformat()


def check_version(snapshot, tied, reviews, timestamp):
    assert snapshot["unread_count"] == len(tied) + 1
    expected = ["loft-table", *sorted(tied), "loft-seat-old"]
    assert [a["id"] for a in snapshot["alerts"]] == expected[:1000]
    empty = {"attempted_at": None, "accepted_at": None, "error": None}
    assert snapshot["alerts"][0]["transports"] == {"desktop": empty, "mail": empty}
    if len(expected) <= 1000:
        old = snapshot["alerts"][-1]
        assert old["state"] == "resolved"
        assert old["transports"] == {
            "desktop": {"attempted_at": iso(T - 4), "accepted_at": iso(T - 3), "error": None},
            "mail": empty,
        }
    seat = next(a for a in snapshot["alerts"] if a["id"] == "loft-seat")
    assert seat["state"] == "unread"
    assert seat["transports"]["mail"]["accepted_at"] == iso(T - 1)
    assert (
        seat["evidence"]["counts"]["review"],
        seat["updated_at"],
        seat["transports"]["desktop"]["accepted_at"],
    ) == (reviews, iso(timestamp), iso(timestamp))


@pytest.mark.parametrize("seed", range(10))
def test_inbox_snapshot_during_receipt_change(tmp_path, seed):
    path = tmp_path / "inbox.sqlite"
    with (
        closing(sqlite3.connect(path, timeout=0)) as writer,
        closing(sqlite3.connect(path)) as reader,
        closing(sqlite3.connect(path)) as pinned,
    ):
        # WAL lets a caller hold its own read transaction across the writer's commit.
        writer.execute("PRAGMA journal_mode=WAL")
        reader.row_factory = pinned.row_factory = sqlite3.Row
        notifications.ensure_schema(writer)
        extra = 1000 if seed == 9 else seed
        tied = ["loft-seat", "loft-seat-pad", "loft-desk", *(f"seat-{i}" for i in range(extra))]
        rows = [(label, f"issue-{label}", T - 2, T, None, None, payload(label, 3)) for label in tied]
        rows.extend([
            ("loft-table", "issue-loft-table", T - 1, T, None, None, payload("loft-table", 2)),
            ("loft-seat-old", "issue-loft-seat", T - 4, T - 3, None, T - 3, payload("loft-seat", 1)),
        ])
        random.Random(seed).shuffle(rows)
        writer.executemany("INSERT INTO health_alerts VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
        writer.executemany(
            "INSERT INTO health_alert_transports (alert_id, name, attempted_at, accepted_at) "
            "VALUES (?, ?, ?, ?)",
            [("loft-seat", "desktop", T - 1, T), ("loft-seat", "mail", T - 2, T - 1),
             ("loft-seat-old", "desktop", T - 4, T - 3)],
        )
        writer.commit()

        class CommitAfterFetch(sqlite3.Cursor):
            committed = False

            def fetchall(self):
                result = super().fetchall()
                if not self.committed:
                    writer.execute(
                        "UPDATE health_alerts SET payload=?, updated_at=? WHERE id='loft-seat'",
                        (payload("loft-seat", 4), T + 1),
                    )
                    writer.execute(
                        "UPDATE health_alert_transports SET accepted_at=? "
                        "WHERE alert_id='loft-seat' AND name='desktop'", (T + 1,),
                    )
                    writer.commit()
                    self.committed = True
                return result

        pinned.execute("BEGIN")
        original = notifications.inbox_snapshot(pinned)
        with closing(reader.cursor(factory=CommitAfterFetch)) as cursor:
            overlapping = notifications.inbox_snapshot(cursor)
            assert cursor.committed
        assert not reader.in_transaction
        following = notifications.inbox_snapshot(reader)

        check_version(original, tied, 3, T)
        assert notifications.inbox_snapshot(pinned) == original
        assert pinned.in_transaction
        pinned.rollback()
        check_version(following, tied, 4, T + 1)
        check_version(overlapping, tied, 3, T)
        assert overlapping == original
