"""Regression tests for conversation listings, post expiry and agent summaries."""

from datetime import datetime, timedelta

import pytest

from kindex import coordination
from kindex.config import Config
from kindex.store import Store
from kindex.tasks import create_task


@pytest.fixture
def store(tmp_path):
    db = Store(Config(data_dir=str(tmp_path)))
    yield db
    db.close()


@pytest.fixture
def rooms(store):
    first = create_task(store, "Draft")
    second = create_task(store, "Review")
    ids = {}
    # Distinct timestamps keep newest-first order independent of generated IDs.
    for minute, (name, project, task) in enumerate([
        ("zinc", "north", first),
        ("amber", "north", second),
        ("maple", "south", first),
    ]):
        ids[name] = coordination.create_conversation(
            store, name, project_path=project, task_id=task, created_by="agent-a"
        )
        store.conn.execute(
            "UPDATE nodes SET updated_at = ? WHERE id = ?",
            (f"2026-01-01T12:0{minute}:00", ids[name]),
        )
        store.conn.commit()
    return ids, first


def test_project_filter(store, rooms):
    ids, _ = rooms
    rows = coordination.list_conversations(store, project_path="north")
    assert [row["id"] for row in rows] == [ids["amber"], ids["zinc"]]


def test_task_filter(store, rooms):
    ids, first = rooms
    rows = coordination.list_conversations(store, task_id=first)
    assert [row["id"] for row in rows] == [ids["maple"], ids["zinc"]]


def test_project_and_task_intersection(store, rooms):
    ids, first = rooms
    rows = coordination.list_conversations(store, project_path="north", task_id=first)
    assert [row["id"] for row in rows] == [ids["zinc"]]


def test_limits_apply_after_filtering(store, rooms):
    ids, _ = rooms
    # The newest room, maple, belongs to south. Both older rooms match.
    assert coordination.list_conversations(store, project_path="north", limit=0) == []
    rows = coordination.list_conversations(store, project_path="north", limit=1)
    assert [row["id"] for row in rows] == [ids["amber"]]


def test_post_override_sets_lifetime_for_future_posts(store, monkeypatch):
    now = datetime(2026, 1, 1, 12)
    monkeypatch.setattr(coordination, "_now_dt", lambda: now)
    room = coordination.create_conversation(store, "draft", ttl_minutes=10)

    now += timedelta(minutes=5)
    coordination.post_message(store, room, "agent-a", "Draft ready", ttl_minutes=30)
    extra = coordination.get_conversation(store, room)["extra"]
    assert extra["ttl_minutes"] == 30
    assert extra["expires_at"] == "2026-01-01T12:35:00"

    now += timedelta(minutes=15)
    coordination.post_message(store, room, "agent-a", "Review underway")
    extra = coordination.get_conversation(store, room)["extra"]
    assert extra["ttl_minutes"] == 30
    assert extra["expires_at"] == "2026-01-01T12:50:00"


def test_agent_summaries_are_alphabetical(store, rooms):
    summaries = coordination.active_collabs_for_agent(store, "agent-a")
    assert [summary["name"] for summary in summaries] == ["amber", "maple", "zinc"]
