"""Advisory node locks for multi-agent collaboration.

A lock lives in nodes.extra['lock']. The local acquired_at and expires_at
strings remain available to older clients. New locks also record the expiry
as Unix seconds so readers in other time zones see the same deadline.
Expiry is lazy: ``store.active_lock`` treats an expired lock as absent, so a
stale lock never blocks anyone. ``cleanup_expired_locks`` (run from the daemon
cron pass) clears expired locks from storage. All mutations go through
``Store.atomic_extra_update`` so concurrent agents cannot lose updates.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from typing import TYPE_CHECKING

from .store import LockHeldError, active_lock

if TYPE_CHECKING:
    from .store import Store


def lock_node(store: Store, node_id: str, agent: str, ttl_minutes: int = 60,
              note: str = "", force: bool = False) -> dict:
    """Acquire (or refresh) an advisory lock on a node.

    The holding agent may re-lock to extend the TTL or update the note.
    A foreign active lock raises LockHeldError unless force. Returns the
    lock dict.
    """
    agent = (agent or "").strip()
    if not agent:
        raise ValueError("Agent is required to lock a node")
    acquired: dict = {}

    def _mutate(extra: dict) -> None:
        current = active_lock({"extra": extra})
        if current is not None and current.get("agent") != agent and not force:
            raise LockHeldError(
                f"Node {node_id} is locked by '{current.get('agent', 'unknown')}'"
                f" until {current.get('expires_at', '?')} — pass force to override"
            )
        acquired_at = datetime.now()
        duration = timedelta(minutes=ttl_minutes)
        deadline = acquired_at.timestamp() + duration.total_seconds()
        expires_at = acquired_at + duration
        if ttl_minutes > 0:
            # Guarantee the elapsed TTL without shortening the legacy local
            # deadline at fall-back. Compare instants, even in a repeated hour.
            deadline = max(deadline, expires_at.timestamp())
            expires_at = type(acquired_at).fromtimestamp(deadline)
        lock = {
            "agent": agent,
            "acquired_at": acquired_at.isoformat(timespec="seconds"),
            "expires_at": expires_at.isoformat(),
            "expires_at_epoch": deadline,
            "note": note,
        }
        extra["lock"] = lock
        acquired["lock"] = lock

    store.atomic_extra_update(node_id, _mutate)
    return acquired["lock"]


def unlock_node(store: Store, node_id: str, agent: str,
                force: bool = False) -> bool:
    """Release a node lock. Returns True if a lock was cleared.

    Expired locks may be cleared by anyone. An active lock held by another
    agent raises LockHeldError unless force.
    """
    agent = (agent or "").strip()
    cleared = {"done": False}

    def _mutate(extra: dict) -> None:
        lock = extra.get("lock")
        if not isinstance(lock, dict):
            return
        current = active_lock({"extra": extra})
        if current is not None and current.get("agent") != agent and not force:
            raise LockHeldError(
                f"Node {node_id} is locked by '{current.get('agent', 'unknown')}'"
                f" — pass force to override"
            )
        extra.pop("lock", None)
        cleared["done"] = True

    store.atomic_extra_update(node_id, _mutate)
    return cleared["done"]


def cleanup_expired_locks(store: Store) -> int:
    """Sweep expired locks off all active nodes. Returns the count cleared.

    Locks without an expires_at never expire and are left alone; active
    (unexpired) locks are kept. Each clear re-checks state inside the
    atomic update so a lock refreshed mid-sweep is not dropped.
    """
    rows = store.conn.execute(
        "SELECT id, extra FROM nodes "
        "WHERE status = 'active' AND extra LIKE '%\"lock\"%'"
    ).fetchall()
    count = 0
    for row in rows:
        try:
            extra = json.loads(row["extra"] or "{}")
        except (json.JSONDecodeError, TypeError):
            continue
        if not isinstance(extra, dict):
            continue
        lock = extra.get("lock")
        if not isinstance(lock, dict) or not lock.get("expires_at"):
            continue
        if active_lock({"extra": extra}) is not None:
            continue  # still held

        cleared = {"done": False}

        def _mutate(e: dict, _flag: dict = cleared) -> None:
            current = e.get("lock")
            if (isinstance(current, dict) and current.get("expires_at")
                    and active_lock({"extra": e}) is None):
                e.pop("lock", None)
                _flag["done"] = True

        node_id = row["id"]
        try:
            store.atomic_extra_update(node_id, _mutate)
        except KeyError as exc:
            # Only ignore the store's missing-node error for this candidate.
            if exc.args != (f"No node with id '{node_id}'",):
                raise
            continue
        if cleared["done"]:
            count += 1
    return count
