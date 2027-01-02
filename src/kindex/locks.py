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
import os
import sqlite3
from datetime import datetime, timedelta
from typing import TYPE_CHECKING

from .config import resolve_agent_id
from .store import LockHeldError, active_lock

if TYPE_CHECKING:
    from .config import Config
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


def _earlier_holder(raw: str) -> str | None:
    """Who holds the open lock that 0.57.0 or earlier wrote in an ``extra`` column,
    or None when there is none. Raises ValueError when that can't be told:
    ``active_lock`` takes a damaged lock for none."""
    extra = json.loads(raw)
    if not isinstance(extra, dict):
        raise ValueError("not a mapping")
    if "lock" not in extra:
        return None
    lock = extra["lock"]
    if not isinstance(lock, dict):
        raise ValueError("a lock that is not a mapping")
    # Before active_lock, which compares it, or takes the lock for an expired one.
    deadline = lock.get("expires_at_epoch", 0)
    if isinstance(deadline, bool) or not isinstance(deadline, (int, float)) or not abs(deadline) < float("inf"):
        raise ValueError("a lock without a deadline")
    if active_lock({"extra": extra}) is None:
        return None
    if not isinstance(lock.get("agent"), str) or not lock["agent"].strip():
        raise ValueError("a lock without a holder")
    return None if "expires_at_epoch" in lock else lock["agent"]


def unnamed_agent_notice(store: Store, config: Config) -> str | None:
    """What to run when this host's open locks are under a name that only the
    shell profile may have set, or None when nothing says so.

    Releases up to 0.57.0 loaded that profile before a hook or the plugin's MCP
    server. Their locks have no ``expires_at_epoch``. Later ones say nothing: an
    agent with a name of its own may be working beside this one. A lock that
    can't be read may be such an old one.
    """
    if os.environ.get("KIN_AGENT_ID") or config.agent_id:
        return None
    own = resolve_agent_id(config)
    host = own.rpartition("@")[2]
    unread = None
    try:
        rows = store.conn.execute(
            "SELECT extra FROM nodes WHERE status = 'active' AND (extra LIKE '%\"lock\"%'"
            " OR typeof(extra) = 'blob' OR (extra != '' AND NOT json_valid(extra)))").fetchall()
    except sqlite3.Error as error:
        rows, unread = [], error
    for row in rows:
        try:
            holder = _earlier_holder(row["extra"])
        except (ValueError, RecursionError) as error:
            unread = "not valid JSON" if isinstance(error, json.JSONDecodeError) else error
            continue
        if not holder or holder == own:
            continue
        if "@" in holder and holder.rpartition("@")[2] != host:
            continue  # another machine's
        return (f"an open lock here is held by {holder}, and nothing names this agent: run "
                f"`kin config --global set agent_id NAME` with {holder} if that is this agent, "
                f"or with {own}")
    if unread:
        return (f"can't read every lock in {store.db_path} ({unread}), and nothing names this agent: run "
                f"`kin config --global set agent_id NAME` with the name you used before, or with {own}")
    return None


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
