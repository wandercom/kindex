"""Referent binding and staleness (R0 — PRD lineage-grounding, lead item).

A node may bind the external thing its claim describes: a ``referent``
(``{path|url, content_digest, digest_scope}``) plus two clocks —
``asserted_at`` (when the claim was made) and ``true_of`` (when the referent
was observed in the state the digest describes). Staleness then becomes a
computable divergence: re-hash the referent; a mismatch means the claim was
true of something that has since moved.

Invariants upheld here:
- Detection never deletes or rewrites node content. A stale finding is a
  recorded demotion marker (``extra["referent_stale"]``, a reserved key) plus
  a re-verification candidate in the sweep report — nothing else.
- The recorded digest is primary; a commit hash is a hint (``repo`` scope is
  recorded but never auto-checked in v1 — review outcome point 1).
- Only ``file``-scope referents with a resolvable path are re-hashable;
  ``url``/``repo`` scopes are recorded, surfaced, and skipped by the sweep.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from contextlib import ExitStack, closing
from dataclasses import dataclass
from itertools import count
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING
from uuid import uuid4

if TYPE_CHECKING:
    from collections.abc import Callable
    from sqlite3 import Row

    from .store import Store

DIGEST_SCOPES = ("file", "url", "repo")

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_COMMIT_RE = re.compile(r"^[0-9a-f]{7,64}$")

# Marker reasons recorded in extra["referent_stale"].
REASON_MISMATCH = "digest-mismatch"
REASON_MISSING = "referent-missing"


class ReferentError(ValueError):
    """A referent binding is malformed."""


def validate_referent(referent: dict) -> dict:
    """Validate and normalize a referent dict; return a clean copy.

    Exactly one of ``path`` | ``url``; ``digest_scope`` in DIGEST_SCOPES
    (default: ``url`` for URLs, ``file`` for paths); ``content_digest`` is
    lowercase sha256 hex for file/url scope, 7-64 hex for repo scope (a
    commit hint). Fail-closed: anything else raises ``ReferentError``.
    """
    if not isinstance(referent, dict):
        raise ReferentError("referent must be a dict")
    path = referent.get("path")
    url = referent.get("url")
    if bool(path) == bool(url):
        raise ReferentError("referent requires exactly one of 'path' or 'url'")
    scope = referent.get("digest_scope") or ("url" if url else "file")
    if scope not in DIGEST_SCOPES:
        raise ReferentError(
            f"digest_scope must be one of {DIGEST_SCOPES}, got {scope!r}"
        )
    digest = str(referent.get("content_digest") or "").lower()
    pattern = _COMMIT_RE if scope == "repo" else _SHA256_RE
    if not pattern.fullmatch(digest):
        kind = "7-64 hex (commit)" if scope == "repo" else "64-hex sha256"
        message = f"content_digest for scope '{scope}' must be {kind}"
        if digest.endswith("\n") and pattern.fullmatch(digest[:-1]):
            message += (
                ". Found a trailing newline. For legacy imports, verify the digest, "
                "remove only the final newline from content_digest in a copy of "
                "the export, then retry the import."
            )
        raise ReferentError(message)
    clean: dict = {"content_digest": digest, "digest_scope": scope}
    if path:
        clean["path"] = str(path)
    else:
        clean["url"] = str(url)
    return clean


def hash_file(path: Path) -> str:
    """sha256 hex of a file's bytes (streamed)."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class ReferentCheck:
    """Outcome of re-hashing one node's referent."""

    status: str  # fresh | stale | missing | unhashable
    expected_digest: str | None = None
    actual_digest: str | None = None


def _resolve_path(raw: str, base_dir: Path | None) -> Path:
    p = Path(raw)
    if p.is_absolute():
        return p
    return (base_dir or Path.cwd()) / p


def check_node_referent(node: dict, base_dir: Path | None = None) -> ReferentCheck:
    """Re-hash one node's referent against its recorded digest.

    Only file-scope path referents are re-hashable; everything else is
    ``unhashable`` (recorded, surfaced, never auto-judged in v1).
    """
    referent = node.get("referent")
    if isinstance(referent, str):
        try:
            referent = json.loads(referent)
        except (json.JSONDecodeError, TypeError):
            referent = None
    if not isinstance(referent, dict):
        return ReferentCheck("unhashable")
    expected = referent.get("content_digest")
    if referent.get("digest_scope") != "file" or not referent.get("path"):
        return ReferentCheck("unhashable", expected_digest=expected)
    target = _resolve_path(referent["path"], base_dir)
    try:
        if not target.is_file():
            return ReferentCheck("missing", expected_digest=expected)
        actual = hash_file(target)
    except OSError:
        return ReferentCheck("missing", expected_digest=expected)
    if actual == expected:
        return ReferentCheck("fresh", expected_digest=expected, actual_digest=actual)
    return ReferentCheck("stale", expected_digest=expected, actual_digest=actual)


class _BindingChanged(Exception):
    """Roll back a marker update based on a superseded binding."""


_ACTIVE = "referent IS NOT NULL AND status = 'active'"
_CLEAR_SETTLE_SECONDS = 0.1
_OBSERVATION = f"""
    SELECT nodes.*, nodes.rowid AS binding_rowid, data_version,
           total_changes() AS local_changes,
           (SELECT COALESCE(MAX(id), 0) FROM activity_log) AS last_activity
    FROM nodes CROSS JOIN pragma_data_version
    WHERE nodes.id = ? AND {_ACTIVE}
"""


def _snapshot_current(store: "Store", row: Row) -> bool:
    """Detect both other connections' commits and this connection's writes."""
    return store.conn.execute(
        """SELECT 1 FROM pragma_data_version
           WHERE data_version = ? AND total_changes() = ?""",
        (row["data_version"], row["local_changes"]),
    ).fetchone() is not None


# An upsert can reuse every column, including the rowid, and commit before
# its activity is logged. Only repeated contention on a marker write needs
# a per-binding generation. A TEMP trigger would miss other connections.
_WATCH_PREFIX = "_kindex.referent_watch."
_WATCH_PATTERN = _WATCH_PREFIX + "[0-9a-f]" * 32
_WATCH_EVENTS = (
    ("insert", "INSERT", "NEW.id"),
    ("update", "UPDATE OF id, referent", "OLD.id"),
    # Imports omit unchanged columns. A new claim or observation can keep
    # the same referent, even when the import restores the original clocks.
    ("claim", "UPDATE OF content, created_at, asserted_at, true_of", "OLD.id"),
    ("delete", "DELETE", "OLD.id"),
)


def _watch_lock(store: "Store", lifetime: ExitStack, *, recover: bool = False) -> bool:
    """Hold a shared lock for a reader, or an exclusive lock for recovery.

    SQLite releases locks on process exit. A separate rollback-journal
    database keeps these reads off the library's WAL.
    """
    # Use SQLite's opened filename so aliases agree. Keep existing locks
    # for short names and bound longer ones to the size of a hex digest.
    database = Path(store.conn.execute(
        "SELECT file FROM pragma_database_list WHERE name = 'main'"
    ).fetchone()[0])
    name = database.name
    if not name:
        return False
    encoded = name.encode()
    if len(encoded) > 64:
        name = hashlib.sha256(encoded).hexdigest()
    path = database.with_name(f".{name}.referent-watch.lock")
    try:
        guard = lifetime.enter_context(closing(sqlite3.connect(path, timeout=0)))
        if recover:
            guard.execute("BEGIN EXCLUSIVE")
        else:
            guard.execute("BEGIN")
            # A deferred transaction takes its shared lock on the first read.
            guard.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
    except (OSError, sqlite3.Error):
        # An open WAL may still be writable after a directory move or a
        # change in permissions. Only reclaim other readers' watches when
        # we can prove no reader holds the lock.
        return False
    return True


def _try_begin(conn: sqlite3.Connection) -> bool:
    """A busy writer must not prevent a read-only result or deferred cleanup."""
    try:
        conn.execute("BEGIN IMMEDIATE")
    except sqlite3.OperationalError as exc:
        # Python 3.10 does not expose sqlite_errorname.
        if (getattr(exc, "sqlite_errorname", None) == "SQLITE_BUSY"
                or str(exc) == "database is locked"):
            return False
        raise
    return True


def _delete_watches(conn: sqlite3.Connection, keys: list[str]) -> None:
    """Remove watches inside the caller's write transaction."""
    conn.executemany("DELETE FROM meta WHERE key = ?", [(key,) for key in keys])
    if not conn.execute(
        "SELECT 1 FROM meta WHERE key GLOB ? LIMIT 1", (_WATCH_PATTERN,)
    ).fetchone():
        for name, _, _ in _WATCH_EVENTS:
            conn.execute(f"DROP TRIGGER IF EXISTS main.kindex_referent_watch_{name}")


def _release_watches(store: "Store", keys: list[str], *, recover: bool = False) -> None:
    """Release our own watches, or reclaim abandoned ones if no reader is live."""
    if not keys or store.read_only or store.conn.in_transaction:
        return
    if not _try_begin(store.conn):
        return
    with store.conn as conn, ExitStack() as lifetime:
        # Registration also takes the library write lock first. No new
        # watch can appear between this liveness check and the deletion.
        if recover and not _watch_lock(store, lifetime, recover=True):
            return
        _delete_watches(conn, keys)


def _watch_binding(
    store: "Store", node_id: str, keys: list[str], lifetime: ExitStack
) -> str | None:
    """Issue a one-use generation revoked in the binding writer's transaction."""
    # Empty text is the revoked state even on legacy NOT NULL meta tables.
    if not node_id or store.read_only or not _try_begin(store.conn):
        return None
    with store.conn as conn:
        # A missing lock needn't prevent registration. If another sweep
        # reclaimed an unprotected key, retry the lock for its replacement.
        if not keys or conn.execute(
            "SELECT 1 FROM meta WHERE key = ?", (keys[-1],)
        ).fetchone() is None:
            _watch_lock(store, lifetime)
        if not keys:
            lifetime.callback(_release_watches, store, keys)
        key = _WATCH_PREFIX + uuid4().hex
        conn.execute("INSERT INTO meta (key, value) VALUES (?, ?)", (key, node_id))
        for name, event, target in _WATCH_EVENTS:
            conn.execute(f"""
                CREATE TRIGGER IF NOT EXISTS main.kindex_referent_watch_{name}
                AFTER {event} ON nodes BEGIN
                    UPDATE meta SET value = ''
                    WHERE key GLOB '{_WATCH_PATTERN}' AND value = {target};
                END
            """)
    keys.append(key)
    return key


def _watched_binding(store: "Store", key: str | None, node_id: str) -> Row | None:
    """Read the active row and its generation in the same SQLite snapshot."""
    if key is None:
        return None
    return store.conn.execute(
        _OBSERVATION + " AND EXISTS (SELECT 1 FROM meta WHERE key = ? AND value = nodes.id)",
        (node_id, key),
    ).fetchone()


def _same_binding(store: "Store", row: Row) -> Row | None:
    """Refresh a snapshot across edits that leave the active binding intact."""
    # A replacement import can correct populated dates without changing the
    # file or digest. Its log entry commits with the update. Otherwise keep
    # checking the dates: an upsert can commit before its activity is logged.
    return store.conn.execute(
        _OBSERVATION + """
        AND nodes.rowid = ? AND referent = ?
        AND (
            (created_at, asserted_at, true_of) IS (?, ?, ?)
            OR EXISTS (
                SELECT 1 FROM activity_log WHERE id > ? AND target_id = nodes.id
                AND action = 'import_node'
            )
        )
        AND NOT EXISTS (
            SELECT 1 FROM activity_log WHERE id > ? AND target_id = nodes.id
            AND action IN ('bind_referent', 'add_node', 'delete_node')
        )""",
        (row["id"], row["binding_rowid"], row["referent"], row["created_at"],
         row["asserted_at"], row["true_of"], row["last_activity"], row["last_activity"]),
    ).fetchone()


def _stale_marker(node: dict) -> object:
    extra = node.get("extra")
    return extra.get("referent_stale") if isinstance(extra, dict) else None


def _same_finding(marker: object, check: ReferentCheck) -> bool:
    """A retry can confirm another sweep's finding without writing it again."""
    if not isinstance(marker, dict) or check.status not in ("stale", "missing"):
        return False
    reason = REASON_MISSING if check.status == "missing" else REASON_MISMATCH
    return (
        marker.get("reason") == reason
        and marker.get("expected_digest") == check.expected_digest
        and marker.get("actual_digest") == check.actual_digest
        and bool(marker.get("detected_at"))
    )


def _marker_conflict(
    store: "Store", row: Row, current: Row, marker: object, check: ReferentCheck
) -> bool:
    """An overlapping sweep or import can change trust without rebinding."""
    latest = marker
    if current["extra"] != row["extra"]:
        latest = _stale_marker(store._row_to_dict(current))
    if _same_finding(latest, check):
        return False
    if latest != marker:
        return True
    # Two sweeps within one second can record identical markers. A newer
    # observation still invalidates a pending clear, even in that case.
    if not marker or current["last_activity"] == row["last_activity"]:
        return False
    return store.conn.execute(
        """SELECT 1 FROM activity_log WHERE id > ? AND target_id = ?
           AND action = 'referent_stale' LIMIT 1""",
        (row["last_activity"], row["id"]),
    ).fetchone() is not None


def _file_version(node: dict, base: Path | None) -> tuple[int, ...] | None:
    """Detect replacements and in-place edits across a check or marker write."""
    binding = node.get("referent")
    if not isinstance(binding, dict) or binding.get("digest_scope") != "file":
        return None
    if not binding.get("path"):
        return None
    try:
        info = _resolve_path(binding["path"], base).stat()
    except (OSError, ValueError):
        # As with Path.is_file(), a path the OS cannot encode has no stat.
        return None
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _update_marker(
    store: "Store",
    row: Row,
    check: ReferentCheck,
    validate: Callable[[Row], Row | None],
    watches: list[str],
) -> tuple[Row, bool]:
    """Apply a check to its original binding and return the row and clear flag."""
    from .store import _utc_now

    node_id = row["id"]
    marker = None
    if check.status != "fresh":
        marker = {
            "reason": REASON_MISSING if check.status == "missing" else REASON_MISMATCH,
            "expected_digest": check.expected_digest,
            "actual_digest": check.actual_digest,
            "detected_at": _utc_now(),
        }
    cleared = False

    def mutate(extra: dict) -> None:
        nonlocal cleared, row
        # Check again under the write lock in case a commit landed between
        # validation and atomic_extra_update. Never hash under the lock.
        current = validate(row)
        if current is None:
            raise _BindingChanged
        row = current
        if marker is None:
            cleared = extra.pop("referent_stale", None) is not None
        else:
            extra["referent_stale"] = marker
        # Release the validated watches before another writer can take the
        # lock. A rollback restores them for the normal exit cleanup.
        if watches:
            _delete_watches(store.conn, watches)

    try:
        store.atomic_extra_update(node_id, mutate)
    except KeyError as exc:
        # The node disappeared before the mutator acquired the write lock.
        raise _BindingChanged from exc
    watches.clear()
    if marker is not None:
        store._log("referent_stale", node_id, "", "", details=marker)
    elif cleared:
        store._log("referent_fresh", node_id, "", "",
                   details={"cleared": "referent_stale"})
    # atomic_extra_update committed the marker. A failed best-effort INSERT
    # can leave just the log's implicit transaction open on this connection.
    if store.conn.in_transaction:
        store.conn.rollback()
    return row, cleared


def _sweep_node(
    store: "Store", node_id: str, base: Path | None, lifetime: ExitStack
) -> tuple[Row, ReferentCheck, bool] | None:
    """Retry interrupted reads and marker writes without blocking later nodes."""
    # After the initial attempts, retry only a contested generation or
    # a file that changed during inspection, within the limits below.
    binding_attempts = 3
    watches: list[str] = []
    watch_next = False
    generation: str | None = None
    pending: Row | None = None
    settle_by: float | None = None
    for attempt in count():
        if attempt < binding_attempts or watch_next:
            if watch_next:
                generation = _watch_binding(store, node_id, watches, lifetime)
                watch_next = False
            row = store.conn.execute(_OBSERVATION, (node_id,)).fetchone()
        elif pending is not None:
            row = _same_binding(store, pending)
        else:
            return None
        pending = None
        if row is None:
            return None
        node = store._row_to_dict(row)
        marker = _stale_marker(node)
        before = _file_version(node, base) if attempt or marker else None
        check = check_node_referent(node, base)
        clearing = check.status == "fresh" and bool(marker)
        demoting = check.status in ("stale", "missing")
        needs_marker = demoting or clearing

        # A touch and a same-size rewrite look alike to stat(). If a clear
        # keeps racing the file, allow a short window for a stable re-read
        # without letting a continuous writer hold up the rest of the sweep.
        final_attempt = attempt >= binding_attempts + 1
        if final_attempt and clearing:
            now = monotonic()
            if settle_by is None:
                settle_by = now + _CLEAR_SETTLE_SECONDS
            final_attempt = now >= settle_by

        def validate(observed: Row) -> Row | None:
            nonlocal pending, watch_next
            current = observed
            if not _snapshot_current(store, observed):
                if not attempt:
                    return None
                if needs_marker or generation is not None:
                    # The upsert and its log commit separately. Only the
                    # generation distinguishes a replacement from a late log.
                    current = _watched_binding(store, generation, node_id)
                    watch_next = current is None and not final_attempt
                else:
                    current = _same_binding(store, observed)
                if current is None:
                    return None
            elif not clearing:
                return observed

            conflict = _marker_conflict(store, observed, current, marker, check)
            # A growing file can yield a different digest on every read.
            # Keep the latest observation unless it would restore trust or
            # replace a concurrent finding.
            if final_attempt and not clearing and not conflict:
                return current
            # Another workspace can keep reporting different bytes for the
            # same relative path. After retries, a stable local observation
            # can still demote the watched binding. Never clear on conflict.
            if not conflict or (final_attempt and demoting):
                after = _file_version(node, base)
                if before == after and (before is not None or not clearing):
                    return current
            if not final_attempt:
                pending = current
            return None

        current = validate(row)
        if current is None:
            if attempt and not needs_marker and pending is None and not watch_next:
                return None
            continue
        # A concurrent sweep may have recorded or cleared the finding.
        if current["extra"] != row["extra"]:
            marker = _stale_marker(store._row_to_dict(current))
        if not needs_marker or (attempt and _same_finding(marker, check)):
            return current, check, False
        try:
            row, cleared = _update_marker(store, current, check, validate, watches)
            return row, check, cleared
        except _BindingChanged:
            continue


def stale_sweep(store: "Store", base_dir: Path | str | None = None) -> dict:
    """Re-hash every active node's referent; record/clear demotion markers.

    A ``stale`` or ``missing`` referent records ``extra["referent_stale"]``
    (demoting the node from trusted recall — trust.py reads the marker); a
    ``fresh`` re-hash clears any existing marker. Content is never touched.
    The stale/missing lists are the re-verification candidates.
    """
    base = Path(base_dir) if base_dir is not None else None
    report: dict = {
        "checked": 0, "fresh": 0, "unhashable": 0,
        "stale": [], "missing": [], "cleared": [],
    }
    ids = store.conn.execute(
        f"SELECT id FROM nodes WHERE {_ACTIVE} ORDER BY id"
    ).fetchall()
    for (node_id,) in ids:
        with ExitStack() as lifetime:
            result = _sweep_node(store, node_id, base, lifetime)
        if result is None:
            continue
        node, check, cleared = result
        report["checked"] += 1
        entry = {
            "id": node["id"],
            "title": node["title"],
            "expected_digest": check.expected_digest,
            "actual_digest": check.actual_digest,
        }
        if check.status == "fresh":
            report["fresh"] += 1
            if cleared:
                report["cleared"].append(entry)
        elif check.status == "unhashable":
            report["unhashable"] += 1
        else:
            report[check.status].append(entry)
    remaining = [] if store.read_only else [
        key for (key,) in store.conn.execute(
            "SELECT key FROM meta WHERE key GLOB ?", (_WATCH_PATTERN,)
        )
    ]
    _release_watches(store, remaining, recover=True)
    return report


def rebind(store: "Store", node_id: str, base_dir: Path | str | None = None) -> dict:
    """Re-hash a node's current file referent and rebind to the new state.

    The deliberate re-verification act: ``true_of`` moves to now,
    ``asserted_at`` stays (the claim is not re-dated), the stale marker
    clears. Raises on missing node/referent or unreadable file.
    """
    node = store.get_node(node_id)
    if node is None:
        raise ValueError(f"Node not found: {node_id}")
    referent = node.get("referent")
    if not isinstance(referent, dict):
        raise ReferentError(f"Node {node_id} has no referent to rebind")
    if referent.get("digest_scope") != "file" or not referent.get("path"):
        raise ReferentError(
            "only file-scope path referents can be re-hashed; "
            "use Store.bind_referent with an explicit digest instead"
        )
    base = Path(base_dir) if base_dir is not None else None
    target = _resolve_path(referent["path"], base)
    new_digest = hash_file(target)  # OSError propagates: no digest, no rebind
    updated = dict(referent, content_digest=new_digest)
    return store.bind_referent(node_id, updated)
