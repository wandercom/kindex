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
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Iterator
from uuid import uuid4

if TYPE_CHECKING:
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

# Only a contested read needs a generation in meta. Its value is the watched
# node ID until a binding write clears it. Concurrent readers share the two
# triggers, which the last reader removes.
_GENERATION_PREFIX = "_kindex.referent_check."
_GENERATION_PATTERN = _GENERATION_PREFIX + "[0-9a-f]" * 32
_BINDING_TRIGGERS = (
    ("kindex_referent_check_insert", "INSERT"),
    (
        "kindex_referent_check_update",
        "UPDATE OF id, referent, asserted_at, true_of, created_at, title, content, status",
    ),
)


def _release_generations(store: "Store", generations: list[str]) -> None:
    if not generations:
        return
    conn = store.conn
    conn.execute("BEGIN IMMEDIATE")
    with conn:
        conn.executemany("DELETE FROM meta WHERE key = ?", [(key,) for key in generations])
        if not conn.execute(
            "SELECT 1 FROM meta WHERE key GLOB ? LIMIT 1", (_GENERATION_PATTERN,)
        ).fetchone():
            for name, _ in _BINDING_TRIGGERS:
                conn.execute(f"DROP TRIGGER IF EXISTS main.{name}")


@contextmanager
def _observation(store: "Store", node_id: str, retry: bool) -> Iterator[Row | None]:
    """Use a binding-local generation if another writer interrupted the first read."""
    conn = store.conn
    if not retry or store.read_only:
        yield conn.execute(
            f"""SELECT nodes.*, data_version, total_changes() AS local_changes
                FROM nodes CROSS JOIN pragma_data_version
                WHERE id = ? AND {_ACTIVE}""",
            (node_id,),
        ).fetchone()
        return

    # A TEMP trigger would see only this connection. A committed insert
    # (including recreation) or binding update invalidates the generation
    # in the writer's transaction, even if every stored value is unchanged.
    generation = _GENERATION_PREFIX + uuid4().hex
    conn.execute("BEGIN IMMEDIATE")
    with conn:
        row = conn.execute(
            f"SELECT nodes.*, ? AS generation FROM nodes WHERE id = ? AND {_ACTIVE}",
            (generation, node_id),
        ).fetchone()
        if row is not None:
            conn.execute("INSERT INTO meta (key, value) VALUES (?, ?)", (generation, node_id))
            for name, event in _BINDING_TRIGGERS:
                conn.execute(f"""
                    CREATE TRIGGER IF NOT EXISTS main.{name} AFTER {event} ON nodes
                    BEGIN
                        UPDATE meta SET value = ''
                        WHERE key GLOB '{_GENERATION_PATTERN}' AND value = NEW.id;
                    END
                """)
    try:
        yield row
    finally:
        if row is not None:
            _release_generations(store, [generation])


def _binding_current(store: "Store", row: Row) -> bool:
    if "generation" in row.keys():
        return store.conn.execute(
            f"""SELECT 1 FROM nodes JOIN meta ON nodes.id = meta.value
                WHERE meta.key = ? AND nodes.id = ? AND {_ACTIVE}""",
            (row["generation"], row["id"]),
        ).fetchone() is not None
    # An upsert can commit before its best-effort log, and a delete/insert
    # can reuse even the rowid. Compare SQLite's view of writes by other
    # connections and by this connection against the observation's snapshot.
    return store.conn.execute(
        """SELECT 1 FROM pragma_data_version
           WHERE data_version = ? AND total_changes() = ?""",
        (row["data_version"], row["local_changes"]),
    ).fetchone() is not None


def _update_marker(store: "Store", row: Row, check: ReferentCheck) -> bool:
    """Apply a check to its original binding and return whether a marker cleared."""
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
        nonlocal cleared
        # atomic_extra_update holds the write lock here, never during file I/O.
        if not _binding_current(store, row):
            raise _BindingChanged
        if marker is None:
            cleared = extra.pop("referent_stale", None) is not None
        else:
            extra["referent_stale"] = marker

    try:
        store.atomic_extra_update(node_id, mutate)
    except KeyError as exc:
        # The node disappeared before the mutator acquired the write lock.
        raise _BindingChanged from exc
    if marker is not None:
        store._log("referent_stale", node_id, "", "", details=marker)
    elif cleared:
        store._log("referent_fresh", node_id, "", "",
                   details={"cleared": "referent_stale"})
    return cleared


def _sweep_node(
    store: "Store", node_id: str, base: Path | None
) -> tuple[dict, ReferentCheck, bool] | None:
    """Retry once, with one final attempt only for a contested marker write."""
    for attempt in range(3):
        with _observation(store, node_id, retry=attempt > 0) as row:
            if row is None:
                return None
            node = store._row_to_dict(row)
            check = check_node_referent(node, base)
            if check.status == "unhashable" or (
                check.status == "fresh" and not (node.get("extra") or {}).get("referent_stale")
            ):
                if _binding_current(store, row):
                    return node, check, False
                if attempt:
                    return None
                continue
            try:
                return node, check, _update_marker(store, row, check)
            except _BindingChanged:
                continue
    return None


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
    # A killed process cannot run its finally block. After a complete pass
    # retire only generations that predate this sweep. An overlapping reader
    # must discard a result if its generation is no longer present.
    previous = [] if store.read_only else [
        key for (key,) in store.conn.execute(
            "SELECT key FROM meta WHERE key GLOB ?", (_GENERATION_PATTERN,)
        )
    ]
    ids = store.conn.execute(
        f"SELECT id FROM nodes WHERE {_ACTIVE} ORDER BY id"
    ).fetchall()
    for (node_id,) in ids:
        result = _sweep_node(store, node_id, base)
        if result is None:
            continue
        node, check, cleared = result
        report["checked"] += 1
        entry = {
            "id": node["id"],
            "title": node.get("title", ""),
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
    _release_generations(store, previous)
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
