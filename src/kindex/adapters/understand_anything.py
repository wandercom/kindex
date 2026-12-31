"""Understand-Anything graph adapter."""

from __future__ import annotations

import json
import os
import re
from contextlib import nullcontext
from datetime import date, datetime, time, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .base import AdapterMeta, AdapterOption, IngestResult

if TYPE_CHECKING:
    from ..store import Store


class UnderstandAnythingAdapter:
    meta = AdapterMeta(
        name="understand-anything",
        description="Ingest .understand-anything/knowledge-graph.json code maps",
        options=[
            AdapterOption("directory", "Repository directory or knowledge-graph.json path", required=True),
        ],
    )

    def is_available(self) -> bool:
        return True

    def ingest(
        self,
        store: "Store",
        *,
        limit: int = 10000,
        since: str | None = None,
        verbose: bool = False,
        **kwargs: Any,
    ) -> IngestResult:
        directory = kwargs.get("directory")
        if not directory:
            return IngestResult(errors=["--directory is required"])

        from ..code_map import _resolve_ua_graph
        from ..project_store import content_indexing_refusal

        path = _resolve_ua_graph(directory)
        reason = content_indexing_refusal(store.config, source_paths=(Path(directory), path))
        if reason:
            return IngestResult(errors=[reason])

        cutoff = None
        if since is not None:
            try:
                cutoff = datetime.combine(date.fromisoformat(since), time.max, timezone.utc)
            except ValueError:
                return IngestResult(errors=[f"Invalid ISO date for --since: {since}"])

        try:
            if cutoff is None:
                graph = json.loads(path.read_text(encoding="utf-8"))
            else:
                # A rename keeps the open file's own mtime. Retry an in-place
                # rewrite so the fallback date belongs to the bytes we read.
                for _ in range(2):
                    with path.open(encoding="utf-8") as source:
                        before = os.fstat(source.fileno())
                        data = source.read()
                        after = os.fstat(source.fileno())
                    if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) == (
                        after.st_size, after.st_mtime_ns, after.st_ctime_ns
                    ):
                        break
                else:
                    return IngestResult(errors=[f"Graph changed while reading: {path}"])
                graph = json.loads(data)
                if _snapshot_time(graph, after.st_mtime_ns) <= cutoff:
                    return IngestResult(skipped=len((graph.get("nodes") or [])[:limit]))
        except (FileNotFoundError, NotADirectoryError):
            return IngestResult(errors=[f"Understand-Anything graph not found: {path}"])
        except json.JSONDecodeError as exc:
            return IngestResult(errors=[f"Invalid JSON in {path}: {exc}"])

        return _import_snapshot(store, graph, path, limit, verbose)


def _snapshot_time(graph: dict[str, Any], mtime_ns: int) -> datetime:
    """Prefer the analysis time because copying a graph can change its mtime."""
    from dateutil.parser import isoparser

    analyzed = (graph.get("project") or {}).get("analyzedAt")
    # The default parser treats any separator (even the sign of a bare
    # offset) as the start of a time. Accept ISO T/t and local wall times.
    analyzed = analyzed.strip().upper().replace(" ", "T") if isinstance(analyzed, str) else ""
    day, separator, _ = analyzed.partition("T")
    # A year, month or week alone would silently acquire its first day.
    if day and not re.fullmatch(r"\d{4}(?:-?W?\d{2})?", day):
        try:
            stamp = isoparser(sep="T").isoparse(analyzed)
            # Compare aware instants directly. Converting to a UTC calendar
            # date first can overflow for valid offsets at the year limits.
            if stamp.tzinfo is not None:
                return stamp
            # The exporter falls back to Store's local wall clock when no
            # git commit time is available. A date alone stays a UTC day.
            if separator:
                return stamp.astimezone()
            return stamp.replace(tzinfo=timezone.utc)
        except (ValueError, OverflowError, OSError):
            pass
    # Float timestamps can round the last nanosecond up to the next day.
    return datetime.fromtimestamp(mtime_ns // 1_000_000_000, timezone.utc)


def _import_snapshot(
    store: Store, graph: dict[str, Any], path: Path, limit: int, verbose: bool,
) -> IngestResult:
    """Apply the decoded snapshot without reopening or staging the source.

    Keep the projection aligned with code_map.ingest_understand_anything, which
    only accepts filesystem paths. An empty export needs no store connection.
    """
    from ..code_map import _ua_kindex_id

    result = IngestResult()
    ids = {}
    project = graph.get("project") or {}
    for item in (graph.get("nodes") or [])[:limit]:
        source_id = str(item.get("id") or "")
        if not source_id:
            result.skipped += 1
            continue
        node_id = _ua_kindex_id(source_id)
        ids[source_id] = node_id
        tags = ["code", "understand-anything"] + list(item.get("tags") or [])
        fields = dict(
            title=item.get("name") or item.get("filePath") or source_id,
            content=item.get("summary") or "",
            domains=sorted(set(tags)),
            extra={
                "source": "understand-anything",
                "source_id": source_id,
                "source_type": item.get("type", ""),
                "relative_path": item.get("filePath", ""),
                "complexity": item.get("complexity", 1),
                "project": project.get("name", ""),
                "language_notes": item.get("languageNotes", {}),
            },
            prov_source=str(path),
        )
        node_type = "artifact" if item.get("type") in ("file", "module") else "concept"
        if _create_if_missing(store, node_id, node_type, fields):
            result.created += 1
        else:
            _refresh_document(store, node_id, fields)
            result.updated += 1

    edges_created = 0
    for edge in graph.get("edges") or []:
        source = ids.get(str(edge.get("source") or ""))
        target = ids.get(str(edge.get("target") or ""))
        if not source or not target:
            continue
        kind = edge.get("type") or "related"
        if kind in ("imports", "depends_on"):
            relation = "depends_on"
        elif kind == "contains":
            relation = "context_of"
        else:
            relation = "relates_to"
        store.add_edge(
            source, target, edge_type=relation, weight=float(edge.get("weight", 0.5) or 0.5),
            provenance=f"understand-anything import: {kind}", bidirectional=False,
        )
        edges_created += 1

    if verbose:
        from ..privacy import redacting_print

        redacting_print(
            f"  Imported {result.created} created, {result.updated} updated, "
            f"{edges_created} edges from {path}"
        )
    return result


def _create_if_missing(
    store: Store, node_id: str, node_type: str, fields: dict[str, Any],
) -> bool:
    """Only call Store.add_node for an ID that is still free under the writer lock."""
    if store.peek_node(node_id) is not None:
        return False

    # add_node overwrites metadata on conflict. Hold the write reservation
    # from the final existence check until add_node commits the insert.
    conn = store.conn
    own_transaction = not conn.in_transaction
    with conn if own_transaction else nullcontext():
        if own_transaction:
            conn.execute("BEGIN IMMEDIATE")
            if store.peek_node(node_id) is not None:
                return False
        store.add_node(
            node_id=node_id,
            node_type=node_type,
            prov_activity="understand-anything-import",
            **fields,
        )
    return True


def _refresh_document(store: Store, node_id: str, fields: dict[str, Any]) -> None:
    """Commit content, source and merged metadata in a single row update."""
    connection = store.conn
    # Keep the normal importer's throttled access write. get_node can commit,
    # so defer it if the caller already has work in progress.
    reserved = connection.in_transaction
    if not reserved and store.get_node(node_id) is None:
        raise KeyError(f"No node with id '{node_id}'")
    update = _DocumentUpdate(store, node_id, fields["extra"])
    try:
        store._conn = update
        store.update_node(node_id, **(fields | {"extra": update.extra_parameter}))
    finally:
        store._conn = connection
    if reserved:
        store.get_node(node_id)


class _DocumentUpdate:
    """Combine Store's two independently committing writers for one document.

    update_node prepares and logs the full document update. atomic_extra_update
    owns the transaction, fresh metadata read, redaction and rollback. Substitute
    its merged extra into the prepared update so triggers see just one version.
    """

    def __init__(self, store: Store, node_id: str, extra: dict):
        self.store = store
        self.connection = store.conn
        self.node_id = node_id
        self.extra = extra
        # Identify the exact parameter without assuming the order of columns
        # in update_node. SQLite cannot accidentally bind this as stale JSON.
        self.extra_parameter = object()
        self.document = None
        self.savepoint = False

    def execute(self, sql: str, values=()):
        if self.extra_parameter in values:
            from ..store import RESERVED_EXTRA_KEYS

            def merge(current: dict) -> dict:
                # Expiry belongs to the old document. Locks and claims belong
                # to the node and must come from the serialized read.
                self.document = sql, list(values)
                return self.extra | {k: v for k, v in current.items() if k in RESERVED_EXTRA_KEYS}

            self.store.atomic_extra_update(self.node_id, merge)
            return

        if sql == "BEGIN IMMEDIATE" and self.connection.in_transaction:
            # A caller may already hold the writer. Isolate a failed
            # refresh without rolling back any of the caller's work.
            self.savepoint = True
            return self.connection.execute("SAVEPOINT ua_refresh")

        if self.document is not None:
            # atomic_extra_update writes its redacted JSON after the callback.
            if not sql.startswith("UPDATE nodes SET extra = ?") or values[-1] != self.node_id:
                raise RuntimeError("Unexpected document metadata write")
            statement, args = self.document
            args[args.index(self.extra_parameter)] = values[0]
            self.document = None
            return self.connection.execute(statement, args)
        return self.connection.execute(sql, values)

    def rollback(self) -> None:
        if self.savepoint and self.connection.in_transaction:
            self.connection.execute("ROLLBACK TO ua_refresh")
            self.connection.execute("RELEASE ua_refresh")
        else:
            self.connection.rollback()

    def __getattr__(self, name: str):
        return getattr(self.connection, name)


adapter = UnderstandAnythingAdapter()
