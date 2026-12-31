"""Understand-Anything graph adapter."""

from __future__ import annotations

import json
import os
import re
from contextlib import ExitStack
from datetime import date, datetime, time, timezone
from pathlib import Path
from tempfile import TemporaryDirectory, gettempdir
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

        from ..code_map import _resolve_ua_graph, ingest_understand_anything
        from ..project_store import content_indexing_refusal, is_transient_workspace

        if since is None:
            with ExitStack() as stack:
                writer = _ImportStore(store, stack)
                return ingest_understand_anything(
                    writer, Path(directory), limit=limit, verbose=verbose,
                )

        path = _resolve_ua_graph(directory)
        reason = content_indexing_refusal(store.config, source_paths=(Path(directory), path))
        if reason:
            return IngestResult(errors=[reason])
        try:
            cutoff = datetime.combine(date.fromisoformat(since), time.max, timezone.utc)
        except ValueError:
            return IngestResult(errors=[f"Invalid ISO date for --since: {since}"])

        try:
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
        except (FileNotFoundError, NotADirectoryError):
            return IngestResult(errors=[f"Understand-Anything graph not found: {path}"])
        except json.JSONDecodeError as exc:
            return IngestResult(errors=[f"Invalid JSON in {path}: {exc}"])

        nodes = graph.get("nodes") or []
        if _snapshot_time(graph, after.st_mtime_ns) <= cutoff:
            return IngestResult(skipped=len(nodes[:limit]))

        # The shared importer accepts only paths. Give it the admitted text
        # in a private directory and remove it before the first node lookup.
        with ExitStack() as stack:
            writer = _ImportStore(store, stack, path)
            if nodes[:limit]:
                # An unrelated no-index marker on TMPDIR must not veto the
                # approved source. Keep any fallback inside approved storage.
                root = Path(gettempdir())
                if is_transient_workspace(root):
                    root = store.config.data_path
                    if not root.is_dir():
                        # Store owns initialization, including legacy .kin files.
                        _ = store.conn
                scratch = writer.scratch.enter_context(TemporaryDirectory(dir=root))
                snapshot = Path(scratch) / "knowledge-graph.json"
                snapshot.write_text(data, encoding="utf-8", newline="")
                del data, graph, nodes
                result = ingest_understand_anything(writer, snapshot, limit=limit)
            else:
                result = IngestResult()

        if verbose and not result.errors:
            from ..privacy import redacting_print

            redacting_print(
                f"  Imported {result.created} created, {result.updated} updated, "
                f"{writer.edges_created} edges from {path}"
            )
        return result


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


class _ImportStore:
    """Leave graph projection and counts to the shared path importer."""

    def __init__(self, store: Store, stack: ExitStack, source: Path | None = None):
        self.store = store
        self.config = store.config
        self.source = source
        self.edges_created = 0
        self.scratch = stack.enter_context(ExitStack())
        self.reservation = stack.enter_context(ExitStack())

    def get_node(self, node_id: str) -> dict | None:
        # The importer has already decoded the entire graph at this point.
        self.scratch.close()
        node = self.store.peek_node(node_id)
        if node is not None or self.store.conn.in_transaction:
            return node

        # add_node overwrites metadata on conflict. Recheck missing IDs
        # under the writer reservation and keep it until the insert.
        conn = self.reservation.enter_context(self.store.conn)
        conn.execute("BEGIN IMMEDIATE")
        node = self.store.peek_node(node_id)
        if node is not None:
            self.reservation.close()
        return node

    def add_node(self, **fields: Any) -> str:
        if self.source is not None:
            fields["prov_source"] = str(self.source)
        node_id = self.store.add_node(**fields)
        self.reservation.close()
        return node_id

    def update_node(self, node_id: str, **fields: Any) -> None:
        if self.source is not None:
            fields["prov_source"] = str(self.source)
        _refresh_document(self.store, node_id, fields)

    def add_edge(self, *args: Any, **kwargs: Any) -> None:
        self.store.add_edge(*args, **kwargs)
        self.edges_created += 1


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


def _replace_document_extra(imported: dict, current: dict) -> dict:
    """Replace old document fields (including expiry), retaining only Store-owned state."""
    from ..store import RESERVED_EXTRA_KEYS

    return imported | {key: value for key, value in current.items() if key in RESERVED_EXTRA_KEYS}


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
            def merge(current: dict) -> dict:
                self.document = sql, list(values)
                return _replace_document_extra(self.extra, current)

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
