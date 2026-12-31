"""Understand-Anything graph adapter."""

from __future__ import annotations

import json
import os
import re
import sqlite3
from datetime import date, datetime, time, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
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
        from ..project_store import content_indexing_refusal

        if since is None:
            return ingest_understand_anything(
                _ImportStore(store), Path(directory), limit=limit, verbose=verbose,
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
            # Retry an in-place rewrite. A rename leaves the open descriptor
            # pointing at the original snapshot, including its own mtime.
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

        if _snapshot_time(graph, after.st_mtime_ns) <= cutoff:
            return IngestResult(skipped=len((graph.get("nodes") or [])[:limit]))

        # The shared importer accepts only paths and checks their indexing
        # policy. Stage the exact text we checked under the approved store
        # so an unrelated TMPDIR cannot veto the import.
        del graph
        writer = _ImportStore(store, path)
        # Let Store prepare the directory, including any legacy .kin upgrade,
        # only after the snapshot has passed the cutoff.
        _ = store.conn
        with TemporaryDirectory(dir=store.config.data_path, prefix=".ua-") as directory:
            snapshot = Path(directory) / "knowledge-graph.json"
            snapshot.write_text(data, encoding="utf-8", newline="")
            result = ingest_understand_anything(writer, snapshot, limit=limit)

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


class _DocumentExtra:
    """A SQLite parameter that reads reserved keys at statement binding time.

    Store.update_node writes the entire document and fires its search trigger.
    A separate atomic_extra_update would issue a second metadata write.
    """

    def __init__(self, store: Store, node_id: str, imported: dict):
        self.store = store
        self.node_id = node_id
        self.imported = imported

    def __conform__(self, protocol: type) -> str | None:
        if protocol is not sqlite3.PrepareProtocol:
            return None
        from ..privacy import redact
        from ..store import RESERVED_EXTRA_KEYS

        # Replace document metadata, dropping any old expiry that would
        # hide the new text. Only Store-owned keys like locks and claims stay.
        node = self.store.peek_node(self.node_id)
        if node is None:
            raise KeyError(f"No node with id '{self.node_id}'")
        current = node["extra"] if isinstance(node["extra"], dict) else {}
        reserved = {k: v for k, v in current.items() if k in RESERVED_EXTRA_KEYS}
        # A bound parameter must return a SQLite scalar. Redact the structured
        # data before serializing it so nested sensitive fields are protected.
        return json.dumps(redact(self.imported | reserved))


class _ImportStore:
    """Keep the original provenance and store-owned metadata during an import."""

    def __init__(self, store: Store, source: Path | None = None):
        self._store = store
        self._source = str(source) if source else None
        self.config = store.config
        self.get_node = store.get_node
        self.edges_created = 0

    def add_node(self, *, prov_source: str, **fields: Any) -> str:
        return self._store.add_node(prov_source=self._source or prov_source, **fields)

    def update_node(self, node_id: str, **fields: Any) -> None:
        if self._source is not None:
            fields["prov_source"] = self._source
        # Bind extra inside the same transaction as the document UPDATE, so
        # a lock acquired after the importer's lookup is included as well.
        fields["extra"] = _DocumentExtra(self._store, node_id, fields["extra"])
        conn = self._store.conn
        if conn.in_transaction:
            self._store.update_node(node_id, **fields)
            return
        with conn:
            conn.execute("BEGIN")
            try:
                self._store.update_node(node_id, **fields)
            except sqlite3.OperationalError as exc:
                # A writer can commit between binding extra and the UPDATE.
                # Retry a stale snapshot once, reserving the writer before
                # reading again. Python 3.10 exposes only the error text.
                if not conn.in_transaction or getattr(exc, "sqlite_errorname", str(exc)) not in (
                    "SQLITE_BUSY", "SQLITE_BUSY_SNAPSHOT", "database is locked",
                ):
                    raise
                conn.rollback()
                conn.execute("BEGIN IMMEDIATE")
                self._store.update_node(node_id, **fields)

    def add_edge(self, *args: Any, **kwargs: Any) -> None:
        self._store.add_edge(*args, **kwargs)
        self.edges_created += 1


adapter = UnderstandAnythingAdapter()
