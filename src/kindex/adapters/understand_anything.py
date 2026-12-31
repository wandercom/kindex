"""Understand-Anything graph adapter."""

from __future__ import annotations

import json
import os
import re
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


def _replacement_extra(current: dict, imported: dict) -> dict:
    """Replace document metadata, retaining only state owned by the store."""
    from ..store import RESERVED_EXTRA_KEYS

    # Carrying an old document's expiry forward would hide the new version
    # from search. Locks and other reserved state belong to the node itself.
    return imported | {key: value for key, value in current.items() if key in RESERVED_EXTRA_KEYS}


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
        if self._store.conn.in_transaction:
            # The caller's transaction already protects this read and write.
            # atomic_extra_update would try to start a second BEGIN IMMEDIATE.
            # Keep update_node's single statement and normal commit here.
            node = self._store.peek_node(node_id)
            if node is None:
                raise KeyError(f"No node with id '{node_id}'")
            if isinstance(node["extra"], dict):
                fields["extra"] = _replacement_extra(node["extra"], fields["extra"])
            self._store.update_node(node_id, **fields)
            return

        # Preserve the importer's field list for the changelog even though
        # extra is merged separately within the same transaction.
        field_names = list(fields)
        update = _DocumentUpdate(self._store, node_id, fields.pop("extra"))
        update.apply(**fields)
        self._store._log("update_node", node_id, details={"fields": field_names})

    def add_edge(self, *args: Any, **kwargs: Any) -> None:
        self._store.add_edge(*args, **kwargs)
        self.edges_created += 1


class _DocumentUpdate:
    """Run update_node's statement and the metadata merge in one transaction."""

    def __init__(self, store: Store, node_id: str, extra: dict):
        self.store = store
        self.connection = store.conn
        self.node_id = node_id
        self.extra = extra

    def apply(self, **fields: Any) -> None:
        # Use update_node for validation and redaction. The caller logs the
        # complete update once both the document and its metadata commit.
        try:
            self.store._conn = self
            self.store.update_node(self.node_id, _log_activity=False, **fields)
        finally:
            self.store._conn = self.connection

    def execute(self, statement: str, values: list) -> None:
        # Restore the connection before taking the writer lock. Merge into
        # fresh metadata so a lock or claim acquired after lookup survives.
        self.store._conn = self.connection

        def write(current: dict) -> dict:
            self.connection.execute(statement, values)
            return _replacement_extra(current, self.extra)

        self.store.atomic_extra_update(self.node_id, write)


adapter = UnderstandAnythingAdapter()
