"""Understand-Anything graph adapter."""

from __future__ import annotations

import json
import os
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

        # The shared importer accepts only paths. Give it the exact text we
        # checked in a private directory, never a second read of the source.
        del graph
        writer = _ImportStore(store, path)
        with TemporaryDirectory() as directory:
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
    from dateutil.parser import isoparse

    analyzed = (graph.get("project") or {}).get("analyzedAt")
    analyzed = analyzed.strip() if isinstance(analyzed, str) else ""
    # isoparse also accepts a bare year or year-month, which lacks a day.
    if len(analyzed) >= 8:
        try:
            stamp = isoparse(analyzed)
            # Compare aware instants directly. Converting to a UTC calendar
            # date first can overflow for valid offsets at the year limits.
            if stamp.tzinfo is not None:
                return stamp
            # The exporter falls back to Store's local wall clock when no
            # git commit time is available. A date alone stays a UTC day.
            if "T" in analyzed.upper() or " " in analyzed:
                return stamp.astimezone()
            return stamp.replace(tzinfo=timezone.utc)
        except (ValueError, OverflowError, OSError):
            pass
    # Float timestamps can round the last nanosecond up to the next day.
    return datetime.fromtimestamp(mtime_ns // 1_000_000_000, timezone.utc)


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

    def update_node(self, node_id: str, *, prov_source: str, extra: dict, **fields: Any) -> None:
        self._store.update_node(node_id, prov_source=self._source or prov_source, **fields)
        # A lock or claim may have changed since the importer looked up the node.
        self._store.atomic_extra_update(node_id, lambda current: current.update(extra))

    def add_edge(self, *args: Any, **kwargs: Any) -> None:
        self._store.add_edge(*args, **kwargs)
        self.edges_created += 1


adapter = UnderstandAnythingAdapter()
