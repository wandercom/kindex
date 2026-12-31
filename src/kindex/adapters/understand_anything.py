"""Understand-Anything graph adapter."""

from __future__ import annotations

import json
import os
import re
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

        from ..code_map import _resolve_ua_graph, ingest_understand_anything
        from ..project_store import content_indexing_refusal

        if since is None:
            return ingest_understand_anything(
                store, Path(directory), limit=limit, verbose=verbose,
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
            del data
        except (FileNotFoundError, NotADirectoryError):
            return IngestResult(errors=[f"Understand-Anything graph not found: {path}"])
        except json.JSONDecodeError as exc:
            return IngestResult(errors=[f"Invalid JSON in {path}: {exc}"])

        if _snapshot_time(graph, after.st_mtime_ns) <= cutoff:
            nodes = graph.get("nodes") or []
            return IngestResult(skipped=len(nodes[:limit]))

        # Project exactly the bytes admitted above, even if the source path
        # is replaced between the cutoff check and the first store write.
        return ingest_understand_anything(
            store, path, limit=limit, verbose=verbose, snapshot=graph,
        )


def _snapshot_time(graph: dict[str, Any], mtime_ns: int) -> datetime:
    """Prefer the analysis time because copying a graph can change its mtime."""
    from dateutil.parser import isoparser

    analyzed = (graph.get("project") or {}).get("analyzedAt")
    # The exporter retains the separator from Store's local ISO time (T)
    # or SQLite's UTC datetime('now') default (space).
    analyzed = analyzed.strip().upper() if isinstance(analyzed, str) else ""
    day, separator, _ = analyzed.partition("T")
    if not separator:
        day, separator, _ = analyzed.partition(" ")
    # A year, month or week alone would silently acquire its first day.
    if day and not re.fullmatch(r"\d{4}(?:-?W?\d{2})?", day):
        try:
            # An explicit separator prevents a bare offset from being read as a time.
            stamp = isoparser(sep=separator or "T").isoparse(analyzed)
            # Compare aware instants directly. Converting to a UTC calendar
            # date first can overflow for valid offsets at the year limits.
            if stamp.tzinfo is not None:
                return stamp
            if separator == "T":
                return stamp.astimezone()
            return stamp.replace(tzinfo=timezone.utc)
        except (ValueError, OverflowError, OSError):
            pass
    # Float timestamps can round the last nanosecond up to the next day.
    return datetime.fromtimestamp(mtime_ns // 1_000_000_000, timezone.utc)


adapter = UnderstandAnythingAdapter()
