"""Understand-Anything graph adapter."""

from __future__ import annotations

import json
from datetime import date, datetime, timezone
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

        if since:
            from ..project_store import content_indexing_refusal

            path = _resolve_ua_graph(directory)
            reason = content_indexing_refusal(store.config, source_paths=(Path(directory), path))
            if reason:
                return IngestResult(errors=[reason])
            try:
                cutoff = date.fromisoformat(since)
            except ValueError:
                return IngestResult(errors=[f"Invalid ISO date for --since: {since}"])

            try:
                graph = json.loads(path.read_text(encoding="utf-8"))
            except FileNotFoundError:
                return IngestResult(errors=[f"Understand-Anything graph not found: {path}"])
            except json.JSONDecodeError as exc:
                return IngestResult(errors=[f"Invalid JSON in {path}: {exc}"])

            # Copying an old graph can give it a newer modification time.
            analyzed = (graph.get("project") or {}).get("analyzedAt")
            try:
                snapshot_date = date.fromisoformat(str(analyzed)[:10])
            except ValueError:
                snapshot_date = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).date()
            if snapshot_date <= cutoff:
                return IngestResult(skipped=len((graph.get("nodes") or [])[:limit]))
            del graph

        return ingest_understand_anything(
            store,
            Path(directory),
            limit=limit,
            verbose=verbose,
        )


adapter = UnderstandAnythingAdapter()
