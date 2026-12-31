"""Understand-Anything graph adapter."""

from __future__ import annotations

import json
import os
import re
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

        from ..code_map import _resolve_ua_graph
        from ..project_store import content_indexing_refusal

        path = _resolve_ua_graph(directory)
        reason = content_indexing_refusal(store.config, source_paths=(Path(directory), path))
        if reason:
            return IngestResult(errors=[reason])

        cutoff = None
        if since is not None:
            try:
                cutoff = date.fromisoformat(since)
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

        if cutoff is not None and _snapshot_date(graph, after.st_mtime_ns) <= cutoff:
            return IngestResult(skipped=len((graph.get("nodes") or [])[:limit]))
        return _import_snapshot(store, graph, path, limit, verbose)


def _snapshot_date(graph: dict[str, Any], mtime_ns: int) -> date:
    """Prefer the analysis date because copying a graph can change its mtime."""
    analyzed = (graph.get("project") or {}).get("analyzedAt")
    if isinstance(analyzed, str):
        try:
            # Python 3.10 accepts only three or six fractional digits and
            # requires an explicit offset for UTC. Never round into tomorrow.
            analyzed = re.sub(
                r"(?<=\d\d:\d\d:\d\d)[.,]([0-9]+)",
                lambda match: "." + match[1][:6].ljust(6, "0"),
                analyzed,
                count=1,
            )
            if analyzed.endswith("Z"):
                analyzed = analyzed[:-1] + "+00:00"
            stamp = datetime.fromisoformat(analyzed)
            if stamp.tzinfo is not None:
                stamp = stamp.astimezone(timezone.utc)
            return stamp.date()
        except (ValueError, OverflowError):
            pass
    # Float timestamps can round the last nanosecond up to the next day.
    return datetime.fromtimestamp(mtime_ns // 1_000_000_000, timezone.utc).date()


def _import_snapshot(
    store: "Store", graph: dict[str, Any], graph_path: Path, limit: int, verbose: bool
) -> IngestResult:
    """Apply the checked graph without reopening a potentially replaced file.

    Keep the mapping aligned with code_map.ingest_understand_anything, which
    accepts only filesystem inputs.
    """
    from ..code_map import _ua_kindex_id

    nodes = graph.get("nodes") or []
    edges = graph.get("edges") or []
    project = graph.get("project") or {}

    created = updated = skipped = edges_created = 0
    id_map: dict[str, str] = {}

    for item in nodes[:limit]:
        source_id = str(item.get("id") or "")
        if not source_id:
            skipped += 1
            continue
        node_id = _ua_kindex_id(source_id)
        id_map[source_id] = node_id

        title = item.get("name") or item.get("filePath") or source_id
        content = item.get("summary") or ""
        tags = ["code", "understand-anything"] + list(item.get("tags") or [])
        extra = {
            "source": "understand-anything",
            "source_id": source_id,
            "source_type": item.get("type", ""),
            "relative_path": item.get("filePath", ""),
            "complexity": item.get("complexity", 1),
            "project": project.get("name", ""),
            "language_notes": item.get("languageNotes", {}),
        }
        node_type = "artifact" if item.get("type") in ("file", "module") else "concept"

        fields = dict(
            title=title,
            content=content,
            domains=sorted(set(tags)),
            extra=extra,
            prov_source=str(graph_path),
        )
        if store.get_node(node_id):
            store.update_node(node_id, **fields)
            updated += 1
        else:
            store.add_node(
                node_id=node_id,
                node_type=node_type,
                prov_activity="understand-anything-import",
                **fields,
            )
            created += 1

    for edge in edges:
        source = str(edge.get("source") or "")
        target = str(edge.get("target") or "")
        from_id = id_map.get(source)
        to_id = id_map.get(target)
        if not from_id or not to_id:
            continue
        edge_type = edge.get("type") or "related"
        if edge_type in ("imports", "depends_on", "calls"):
            kindex_type = "depends_on" if edge_type != "calls" else "relates_to"
        elif edge_type == "contains":
            kindex_type = "context_of"
        else:
            kindex_type = "relates_to"
        store.add_edge(
            from_id,
            to_id,
            edge_type=kindex_type,
            weight=float(edge.get("weight", 0.5) or 0.5),
            provenance=f"understand-anything import: {edge_type}",
            bidirectional=False,
        )
        edges_created += 1

    if verbose:
        from ..privacy import redacting_print

        redacting_print(
            f"  Imported {created} created, {updated} updated, {edges_created} edges from {graph_path}"
        )

    return IngestResult(created=created, updated=updated, skipped=skipped)


adapter = UnderstandAnythingAdapter()
