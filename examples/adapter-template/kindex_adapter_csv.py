"""Example kindex adapter — ingest knowledge from a CSV file.

This is a minimal, working adapter that demonstrates the protocol.
Use it as a starting point for building custom adapters.

Install:
    pip install -e examples/adapter-template

Then:
    kin ingest csv --path data.csv
"""

from __future__ import annotations

import csv
import hashlib
from typing import TYPE_CHECKING, Any

from kindex.adapters.base import AdapterMeta, AdapterOption, IngestResult

if TYPE_CHECKING:
    from kindex.store import Store


def _slug(title: str) -> str:
    return title.lower().replace(" ", "-")


def _title_digest(title: str) -> str:
    return hashlib.sha256(title.encode()).hexdigest()


def _legacy_owner(
    store: Store, existing: dict, source: str, candidates: dict[str, str]
) -> str | None:
    """Resolve a truncated ID against the bounded input before importing any collision."""
    legacy_id = existing["id"]
    original = store.conn.execute(
        "SELECT target_title FROM activity_log WHERE target_id = ? "
        "AND action = 'add_node' ORDER BY id DESC LIMIT 1",
        (legacy_id,),
    ).fetchone()
    if original:
        return original[0]
    if existing["prov_activity"] != "csv-ingest" or existing["prov_source"] != source:
        return existing["title"]

    key = "_csv_legacy_title_sha256"
    digest = existing["extra"].get(key)
    if digest:
        return next((name for name in candidates if _title_digest(name) == digest), None)

    # edit_node retains aliases, but update_node can leave only the content.
    for name in [*existing["aka"], existing["title"]]:
        if name in candidates:
            return name
    matches = [name for name, content in candidates.items() if content == existing["content"]]
    if len(matches) == 1:
        return matches[0]

    # Both fields may have changed. Remember a sole replay candidate after
    # a complete rename so later additions cannot displace it by row order.
    if len(candidates) == 1 and f"csv-{_slug(existing['title'])[:40]}" != legacy_id:
        name = next(iter(candidates))

        def remember(extra):
            extra.setdefault(key, _title_digest(name))

        saved = store.atomic_extra_update(legacy_id, remember)
        if saved[key] == _title_digest(name):
            return name
    return None


def _import_id(
    store: Store, title: str, source: str, candidates: dict[str, str]
) -> str | None:
    """Return a free ID, or None for a previously imported title."""
    slug = _slug(title)
    legacy_id = f"csv-{slug[:40]}"
    full_id = f"{legacy_id}-{_title_digest(title)}"
    if store.peek_node(full_id):
        return None

    existing = store.peek_node(legacy_id)
    if existing and _legacy_owner(store, existing, source, candidates) == title:
        return None

    # At the truncation boundary another writer can independently see a
    # free slug. Always use the full-title digest there, even for row one.
    return full_id if existing or len(slug) >= 40 else legacy_id


class CSVAdapter:
    """Ingest knowledge nodes from a CSV file.

    Expected CSV columns: title, content, type (optional).
    Any extra columns are stored in the node's extra dict.
    """

    meta = AdapterMeta(
        name="csv",
        description="Ingest knowledge from a CSV file",
        options=[
            AdapterOption("path", "Path to CSV file", required=True),
        ],
    )

    def is_available(self) -> bool:
        """CSV adapter has no external dependencies."""
        return True

    def ingest(
        self,
        store: Store,
        *,
        limit: int = 50,
        since: str | None = None,
        verbose: bool = False,
        **kwargs: Any,
    ) -> IngestResult:
        path = kwargs.get("path")
        if not path:
            return IngestResult(errors=["--path required for csv adapter"])

        created = 0
        skipped = 0
        candidates: dict[str, dict[str, str]] = {}

        with open(path, newline="", encoding="utf-8") as f:
            # Check the range first so DictReader never parses a row past the limit.
            rows = list(zip(range(limit), csv.DictReader(f)))
            for i, row in rows:
                title = row.get("title", f"row-{i}")
                candidates.setdefault(_slug(title)[:40], {})[title] = row.get("content", "")

            for i, row in rows:
                title = row.get("title", f"row-{i}")
                content = row.get("content", "")
                node_type = row.get("type", "concept")

                node_id = _import_id(store, title, str(path), candidates[_slug(title)[:40]])
                if node_id is None:
                    skipped += 1
                    continue

                # Extra columns become metadata
                extra = {k: v for k, v in row.items()
                         if k not in ("title", "content", "type") and v}

                store.add_node(
                    node_id=node_id,
                    title=title,
                    content=content,
                    node_type=node_type,
                    prov_activity="csv-ingest",
                    prov_source=path,
                    extra=extra or None,
                )
                created += 1

                if verbose:
                    print(f"  {node_type}: {title}")

        return IngestResult(created=created, skipped=skipped)


# This is what the entry point loads
adapter = CSVAdapter()
