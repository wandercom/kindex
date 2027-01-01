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
import json
import sqlite3
from collections.abc import Callable
from contextlib import closing, nullcontext
from functools import cache
from hashlib import sha256
from typing import TYPE_CHECKING, Any

from kindex.adapters.base import AdapterMeta, AdapterOption, IngestResult
from kindex.privacy import REDACTED, redact_text, redacting_print as print

if TYPE_CHECKING:
    from kindex.store import Store


LegacyTitle = Callable[[str, str, str | None], str]


def _legacy_resolver(store: Store) -> LegacyTitle:
    """Recover one original spelling per pre-digest CSV node."""
    @cache
    def additions() -> dict[str, str]:
        # Read once per import, only if a legacy row needs resolving.
        return dict(store.conn.execute(
            "SELECT target_id, target_title FROM activity_log "
            "WHERE action = 'add_node' AND target_id GLOB 'csv-*' ORDER BY id"
        ))

    def resolve(node_id: str, title: str, aliases: str | None) -> str:
        original = additions().get(node_id)
        if original is not None:
            return original
        # Activity can expire. CSV imports started with no aliases and
        # edit_node appends prior titles in rename order.
        for alias in json.loads(aliases or "[]"):
            if isinstance(alias, str):
                slug = "csv-" + alias.lower().replace(" ", "-")[:40]
                if node_id == slug or node_id.rpartition("-")[0] == slug:
                    return alias
        return title

    return resolve


def _archived_titles(
    store: Store, previous: set[tuple[str, str]], legacy_title: LegacyTitle
) -> dict[str, tuple[str, str]]:
    """Keep IDs available for restoration from current and rotated archives."""
    titles = {}
    for path in (store.config.data_path / "archive").glob("*.db"):
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            # Graph backups can share the directory. Only skip databases
            # with no archive tables, so incomplete archives still fail loudly.
            if not db.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' "
                "AND name IN ('archived_nodes', 'archived_edges')"
            ).fetchone():
                continue
            # Older archives only contain summary columns.
            columns = {row[1] for row in db.execute("PRAGMA table_info(archived_nodes)")}
            payload = "node_row" if "node_row" in columns else "NULL"
            for node_id, title, why, activity, raw in db.execute(
                f"SELECT id, title, prov_why, prov_activity, {payload} "
                "FROM archived_nodes WHERE id GLOB 'csv-*'"
            ):
                if not why and activity == "csv-ingest":
                    aliases = json.loads(raw or "{}").get("aka")
                    title = legacy_title(node_id, title, aliases)
                    base, _, suffix = node_id.rpartition("-")
                    if suffix.isdigit():
                        previous.add((base, title))
                titles[node_id] = (title, why)
    return titles


def _matches_title(name: str, why: str, display: str, fallback: str) -> bool:
    """Only legacy rows without a CSV digest need a display-title comparison."""
    if why and why.startswith("csv-sha256-"):
        return why == fallback
    return name == display


def _import_id(
    store: Store, title: str, fallback: str,
    archived: dict[str, tuple[str, str]], previous: set[tuple[str, str]],
    legacy_title: LegacyTitle,
) -> str | None:
    """Resolve an exact title in the current transaction."""
    base = f"csv-{title.lower().replace(' ', '-')[:40]}"
    display = redact_text(title)
    if (base, display) in previous:
        return None
    rows = {
        node_id: (name, why, aliases, activity)
        for node_id, name, why, aliases, activity in store.conn.execute(
            "SELECT id, title, prov_why, aka, prov_activity FROM nodes WHERE id IN (?, ?)",
            (base, fallback),
        )
    }
    if fallback in rows or fallback in archived:
        return None
    # Slug owners keep the original title digest in provenance across edits.
    if base in rows:
        name, why, aliases, activity = rows[base]
        if not why and activity == "csv-ingest":
            name = legacy_title(base, name, aliases)
        if _matches_title(name, why, display, fallback):
            return None
    if base in archived:
        name, why = archived[base]
        if _matches_title(name, why, display, fallback):
            return None
    # Keep literal markers off the legacy slug too, so a later redacted
    # input with the same display title can still get its own digest.
    if display != title or REDACTED in title or redact_text(base) != base:
        return fallback
    if base in rows or base in archived:
        return fallback
    return base


def _default_if_blank(value: str | None, default: str) -> str:
    return default if not value or value.isspace() else value


class CSVAdapter:
    """Ingest knowledge nodes from a CSV file.

    Expected CSV columns: title, content (optional), type (optional).
    Missing, empty, or whitespace-only cells default to "" for content
    and "concept" for type.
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
        # Recognize imports from the numeric-suffix adapter, even across gaps.
        # Index them once rather than walking the same suffix chain per row.
        legacy_title = _legacy_resolver(store)
        previous = {
            (node_id.rsplit("-", 1)[0], legacy_title(node_id, title, aliases))
            for node_id, title, aliases in store.conn.execute(
                "SELECT id, title, aka FROM nodes WHERE id GLOB 'csv-*-[0-9]*' "
                "AND prov_activity = 'csv-ingest' AND COALESCE(prov_why, '') = ''"
            )
            if node_id.rsplit("-", 1)[1].isdigit()
        }

        archived = _archived_titles(store, previous, legacy_title)

        with open(path, newline="", encoding="utf-8-sig") as f:
            # Check the range first so DictReader never parses a row past the limit.
            for i, row in zip(range(limit), csv.DictReader(f)):
                title = row.get("title", f"row-{i}")
                content = _default_if_blank(row.get("content"), "")
                node_type = _default_if_blank(row.get("type"), "concept")

                # Extra columns become metadata
                extra = {k: v for k, v in row.items()
                         if k not in ("title", "content", "type") and v}

                # Longer than any natural slug. Also identifies the original
                # title when the node gets the readable slug instead.
                fallback = "csv-sha256-" + sha256(title.encode("utf-8")).hexdigest()

                # add_node upserts and commits. Serialize the decision through
                # that commit, including against other adapter connections.
                # A caller-owned transaction permits duplicate checks only.
                # Even exiting a connection context would commit or roll it back.
                pending = store.conn.in_transaction
                with nullcontext() if pending else store.conn:
                    if not pending:
                        store.conn.execute("BEGIN IMMEDIATE")
                    node_id = _import_id(store, title, fallback, archived, previous, legacy_title)
                    if node_id is None:
                        skipped += 1
                        continue
                    if pending:
                        return IngestResult(
                            created=created, skipped=skipped,
                            errors=["Finish the pending transaction before importing new CSV rows."],
                        )
                    store.add_node(
                        node_id=node_id,
                        title=title,
                        content=content,
                        node_type=node_type,
                        prov_activity="csv-ingest",
                        prov_source=path,
                        prov_why=fallback if node_id != fallback else "",
                        extra=extra or None,
                    )
                created += 1

                if verbose:
                    print(f"  {node_type}: {title}")

        return IngestResult(created=created, skipped=skipped)


# This is what the entry point loads
adapter = CSVAdapter()
