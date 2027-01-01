"""Projects adapter — scan project directories and .kin/config files."""

from __future__ import annotations

import sqlite3
from contextlib import ExitStack
from contextvars import ContextVar
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

from ..privacy import redacting_print as print
from .base import AdapterMeta, IngestResult


# SQLite cannot drop a temp table or unregister a function while a caller
# has a partially consumed cursor. Register one stateless function per
# connection and keep the actual counts scoped to the current scan.
_RECORDER = f"record_project_{uuid4().hex}"
_writes: ContextVar[dict[str, bool] | None] = ContextVar("project_writes", default=None)


def _record_project(node_id, created):
    writes = _writes.get()
    if writes is not None:
        writes[node_id] = bool(created) or writes.get(node_id, False)


def _cutoff_ns(since: str) -> int:
    """Interpret a date or a timestamp without an offset as UTC."""
    cutoff = datetime.fromisoformat(since.strip().replace("Z", "+00:00"))
    if cutoff.tzinfo is None:
        cutoff = cutoff.replace(tzinfo=timezone.utc)
    elapsed = cutoff - datetime(1970, 1, 1, tzinfo=timezone.utc)
    return (elapsed // timedelta(microseconds=1)) * 1000


class _RecentProjects:
    """Apply the cutoff to each source while retaining graph discovery.

    The scanners only supply prov_source on the new-node path. Give them
    an empty view of the nodes so every candidate includes its own path,
    even for an existing project. Only admitted sources can write nodes
    or links. Registry maintenance still uses the store directly.
    """

    def __init__(self, store, cutoff_ns: int, verbose: bool):
        self.store = store
        self.config = store.config
        self.get_meta = store.get_meta
        self.set_meta = store.set_meta
        self.cutoff_ns = cutoff_ns
        self.verbose = verbose
        self.pending: list[tuple[str, str]] = []

    def get_node(self, node_id):
        return None

    get_node_by_title = get_node

    def all_nodes(self, limit):
        return []

    def add_node(self, **record):
        from ..ingest import _auto_link_project

        # Each CLAUDE.md, .kin/config or legacy .kin has its own mtime.
        source = Path(record["prov_source"])
        try:
            modified = source.stat().st_mtime_ns
        except OSError:
            return
        if modified <= self.cutoff_ns:
            return

        slug = record["node_id"]
        existing = self.store.get_node(slug)
        markdown = record["prov_activity"] == "project-scan"
        updates = {}
        targets = ()
        if markdown:
            if existing and record["content"] != (existing.get("content") or ""):
                updates = {"content": record["content"], "extra": record["extra"]}
        else:
            import yaml

            # The full record includes inferred defaults and omits connects_to.
            # Only explicitly declared fields may update an existing project.
            data = yaml.safe_load(source.read_text(encoding="utf-8")) or {}
            targets = data.get("connects_to", ())
            updates = {key: data[key] for key in ("audience", "domains") if key in data}
            if "description" in data:
                updates["content"] = data["description"]

        if not existing:
            self.store.add_node(**record)
            if markdown:
                _auto_link_project(self.store, slug, record["content"])
        elif updates:
            self.store.update_node(slug, **updates)
        if self.verbose and (not existing or updates):
            print(f"  {'Updated' if existing else 'Created'}: {slug}")
        for target in targets:
            if not self._link(slug, target):
                self.pending.append((slug, target))

    def _link(self, slug, target, deferred=False):
        node = self.store.get_node(target) or self.store.get_node_by_title(target)
        if not node:
            return False
        self.store.add_edge(slug, node["id"], edge_type="relates_to", weight=0.6,
                            provenance=".kin/config (deferred)" if deferred else ".kin/config")
        return True

    def resolve_links(self):
        for slug, target in self.pending:
            self._link(slug, target, deferred=True)


class ProjectsAdapter:
    meta = AdapterMeta(
        name="projects",
        description="Scan project directories and .kin/config for knowledge",
    )

    def is_available(self) -> bool:
        return True

    def ingest(self, store, *, limit=50, since=None, verbose=False, **kwargs):
        from ..config import load_config
        from ..ingest import _require_ingestion_target, scan_kin_files, scan_projects

        cfg = kwargs.get("_config") or load_config()
        _require_ingestion_target(cfg, store)
        cutoff_ns = _cutoff_ns(since) if since else None

        # Store.add_node is an upsert. Only SQLite knows which concurrent
        # writer inserted the row. Observe this connection for both scans.
        conn = store.conn
        # A caller's table named pragma_function_list can shadow the SQL
        # table-valued function. The direct pragma bypasses table lookup.
        if not any(row[0] == _RECORDER for row in conn.execute("PRAGMA function_list")):
            conn.create_function(_RECORDER, 2, _record_project)

        writes = {}
        with ExitStack() as cleanup:
            cleanup.callback(_writes.reset, _writes.set(writes))
            # Ignore last_accessed bookkeeping. An insert takes precedence
            # when .kin/config enriches a project discovered in the first scan.
            for event, created in (("INSERT", 1), ("UPDATE OF updated_at", 0)):
                trigger = f"project_write_{uuid4().hex}"
                conn.execute(f"""
                    CREATE TEMP TRIGGER {trigger} AFTER {event} ON main.nodes
                    WHEN NEW.type = 'project'
                    BEGIN
                        SELECT {_RECORDER}(NEW.id, {created});
                    END
                """)
                cleanup.callback(conn.execute, f"DROP TRIGGER temp.{trigger}")
            # Store writes can commit the caller's transaction mid-scan.
            # A savepoint identifies it even if a later write starts another.
            marker = None
            if conn.in_transaction:
                marker = f"project_scan_{uuid4().hex}"
                conn.execute(f"SAVEPOINT {marker}")
            completed = False
            try:
                if cutoff_ns is None:
                    scan_projects(cfg, store, verbose=verbose)
                    scan_kin_files(cfg, store, verbose=verbose)
                else:
                    recent = _RecentProjects(store, cutoff_ns, verbose)
                    scan_projects(cfg, recent)
                    scan_kin_files(cfg, recent)
                    recent.resolve_links()
                completed = True
            finally:
                if marker and conn.in_transaction:
                    try:
                        conn.execute(f"RELEASE SAVEPOINT {marker}")
                    except sqlite3.OperationalError as exc:
                        if str(exc) != f"no such savepoint: {marker}":
                            raise
                        marker = None
                # End a failed scan's own transaction before dropping triggers,
                # or a subsequent rollback could restore them.
                if not completed and marker is None and conn.in_transaction:
                    conn.rollback()
            created = sum(writes.values())
            return IngestResult(created=created, updated=len(writes) - created)


adapter = ProjectsAdapter()
