"""Projects adapter — scan project directories and .kin/config files."""

from __future__ import annotations

import sqlite3
from contextlib import ExitStack
from contextvars import ContextVar
from uuid import uuid4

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
                scan_projects(cfg, store, verbose=verbose)
                scan_kin_files(cfg, store, verbose=verbose)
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
