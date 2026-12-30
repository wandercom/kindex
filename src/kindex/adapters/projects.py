"""Projects adapter — scan project directories and .kin/config files."""

from __future__ import annotations

from contextlib import ExitStack
from uuid import uuid4

from .base import AdapterMeta, IngestResult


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
        # Use only internally generated identifiers on the caller's connection.
        writes = f"project_writes_{uuid4().hex}"
        with ExitStack() as cleanup:
            conn.execute(f"CREATE TEMP TABLE {writes} (id TEXT PRIMARY KEY, created INTEGER)")
            cleanup.callback(conn.execute, f"DROP TABLE temp.{writes}")
            conn.execute(f"""
                CREATE TEMP TRIGGER {writes}_insert AFTER INSERT ON main.nodes
                WHEN NEW.type = 'project'
                BEGIN
                    INSERT INTO {writes} VALUES (NEW.id, 1)
                    ON CONFLICT(id) DO UPDATE SET created = 1;
                END
            """)
            cleanup.callback(conn.execute, f"DROP TRIGGER temp.{writes}_insert")
            # Ignore last_accessed bookkeeping and keep the first write per ID
            # when .kin/config enriches a project discovered by scan_projects.
            conn.execute(f"""
                CREATE TEMP TRIGGER {writes}_update AFTER UPDATE OF updated_at ON main.nodes
                WHEN NEW.type = 'project'
                BEGIN
                    INSERT INTO {writes} VALUES (NEW.id, 0)
                    ON CONFLICT(id) DO NOTHING;
                END
            """)
            cleanup.callback(conn.execute, f"DROP TRIGGER temp.{writes}_update")
            scan_projects(cfg, store, verbose=verbose)
            scan_kin_files(cfg, store, verbose=verbose)
            total, created = conn.execute(
                f"SELECT count(*), coalesce(sum(created), 0) FROM temp.{writes}"
            ).fetchone()
            return IngestResult(created=created, updated=total - created)


adapter = ProjectsAdapter()
