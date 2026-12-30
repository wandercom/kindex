"""Projects adapter — scan project directories and .kin/config files."""

from __future__ import annotations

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
        from ..ingest import scan_kin_files, scan_projects

        cfg = kwargs.get("_config") or load_config()
        # Store.add_node is an upsert. Only SQLite knows which concurrent
        # writer inserted the row. Observe this connection for both scans.
        conn = store.conn
        conn.execute("CREATE TEMP TABLE project_writes (id TEXT PRIMARY KEY, created INTEGER)")
        try:
            conn.execute("""
                CREATE TEMP TRIGGER project_insert AFTER INSERT ON main.nodes
                WHEN NEW.type = 'project'
                BEGIN
                    INSERT INTO project_writes VALUES (NEW.id, 1)
                    ON CONFLICT(id) DO UPDATE SET created = 1;
                END
            """)
            # Ignore last_accessed bookkeeping and keep the first write per ID
            # when .kin/config enriches a project discovered by scan_projects.
            conn.execute("""
                CREATE TEMP TRIGGER project_update AFTER UPDATE OF updated_at ON main.nodes
                WHEN NEW.type = 'project'
                BEGIN
                    INSERT INTO project_writes VALUES (NEW.id, 0)
                    ON CONFLICT(id) DO NOTHING;
                END
            """)
            scan_projects(cfg, store, verbose=verbose)
            scan_kin_files(cfg, store, verbose=verbose)
            total, created = conn.execute(
                "SELECT count(*), coalesce(sum(created), 0) FROM temp.project_writes"
            ).fetchone()
            return IngestResult(created=created, updated=total - created)
        finally:
            conn.execute("DROP TRIGGER IF EXISTS temp.project_update")
            conn.execute("DROP TRIGGER IF EXISTS temp.project_insert")
            conn.execute("DROP TABLE temp.project_writes")


adapter = ProjectsAdapter()
