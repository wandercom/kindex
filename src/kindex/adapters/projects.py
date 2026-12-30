"""Projects adapter — scan project directories and .kin/config files."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .base import AdapterMeta, IngestResult

if TYPE_CHECKING:
    from ..store import Store


class _ProjectWrites:
    """Track distinct node writes across both scans, which return different counts."""

    def __init__(self, store: Store):
        self._store = store
        self.created: set[str] = set()
        self.updated: set[str] = set()

    def __getattr__(self, name):
        return getattr(self._store, name)

    def add_node(self, node_id, **kwargs):
        result = self._store.add_node(node_id=node_id, **kwargs)
        self.created.add(node_id)
        return result

    def update_node(self, node_id, **kwargs):
        result = self._store.update_node(node_id, **kwargs)
        # Config may enrich a project just created by the first scan.
        if node_id not in self.created:
            self.updated.add(node_id)
        return result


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
        writes = _ProjectWrites(store)
        scan_projects(cfg, writes, verbose=verbose)
        scan_kin_files(cfg, writes, verbose=verbose)
        return IngestResult(created=len(writes.created), updated=len(writes.updated))


adapter = ProjectsAdapter()
