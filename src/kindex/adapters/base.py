"""Adapter protocol for kindex ingestion system.

All adapters — built-in or third-party — satisfy the Adapter protocol.
A new adapter is one file, one class, three methods.

Example::

    from kindex.adapters.base import AdapterMeta, AdapterOption, IngestResult

    class MyAdapter:
        meta = AdapterMeta(
            name="myservice",
            description="Ingest from MyService API",
            requires_auth=True,
            auth_hint="Set MYSERVICE_API_KEY env var",
            options=[AdapterOption("project", "Project key", required=True)],
        )

        def is_available(self) -> bool:
            import os
            return bool(os.environ.get("MYSERVICE_API_KEY"))

        def ingest(self, store, *, limit=50, since=None, verbose=False, **kwargs):
            # ... create nodes via store.add_node() ...
            return IngestResult(created=10)

    adapter = MyAdapter()
"""

from __future__ import annotations

import sys
from contextvars import ContextVar
from dataclasses import dataclass, field
from types import FrameType
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable
from weakref import WeakValueDictionary

if TYPE_CHECKING:
    from ..store import Store


@dataclass
class AdapterOption:
    """CLI option an adapter accepts (e.g. --repo, --team)."""

    name: str
    description: str
    required: bool = False
    default: Any = None


@dataclass
class AdapterMeta:
    """Adapter metadata for discovery and CLI help."""

    name: str
    description: str
    version: str = "0.1.0"
    requires_auth: bool = False
    auth_hint: str = ""
    options: list[AdapterOption] = field(default_factory=list)


class _IngestReceipts:
    """Identify results created for one target during one import.

    A successful preview has left the stack by the time a later batch fails.
    Track provenance at construction without retaining old batches or adding
    store references to the public result.
    """

    def __init__(self, store: Store) -> None:
        self.store = store
        self._live: WeakValueDictionary[int, IngestResult] = WeakValueDictionary()

    def matches(self, frame: FrameType) -> bool:
        """Match the store argument even if the plugin uses a different name."""
        code = frame.f_code
        if code.co_name != "ingest":
            return False
        values = frame.f_locals
        arguments = code.co_varnames[:code.co_argcount]
        return any(values.get(arg) is self.store for arg in arguments)

    def record(self, result: IngestResult) -> None:
        self._live[id(result)] = result

    def take(self, result: IngestResult) -> bool:
        """Count a shared accumulator at most once."""
        return self._live.pop(id(result), None) is result


_active_receipts: ContextVar[_IngestReceipts | None] = ContextVar("ingest_receipts", default=None)


@dataclass
class IngestResult:
    """What an adapter returns after ingestion."""

    created: int = 0
    updated: int = 0
    skipped: int = 0
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        receipts = _active_receipts.get()
        # The generated dataclass __init__ sits between us and the caller.
        if receipts is not None and receipts.matches(sys._getframe(2)):
            receipts.record(self)

    @property
    def total(self) -> int:
        return self.created + self.updated

    def __str__(self) -> str:
        parts = []
        if self.created:
            parts.append(f"{self.created} created")
        if self.updated:
            parts.append(f"{self.updated} updated")
        if self.skipped:
            parts.append(f"{self.skipped} skipped")
        if self.errors:
            parts.append(f"{len(self.errors)} errors")
        summary = ", ".join(parts) if parts else "no changes"
        for w in self.warnings:
            summary += f"\n  WARNING: {w}"
        return summary


@runtime_checkable
class Adapter(Protocol):
    """Protocol that all kindex adapters must satisfy.

    Uses structural subtyping — adapters don't need to import or inherit
    from this class. Just implement the same shape.
    """

    meta: AdapterMeta

    def is_available(self) -> bool:
        """Check if adapter prerequisites are met (CLI tools, API keys, etc.)."""
        ...

    def ingest(
        self,
        store: Store,
        *,
        limit: int = 50,
        since: str | None = None,
        verbose: bool = False,
        **kwargs: Any,
    ) -> IngestResult:
        """Ingest data into the knowledge graph.

        Args:
            store: Kindex Store instance for creating nodes/edges.
            limit: Maximum items to ingest.
            since: ISO date string — only ingest items after this date.
            verbose: Print progress to stdout.
            **kwargs: Adapter-specific options (repo, team, path, etc.).

        Returns:
            IngestResult with created/updated/skipped counts. A plugin can
            attach an IngestResult to the exception's result attribute before
            raising, regardless of its registered name. Include all completed
            work for the target store in this call, excluding previews. The
            pipeline uses this receipt in preference to any partial counters.
        """
        ...
