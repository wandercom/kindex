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
from collections import Counter
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from types import CodeType, FrameType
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
        self.writes: Counter[CodeType] = Counter()
        self.matches: Counter[CodeType] = Counter()
        self._conflicts = 0
        self._live: WeakValueDictionary[int, IngestResult] = WeakValueDictionary()
        self._owned: WeakValueDictionary[int, IngestResult] = WeakValueDictionary()
        self._previews: WeakValueDictionary[int, IngestResult] = WeakValueDictionary()

    def target(self, frame: FrameType) -> bool | None:
        """Distinguish a different store from an unknown receipt origin."""
        code = frame.f_code
        if code.co_name != "ingest":
            return None
        from ..store import Store

        values = frame.f_locals
        for name in code.co_varnames[:code.co_argcount]:
            argument = values.get(name)
            if argument is self.store:
                return True
            if isinstance(argument, Store):
                return False
        return None

    def record(
        self, result: IngestResult, *, target: bool, reader: FrameType | None = None,
    ) -> None:
        if target and reader is not None:
            self._owned[id(reader)] = result
            # A completed batch has its own receipt. Its operations cannot
            # substantiate scalar counters in a later call to the same reader.
            self.writes.pop(reader.f_code, None)
            self.matches.pop(reader.f_code, None)
        receipts = self._live if target else self._previews
        receipts[id(result)] = result

    def is_preview(self, result: IngestResult) -> bool:
        """An explicit result can also predate the call, with no known store."""
        return self._previews.get(id(result)) is result

    def take(self, frame: FrameType) -> IngestResult | None:
        """Count the current call's accumulator once, even if shared by wrappers."""
        held = {id(value) for value in frame.f_locals.values()}
        # The wrapper's own accumulator includes all completed files. A
        # delegate's last return may still be bound while the next call fails.
        owned = self._owned.get(id(frame))
        if owned is not None and id(owned) in held:
            return self._live.pop(id(owned), None)

        # A wrapper can instead accumulate into the first batch's result.
        # Use receipt creation order even if it still holds the latest batch.
        first = next((key for key in self._live if key in held), None)
        return self._live.pop(first) if first is not None else None

    @staticmethod
    def _observe(counts: Counter[CodeType]) -> None:
        """Attribute a store operation to the innermost reader in this run."""
        # Store subclasses can add frames between the observer and ingest.
        # Keep only the code object, never a frame or its input data.
        frame = sys._getframe(2)
        while frame is not None and frame.f_code.co_name != "run_adapter":
            if frame.f_code.co_name == "ingest":
                counts[frame.f_code] += 1
                return
            frame = frame.f_back

    def record_write(self, replaced: bool) -> None:
        self._observe(self.writes)
        if replaced:
            self._conflicts += 1

    def record_match(self) -> None:
        self._observe(self.matches)

    def reconcile(self, result: IngestResult) -> IngestResult:
        """Reclassify creations only for committed upserts missing from updates."""
        if not self._conflicts or self._conflicts <= result.updated or not result.created:
            return result
        updates = min(result.created, self._conflicts - result.updated)
        return replace(result, created=result.created - updates, updated=result.updated + updates)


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
        if receipts is not None:
            caller = sys._getframe(2)
            target = receipts.target(caller)
            if target is not None:
                receipts.record(self, target=target, reader=caller)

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
