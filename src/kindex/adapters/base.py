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
        self._committed = IngestResult()
        self._other_adds = 0
        self._updates = 0
        self._matches: Counter[CodeType] = Counter()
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
        if not target:
            self._previews[id(result)] = result
            return
        self._live[id(result)] = result
        if reader is None:
            # A nested run_adapter had its own observer. Its returned counts
            # are final even if the wrapper later discards the receipt.
            self._committed.created += result.created
            self._committed.updated += result.updated
            self._committed.skipped += result.skipped
            return

        self._owned[id(reader)] = result
        # Capture the leaf reader's skips before a wrapper can fold the
        # receipt into a total, keep it in a collection or discard it.
        matches = self._matches.pop(reader.f_code, 0)
        if "_import_id" in reader.f_code.co_names:
            self._committed.skipped += result.skipped
        else:
            self._committed.skipped += min(matches, result.skipped)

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

    def record_match(self, node_id: str) -> None:
        """Attribute a possible duplicate to the innermost reader in this run."""
        # Store subclasses can add frames between the observer and ingest.
        # Keep only the code object, never a frame or its input data.
        frame = sys._getframe(1)
        while frame is not None and frame.f_code.co_name != "run_adapter":
            code = frame.f_code
            if code.co_name == "ingest":
                if "DictReader" not in code.co_names or "add_node" not in code.co_names:
                    return
                # Legacy readers compute a row key and pass it to get_node
                # before adding. Literal and argument lookups can be checks
                # on a parent record, even one previously imported from CSV.
                values = frame.f_locals
                start = code.co_argcount + code.co_kwonlyargcount
                if any(values.get(name) is node_id for name in code.co_varnames[start:]):
                    self._matches[code] += 1
                return
            frame = frame.f_back

    def record_write(self, replaced: bool) -> None:
        if replaced:
            self._conflicts += 1
            self._committed.updated += 1
        else:
            self._committed.created += 1

    def record_other_add(self) -> None:
        self._other_adds += 1

    def record_update(self) -> None:
        self._updates += 1

    def interrupted_reader(self, frame: FrameType) -> None:
        """Finish a CSV reader which constructs its result only on return."""
        names = frame.f_code.co_names
        if "_import_id" in names and "DictReader" in names:
            # The collision-aware template resolves duplicates directly in
            # SQLite and archived titles, bypassing Store.get_node.
            skipped = frame.f_locals.get("skipped")
            if type(skipped) is int and skipped > 0:
                self._committed.skipped += skipped
        elif "update_node" not in names:
            self._committed.skipped += self._matches.pop(frame.f_code, 0)

    def interrupted(self, result: IngestResult) -> IngestResult:
        """Reconcile implicit counters with this store's completed operations."""
        from ..store import Store

        if not isinstance(self.store, Store):
            return result
        # CSV writes and nested calls were counted separately by the store.
        # Include other writes only up to the adapter's reported progress.
        # A wrapper's receipt may already include the completed files' skips.
        saved = self._committed
        result.created = saved.created + min(result.created, self._other_adds)
        result.updated = saved.updated + min(result.updated, self._updates)
        result.skipped = max(saved.skipped, result.skipped)
        return result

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
