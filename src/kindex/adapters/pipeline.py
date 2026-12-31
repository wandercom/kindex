"""Shared ingestion pipeline — wraps adapter execution with common config.

Provides a uniform entry point for running any adapter with shared
constraints (date filters, dry-run mode, verbose output).
"""

from __future__ import annotations

from ..privacy import redacting_print as print

import sys
from collections.abc import Iterator
from contextlib import nullcontext
from dataclasses import dataclass
from traceback import walk_tb
from typing import TYPE_CHECKING, Any

from .base import IngestResult, _IngestReceipts, _active_receipts

if TYPE_CHECKING:
    from .base import Adapter
    from ..store import Store


@dataclass
class IngestConfig:
    """Shared ingestion constraints applied to all adapters.

    limit semantics: None = not specified (each adapter's own default
    governs); 0 or negative = unlimited; positive = hard cap.
    """

    since: str | None = None
    limit: int | None = None
    dry_run: bool = False
    verbose: bool = False
    domain_overrides: list[str] | None = None


def _legacy_receipts(
    error: Exception,
    receipts: _IngestReceipts,
) -> Iterator[IngestResult]:
    """Recover target progress from adapters without an explicit receipt."""
    # A reused exception can still carry a previous run_adapter traceback.
    trace = error.__traceback__
    if trace is None:
        return
    for frame, _ in walk_tb(trace.tb_next):
        if frame.f_code is trace.tb_frame.f_code:
            break
        if not receipts.target(frame):
            continue
        # A wrapper targeting this store may still hold a preview's receipt.
        values = frame.f_locals
        result = values.get("result")
        if isinstance(result, IngestResult):
            if receipts.take(result):
                yield result
            continue

        # Older copies of the example construct the receipt only on return.
        # The method can be inherited or installed under a different filename.
        # Never treat a column value as more adds than actually committed.
        code = frame.f_code
        csv_ingest = getattr(frame.f_globals.get("CSVAdapter"), "ingest", None)
        if (
            getattr(csv_ingest, "__code__", None) is code
            and type(values.get("created")) is int
            and 0 <= values["created"] <= receipts.writes
            and type(values.get("skipped")) is int
            and values["skipped"] >= 0
        ):
            yield IngestResult(created=values["created"], skipped=values["skipped"])
            return


def _error_result(error: Exception, receipts: _IngestReceipts) -> IngestResult:
    """Copy the adapter's receipt, excluding failures from validation stores."""
    partial = getattr(error, "result", None)
    # Even a failed preview can follow a completed batch in the target.
    explicit = isinstance(partial, IngestResult) and not receipts.is_preview(partial)
    batches = (partial,) if explicit else _legacy_receipts(error, receipts)
    result = IngestResult()
    for batch in batches:
        result.created += batch.created
        result.updated += batch.updated
        result.skipped += batch.skipped
        result.errors.extend(batch.errors)
        result.warnings.extend(batch.warnings)
    return result if explicit else receipts.reconcile(result)


def run_adapter(
    adapter: Adapter,
    store: Store,
    config: IngestConfig | None = None,
    **kwargs: Any,
) -> IngestResult:
    """Execute an adapter with shared pipeline wrapping.

    1. Check availability
    2. Run the adapter's ingest() method
    3. Report results

    Args:
        adapter: The adapter to run.
        store: Kindex Store instance.
        config: Shared ingestion configuration.
        **kwargs: Adapter-specific options (repo, team, path, etc.).

    Returns:
        IngestResult with created/updated/skipped/error counts.
    """
    if config is None:
        config = IngestConfig()

    name = adapter.meta.name
    from ..project_store import content_indexing_refusal
    reason = content_indexing_refusal(store.config, source_paths=(
        kwargs.get("directory"), kwargs.get("repo_path")))
    if reason:
        return IngestResult(errors=[reason])

    # Check prerequisites
    if not adapter.is_available():
        hint = adapter.meta.auth_hint or "prerequisites not met"
        msg = f"{name}: not available ({hint})"
        if config.verbose:
            print(msg, file=sys.stderr)
        return IngestResult(errors=[msg])

    if config.dry_run:
        if config.verbose:
            print(f"[dry-run] Would run adapter: {name}")
        return IngestResult()

    if config.verbose:
        print(f"Ingesting from {name}...")

    from ..store import Store

    receipts = _IngestReceipts(store)
    token = _active_receipts.set(receipts)
    try:
        ingest_kwargs: dict[str, Any] = dict(
            since=config.since,
            verbose=config.verbose,
            **kwargs,
        )
        if config.limit is not None:
            # 0 (or negative) means unlimited; adapters always receive an int.
            ingest_kwargs["limit"] = config.limit if config.limit > 0 else sys.maxsize
        # Any adapter can delegate to the CSV reader. Only observe its writes
        # on this store, without wrapping the Store or counting lookups.
        observe = (
            store.observe_node_adds("csv-ingest", receipts.record_write)
            if isinstance(store, Store) else nullcontext()
        )
        with observe:
            result = adapter.ingest(store, **ingest_kwargs)
    except Exception as e:
        msg = f"{name}: {type(e).__name__}: {e}"
        if config.verbose:
            print(f"  Error: {msg}", file=sys.stderr)
        result = _error_result(e, receipts)
        result.errors.append(msg)
    else:
        result = receipts.reconcile(result)
        if config.verbose:
            print(f"  {name}: {result}")
    finally:
        _active_receipts.reset(token)

    # A wrapper can return or re-raise a nested result, including a preview.
    parent = _active_receipts.get()
    if parent is not None:
        parent.record(result, target=parent.store is store)
    return result


def run_all(
    store: Store,
    config: IngestConfig | None = None,
    **kwargs: Any,
) -> dict[str, IngestResult]:
    """Run all available adapters and return per-adapter results."""
    from .registry import discover

    if config is None:
        config = IngestConfig()

    results: dict[str, IngestResult] = {}
    for name, adapter in sorted(discover().items()):
        if adapter.is_available():
            results[name] = run_adapter(adapter, store, config, **kwargs)

    return results
