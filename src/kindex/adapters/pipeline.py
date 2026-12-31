"""Shared ingestion pipeline — wraps adapter execution with common config.

Provides a uniform entry point for running any adapter with shared
constraints (date filters, dry-run mode, verbose output).
"""

from __future__ import annotations

from ..privacy import redacting_print as print

import sys
from contextlib import nullcontext
from dataclasses import dataclass, replace
from types import FrameType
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


def _legacy_receipt(frame: FrameType, receipts: _IngestReceipts) -> IngestResult | None:
    """Recover one target batch from an adapter without an explicit receipt."""
    if not receipts.target(frame):
        return None
    result = receipts.take(frame)
    if result is not None:
        return result

    # The CSV template builds its receipt only on return. Older versions
    # check duplicates via get_node. The newer _import_id resolver checks
    # SQLite and archived titles directly, without a get_node call.
    # A failure on row i leaves i completed rows, or i + 1 on the next read.
    values = frame.f_locals
    csv_ingest = getattr(frame.f_globals.get("CSVAdapter"), "ingest", None)
    created, skipped, index = values.get("created"), values.get("skipped"), values.get("i")
    if (
        getattr(csv_ingest, "__code__", None) is frame.f_code
        and type(created) is int and 0 <= created <= receipts.writes[frame.f_code]
        and type(skipped) is int and skipped >= 0
        and (skipped <= receipts.matches[frame.f_code] or "_import_id" in frame.f_code.co_names)
        and type(index) is int and created + skipped in (index, index + 1)
    ):
        return IngestResult(created=created, skipped=skipped)
    return None


def _error_result(error: Exception, receipts: _IngestReceipts) -> IngestResult:
    """Prefer the adapter's explicit receipt to any recovered batch counts."""
    result = IngestResult()
    seen: set[int] = set()
    while id(error) not in seen:
        seen.add(id(error))
        partial = getattr(error, "result", None)
        if isinstance(partial, IngestResult) and not receipts.is_preview(partial):
            return replace(partial, errors=partial.errors.copy(), warnings=partial.warnings.copy())

        # The first frame is run_adapter or the wrapper we just visited.
        trace = error.__traceback__
        if trace is None:
            break
        while trace.tb_next is not None:
            trace = trace.tb_next
            if trace.tb_frame.f_code is run_adapter.__code__:
                # A reused exception still carries its previous traceback.
                return receipts.reconcile(result)
            batch = _legacy_receipt(trace.tb_frame, receipts)
            if batch is not None:
                result.created += batch.created
                result.updated += batch.updated
                result.skipped += batch.skipped
                result.errors.extend(batch.errors)
                result.warnings.extend(batch.warnings)

        # "raise ... from None" hides the parser error from display, but its
        # context still holds the completed rows. Only follow errors caught
        # in this frame, never an exception saved from another import.
        cause = error.__cause__
        if cause is None:
            cause = error.__context__
        if not isinstance(cause, Exception) or cause.__traceback__ is None:
            break
        if cause.__traceback__.tb_frame is not trace.tb_frame:
            break
        error = cause
    return receipts.reconcile(result)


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
        # Any adapter can delegate to the CSV reader. Keep the original
        # Store and use its observations only to validate reported progress.
        observe = (
            store.observe_node_adds(
                "csv-ingest", receipts.record_write, on_match=receipts.record_match,
            )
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
