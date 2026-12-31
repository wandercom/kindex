"""Shared ingestion pipeline — wraps adapter execution with common config.

Provides a uniform entry point for running any adapter with shared
constraints (date filters, dry-run mode, verbose output).
"""

from __future__ import annotations

from ..privacy import redacting_print as print

import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .base import IngestResult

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


def _csv_partial_result(adapter: Adapter, error: Exception) -> IngestResult:
    """Prefer an explicit receipt from the adapter that raised the error."""
    partial = getattr(error, "result", None)
    if isinstance(partial, IngestResult):
        return partial

    # A CSV subclass may delegate to super().ingest(). Only read counters
    # from the template implementation running on this adapter instance.
    trace = error.__traceback__
    if trace is None or trace.tb_next is None:
        return IngestResult()
    trace = trace.tb_next
    # A wrapper can accumulate completed batches in result before calling
    # super().ingest() for the batch that failed.
    partial = IngestResult()
    while trace:
        frame = trace.tb_frame
        trace = trace.tb_next
        if frame.f_code.co_name != "ingest":
            continue
        values = frame.f_locals
        if values.get("self") is not adapter:
            continue

        result = values.get("result")
        if isinstance(result, IngestResult):
            partial = result
            continue

        # Other plugins may use these integer names for input timestamps.
        if Path(frame.f_code.co_filename).name != "kindex_adapter_csv.py":
            continue
        csv_ingest = getattr(frame.f_globals.get("CSVAdapter"), "ingest", None)
        if (
            getattr(csv_ingest, "__code__", None) is frame.f_code
            and type(values.get("created")) is int
            and type(values.get("skipped")) is int
        ):
            return replace(
                partial,
                created=partial.created + values["created"],
                skipped=partial.skipped + values["skipped"],
            )
    return partial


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

    try:
        ingest_kwargs: dict[str, Any] = dict(
            since=config.since,
            verbose=config.verbose,
            **kwargs,
        )
        if config.limit is not None:
            # 0 (or negative) means unlimited; adapters always receive an int.
            ingest_kwargs["limit"] = config.limit if config.limit > 0 else sys.maxsize
        result = adapter.ingest(store, **ingest_kwargs)
    except Exception as e:
        msg = f"{name}: {type(e).__name__}: {e}"
        if config.verbose:
            print(f"  Error: {msg}", file=sys.stderr)
        # A short row can parse successfully and fail during field handling.
        if name == "csv":
            partial = _csv_partial_result(adapter, e)
            # A plugin can reuse its progress object on retry.
            return replace(partial, errors=[*partial.errors, msg],
                           warnings=list(partial.warnings))
        return IngestResult(errors=[msg])

    if config.verbose:
        print(f"  {name}: {result}")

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
