"""Shared ingestion pipeline — wraps adapter execution with common config.

Provides a uniform entry point for running any adapter with shared
constraints (date filters, dry-run mode, verbose output).
"""

from __future__ import annotations

from ..privacy import redacting_print as print

import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from traceback import walk_tb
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


def _csv_receipts(store: Store, error: Exception) -> Iterator[IngestResult]:
    """Yield completed CSV work, preferring an explicit receipt for the whole call."""
    partial = getattr(error, "result", None)
    if isinstance(partial, IngestResult):
        yield partial
        return

    # A reused exception can still carry a previous run_adapter traceback.
    trace = error.__traceback__
    if trace is None:
        return
    seen: set[int] = set()
    for frame, _ in walk_tb(trace.tb_next):
        if frame.f_code is trace.tb_frame.f_code:
            break
        code = frame.f_code
        if code.co_name != "ingest":
            continue
        # A wrapper can delegate to another instance or validate in a scratch
        # store. Match the store passed to ingest, regardless of argument name.
        values = frame.f_locals
        arguments = code.co_varnames[:code.co_argcount]
        if not any(values.get(arg) is store for arg in arguments):
            continue

        # Nested ingest calls can own separate batches or share one accumulator.
        result = values.get("result")
        if isinstance(result, IngestResult):
            if id(result) not in seen:
                seen.add(id(result))
                yield result
            continue

        # The template builds its receipt only on normal return. It can run
        # via super() or a separate reader on the same store. Only its own
        # implementation uses these integer locals as completed row counts.
        if Path(code.co_filename).name != "kindex_adapter_csv.py":
            continue
        csv_ingest = getattr(frame.f_globals.get("CSVAdapter"), "ingest", None)
        if (
            getattr(csv_ingest, "__code__", None) is code
            and type(values.get("created")) is int
            and type(values.get("skipped")) is int
        ):
            yield IngestResult(created=values["created"], skipped=values["skipped"])
            return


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
        # Copy completed work so a plugin can reuse its progress on retry.
        result = IngestResult()
        if name == "csv":
            for receipt in _csv_receipts(store, e):
                result.created += receipt.created
                result.updated += receipt.updated
                result.skipped += receipt.skipped
                result.errors.extend(receipt.errors)
                result.warnings.extend(receipt.warnings)
        result.errors.append(msg)
        return result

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
