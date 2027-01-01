"""Offline contract tests for the shared ingestion pipeline."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from kindex import project_store
from kindex.adapters import registry
from kindex.adapters.base import AdapterMeta, IngestResult
from kindex.adapters.pipeline import IngestConfig, run_adapter, run_all
from kindex.config import Config


def recording_adapter(name, *, available=True, hint=""):
    return SimpleNamespace(
        meta=AdapterMeta(name=name, description="Test adapter", auth_hint=hint),
        is_available=Mock(return_value=available),
        ingest=Mock(return_value=IngestResult(created=1)),
    )


@pytest.fixture
def refusal(monkeypatch):
    check = Mock(return_value=None)
    monkeypatch.setattr(project_store, "content_indexing_refusal", check)
    return check


@pytest.fixture
def store(tmp_path, refusal):
    return SimpleNamespace(config=Config(data_dir=str(tmp_path)))


@pytest.mark.parametrize(
    "options, expected_paths",
    [
        ({"directory": "sample-notes"}, ("sample-notes", None)),
        ({"repo_path": "sample-repo"}, (None, "sample-repo")),
    ],
)
def test_refused_source_stops_before_adapter(store, refusal, options, expected_paths):
    adapter = recording_adapter("files")
    refusal.return_value = "Source excluded from indexing"

    result = run_adapter(adapter, store, **options)

    refusal.assert_called_once_with(store.config, source_paths=expected_paths)
    adapter.is_available.assert_not_called()
    adapter.ingest.assert_not_called()
    assert result.errors == [refusal.return_value]


def test_since_and_negative_limit_reach_adapter(store):
    adapter = recording_adapter("notes")
    config = IngestConfig(since="2025-03-14", limit=-7)

    run_adapter(adapter, store, config)

    adapter.ingest.assert_called_once()
    options = adapter.ingest.call_args.kwargs
    assert options["since"] == "2025-03-14"
    assert options["limit"] == sys.maxsize


def test_unavailable_adapter_reports_custom_hint(store):
    adapter = recording_adapter("notes", available=False, hint="Select a notebook")

    result = run_adapter(adapter, store)

    adapter.ingest.assert_not_called()
    assert result.errors == ["notes: not available (Select a notebook)"]


def test_ingestion_error_reports_exception_type_and_message(store):
    adapter = recording_adapter("notes")
    adapter.ingest.side_effect = ValueError("Missing entry title")

    result = run_adapter(adapter, store)

    assert result.errors == ["notes: ValueError: Missing entry title"]


def test_batch_returns_original_results_for_available_adapters_in_order(store, monkeypatch):
    adapters = {
        "notes": recording_adapter("notes"),
        "files": recording_adapter("files", available=False),
        "archive": recording_adapter("archive"),
    }
    monkeypatch.setattr(registry, "discover", lambda: adapters)

    results = run_all(store)

    assert list(results) == ["archive", "notes"]
    for name in ("archive", "notes"):
        adapters[name].ingest.assert_called_once()
        assert results[name] is adapters[name].ingest.return_value
    adapters["files"].ingest.assert_not_called()
