"""Boundary checks for prospective decision capture on a disposable graph."""
from unittest.mock import Mock

import pytest

from kindex import decision_utility_capture as module

from .test_decision_utility_capture_independent import (
    add,
    capture,
    capture_clock,
    request,
)


def test_query_rejects_whitespace_only(env):
    with pytest.raises(ValueError, match="nonempty bounded UTF-8 query"):
        request(env, query=" \t\n ")


def test_query_accepts_exactly_4096_utf8_bytes(env):
    query = "é" * 2048
    assert len(query.encode("utf-8")) == 4096
    assert request(env, query=query).query == query


def test_query_rejects_exactly_4097_utf8_bytes(env):
    query = "é" * 2048 + "a"
    assert len(query.encode("utf-8")) == 4097
    with pytest.raises(ValueError, match="nonempty bounded UTF-8 query"):
        request(env, query=query)


@pytest.mark.parametrize("skew", [-5, 5])
def test_capture_accepts_five_seconds_of_skew(env, capture_clock, skew):
    capture_clock(skew)
    add(env, "matching", 0.8)
    result = capture(env)
    assert result["candidate_count"] == 1
    assert result["fts_degraded"] is False
    assert result["status"] == "prepared"


@pytest.mark.parametrize("wall_elapsed", [0, 30])
@pytest.mark.parametrize("duration", [30, 30.001])
def test_monotonic_limit_within_wall_clock_window(
    env, capture_clock, monkeypatch, wall_elapsed, duration,
):
    # Replace only the capture module's clock, leaving process-wide time intact.
    clock = Mock()
    clock.monotonic.return_value = 100
    monkeypatch.setattr(module, "time", clock)
    search = module.hybrid_search

    def timed_search(*args, **kwargs):
        clock.monotonic.return_value += duration
        return search(*args, **kwargs)

    monkeypatch.setattr(module, "hybrid_search", timed_search)
    capture_clock(0, wall_elapsed)
    if duration == 30:
        assert capture(env)["status"] == "empty"
    else:
        with pytest.raises(ValueError, match="Decision utility capture unavailable"):
            capture(env)


@pytest.fixture
def search_only(env, capture_clock, monkeypatch):
    add(env, "search-only", 0.8)
    monkeypatch.setattr(module, "recent_decision_nodes", lambda *args, **kwargs: [])

    def run(*scores):
        rows = [{"id": "search-only", "confidence": score} for score in scores]
        monkeypatch.setattr(module, "hybrid_search", lambda *args, **kwargs: rows)
        return capture(env)

    return run


@pytest.mark.parametrize("first, second", [(0.25, 0.9), (0.9, 0.25)])
def test_duplicate_search_id_keeps_first_score(search_only, first, second):
    result = search_only(first, second)
    assert result["query_returned_count"] == 2
    assert result["query_scored_ids"] == ["search-only"]
    assert result["query_ineligible_count"] == 0
    assert result["candidate_count"] == 1
    assert result["candidates"][0]["relevance"] == first


def test_excessive_confidence_excludes_otherwise_eligible_row(search_only):
    assert search_only(1.0)["query_scored_ids"] == ["search-only"]
    result = search_only(1.5)
    assert result["baseline_ids"] == []
    assert result["query_returned_count"] == 1
    assert result["query_ineligible_count"] == 1
    assert result["query_scored_ids"] == []
    assert result["candidates"] == []
    assert result["status"] == "empty"
