"""Byte limits and scope accounting at the query context boundary."""

import json

import pytest
from pydantic import ValidationError

from .constants import AT


def prepare(api, env, **kwargs):
    return api.prepare_query_context(
        env.ro(),
        query="frostrelay",
        project_path=env.project,
        client_scope=api.TrustedClientScope(mode="unscoped_only"),
        evaluation_time=AT,
        **kwargs,
    )


@pytest.mark.parametrize("query", ["a" * 4096, "é" * 2048], ids=["ascii", "multibyte"])
def test_query_limit_in_utf8_bytes(api, env, query):
    scope = api.TrustedClientScope(mode="unscoped_only")
    assert len(query.encode("utf-8")) == 4096
    request = api.QueryContextRequest(query=query, project_path=env.project, client_scope=scope)
    assert request.query == query
    with pytest.raises(ValidationError, match="4096 UTF-8 bytes"):
        api.QueryContextRequest(query=query + "a", project_path=env.project, client_scope=scope)


def test_first_matching_window_is_768_bytes(api, env):
    body = "frostrelay " + "silver " * 1000
    env.source(body)
    retrieval = prepare(api, env, retrieval_max_bytes=4096)["retrieval"]
    entry, = json.loads(retrieval["text"])["entries"]
    assert entry["span"]["start_byte"] == 0
    assert entry["span"]["end_byte"] == 768
    assert entry["text"].encode("utf-8") == body.encode("utf-8")[:768]


def test_window_keeps_multibyte_character_crossing_byte_768_intact(api, env):
    prefix = "frostrelay ".ljust(767, "x")
    suffix = "雪 falls at frostrelay."
    # Match both adjacent windows and force excerpts with an unrelated paragraph.
    env.source(prefix + suffix + "\n\n" + "silver " * 3000)
    retrieval = prepare(api, env, retrieval_max_bytes=16384)["retrieval"]
    first, second = json.loads(retrieval["text"])["entries"]
    assert first["text"] == prefix
    assert first["span"]["start_byte"] == 0
    assert first["span"]["end_byte"] == second["span"]["start_byte"] == 767
    assert second["text"] == suffix
    assert second["span"]["end_byte"] == len((prefix + suffix).encode("utf-8"))


def test_whole_source_at_exact_envelope_capacity(api, env):
    first = "frostrelay runs at dusk."
    body = first + "\n\n" + "Café lights remain on overnight. " * 12
    env.source(body)
    full = prepare(api, env, retrieval_max_bytes=16384)["retrieval"]["text"]
    entry, = json.loads(full)["entries"]
    assert entry["text"] == body
    capacity = len(full.encode("utf-8"))

    exact = prepare(api, env, retrieval_max_bytes=capacity)["retrieval"]
    assert exact["text"] == full
    smaller = prepare(api, env, retrieval_max_bytes=capacity - 1)["retrieval"]
    assert len(smaller["text"].encode("utf-8")) <= capacity - 1
    excerpt, = json.loads(smaller["text"])["entries"]
    assert excerpt["text"] == first


def test_project_denials_share_one_anonymous_count(api, env):
    denied = [
        env.source(f"frostrelay station {station}", project_scope=False)
        for station in ("north", "east", "west")
    ]
    result = prepare(api, env)
    omission, = result["retrieval"]["omissions"]
    assert omission["reason"] == "project_scope_denied"
    assert omission["count"] == len(denied)
    serialized = json.dumps(result)
    for node_id in denied:
        assert node_id not in serialized


@pytest.mark.parametrize("route", ["query_candidates", "explicit_selected"])
def test_serialized_handoff_selection(api, env, route):
    literal = "Leave the valve open."
    node_id = env.source("frostrelay instructions. " + literal)
    evidence_id = env.pin(node_id, literal)
    result = prepare(
        api, env,
        retrieval_max_bytes=0,
        include_handoff=True,
        evidence_session_id=env.session,
        handoff_selection=route,
        evidence_ids=[evidence_id] if route == "explicit_selected" else None,
        handoff_max_bytes=16384,
    )
    envelope = json.loads(result["handoff"]["text"])
    entry, = envelope["entries"]
    assert entry["evidence_id"] == evidence_id
    assert envelope["selection"] == route
