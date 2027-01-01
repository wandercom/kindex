"""Budgeted project documents, collected by the CI test job's pytest step."""

import json
from hashlib import sha256
from random import Random

import pytest

from kindex.query_context import TrustedClientScope, prepare_query_context
from query_context.conftest import AT, env, isolated  # noqa: F401


def _check(env, node, query, expected):
    store = env.ro()
    raw = env.source_data[node].encode()

    def retrieve(limit):
        result = prepare_query_context(
            store,
            query=query,
            project_path=env.project,
            client_scope=TrustedClientScope(mode="unscoped_only"),
            evaluation_time=AT,
            retrieval_max_bytes=limit,
        )["retrieval"]
        wire = result["text"].encode()
        assert len(wire) == result["utf8_bytes"] <= limit
        return wire, result

    full, reference = retrieve(8192)
    whole, = json.loads(full)["entries"]
    assert whole["source"]["node_id"] == node
    assert whole["text"].encode() == raw
    assert len(reference["included"]) == 1

    wire, result = retrieve(len(full) - 1)
    if expected is None:
        assert wire == b""
        assert not result["included"]
        assert [item["reason"] for item in result["omissions"]] == ["budget"]
        return

    entry, = json.loads(wire)["entries"]
    citation, = result["included"]
    assert citation["node_id"] == entry["source"]["node_id"] == node
    literal = expected.encode()
    start = raw.index(literal)
    assert entry["text"] == expected
    assert entry["span"] == {
        "start_byte": start,
        "end_byte": start + len(literal),
        "sha256": sha256(literal).hexdigest(),
    }
    assert (citation["start_byte"], citation["end_byte"]) == (start, start + len(literal))


@pytest.mark.parametrize("seed", range(10))
def test_tide_pool_paragraphs(env, seed):
    rng = Random(seed)
    ls = "\u2028"
    ordinary = ("\n", "\r", "\r\n")[seed % 3]
    prefix = '"Rock pool ' + "🌊é" * rng.randint(1, 12) + '"'
    suffix = '"Shells ' + "🐚" * rng.randint(1, 12) + '"'
    cases = [
        ("kelp", f"kelp{ls}{ls}x", "kelp"),
        ("roe", f"roe{ls}{ls}x", "roe"),
        ("coral", f"coral{ls}x", None),
        ("wrack", "é" + ls * 2 + "." * 767 + "wrack", "wrack"),
    ]
    for query, gap in [
        ("urchin", ls * 2),
        ("limpet", ordinary * 2),
        ("anemone", ls + " \t" + ordinary),
    ]:
        middle = f'"A {query} shelters in a crevice."'
        cases.append((query, gap.join([prefix, middle, suffix]), middle))

    pending = []
    for query, body, expected in cases:
        node = env.source(body, verified=True, project_scope=True)
        pending.append((node, query, expected))
        if len(pending) == 3:
            for case in pending:
                _check(env, *case)
    for case in pending:
        _check(env, *case)
