"""Bounded standalone retrieval from verified local documents."""

import json
from hashlib import sha256
from random import Random

import pytest

from kindex.query_context import TrustedClientScope, prepare_query_context
from query_context.conftest import AT, env, isolated  # noqa: F401


def _check(env, query, node, prefix, paragraph, budget):
    result = prepare_query_context(
        env.ro(), query=query, top_k=1, project_path=env.project,
        client_scope=TrustedClientScope(mode="unscoped_only"),
        evaluation_time=AT, retrieval_max_bytes=budget,
    )["retrieval"]
    wire = result["text"].encode()
    assert 0 < len(wire) == result["utf8_bytes"] <= budget
    entry, = json.loads(wire)["entries"]
    assert entry["source"]["node_id"] == node
    assert entry["text"] == paragraph
    start = len(prefix.encode())
    end = start + len(paragraph.encode())
    digest = sha256(paragraph.encode()).hexdigest()
    assert entry["span"] == {"start_byte": start, "end_byte": end, "sha256": digest}
    assert result["included"] == [{
        **entry["source"], "evidence_id": None, "native_rank": entry["native_rank"],
        "start_byte": start, "end_byte": end, "span_sha256": digest,
    }]
    return entry


@pytest.mark.parametrize("separator", ["\x85", "\n"], ids=["nel", "lf"])
@pytest.mark.parametrize("budget", [2200, 4096])
def test_reef_envelope(env, separator, budget):
    node = env.source("reef lantern" + separator * 2 + "x" * 3000)
    _check(env, "reef", node, "", "reef lantern", budget)


def test_mixed_tail(env):
    prefix = "p" * 300 + "\u2028" * 2 + "a" * 100 + "\x85" * 2 + "." * 1432
    node = env.source(prefix + "reef", title="Tail")
    _check(env, "reef", node, prefix, "reef", 1900)


@pytest.mark.parametrize("seed", range(10))
def test_overlapping_note_groups(env, seed):
    rng = Random(seed)
    notes = {}
    for word, gap in zip(("reef", "shoal", "bay", "cove", "cape"),
                         ("\x85\x85", "\n\n", "\x85 \t\r\n", "\r\n\r\n", "\n\x85")):
        prefix = "波" * rng.randint(1, 20) + gap
        paragraph = word + " lantern"
        suffix = gap + "x" * 3000
        node = env.source(prefix + paragraph + suffix)
        notes[word] = (node, prefix, paragraph)

    def group(words):
        return {word: _check(env, word, *notes[word], 2200) for word in words}

    west = ("reef", "shoal", "bay")
    east = ("bay", "cove", "cape")
    before = group(west)
    neighbors = group(east)
    assert before["bay"] == neighbors["bay"]

    node, prefix, _ = notes["reef"]
    notes["reef"] = (node, prefix, "reef beacon")
    env.rw.update_node(node, content=prefix + "reef beacon\x85\x85" + "x" * 3000)
    env.rw.verify_node(node, verified_by="fixture reviewer", prov_method="comparison",
                       verified_at="2025-01-04T00:00:00Z", valid_at="2025-01-03T00:00:00Z")
    after = group(west)
    assert after["reef"]["source"]["source_sha256"] != before["reef"]["source"]["source_sha256"]
    assert after["shoal"] == before["shoal"]
    assert group(east) == neighbors
