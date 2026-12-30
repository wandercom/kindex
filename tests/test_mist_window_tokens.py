"""Regression coverage for complete source tokens in read-only excerpts."""

import hashlib
import json
import random

import pytest

from kindex.query_context import TrustedClientScope, prepare_query_context
from query_context.conftest import env, isolated  # noqa: F401


def add_page(env, body, title="Weather observations"):
    node = env.rw.add_node(
        title, content=body, node_type="document", queue_embedding=False,
        extra={"project_path": env.project}, prov_who=["fixture author"],
        prov_activity="transcription", prov_source="fixture://weather",
        prov_when="2025-01-01T00:00:00Z",
    )
    env.rw.verify_node(
        node, verified_by="fixture reviewer", prov_method="literal comparison",
        verified_at="2025-01-02T00:00:00Z", valid_at="2025-01-01T00:00:00Z",
    )
    return node


def check_citations(env, query, pages, budget=4096):
    retrieval = prepare_query_context(
        env.ro(), query=query, project_path=env.project,
        client_scope=TrustedClientScope(mode="unscoped_only"),
        evaluation_time="2030-01-02T12:00:00Z", retrieval_max_bytes=budget,
    )["retrieval"]
    assert len(retrieval["text"].encode()) <= budget
    entries = json.loads(retrieval["text"])["entries"]
    assert {entry["source"]["node_id"] for entry in entries} == set(pages)
    for node, (body, literals) in pages.items():
        raw = body.encode()
        selected = [e for e in entries if e["source"]["node_id"] == node]
        assert [e["text"] for e in selected] == literals
        cursor = 0
        for entry in selected:
            piece = entry["text"].encode()
            start = raw.index(piece, cursor)
            cursor = start + len(piece)
            assert entry["span"] == {
                "start_byte": start, "end_byte": cursor,
                "sha256": hashlib.sha256(piece).hexdigest(),
            }


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("staged", [False, True])
def test_same_title_pages(env, seed, staged):
    rng = random.Random(seed)
    pages = {}
    for number in (1, 2):
        offset = rng.choice([763, 764, 765])
        prefix = f"Page {number}. ".ljust(offset, ".")
        literals = ["rain falls.", "rain fades."]
        body = prefix + "raincoat.\n\nrain falls.\n\nrain fades.\n\n" + "cloud " * 3000
        pages[add_page(env, body)] = (body, literals)
        if staged and number == 1:
            check_citations(env, "rain", pages)
    check_citations(env, "rain", pages, 16384)


@pytest.mark.parametrize("query,offset,word,literals", [
    ("rain", 764, "raincoat", ["rain falls.", "rain fades."]),
    ("snow", 764, "snowcoat", ["snow drifts.", "snow melts."]),
    ("rain", 764, "downrain", ["rain starts.", "rain stops."]),
    ("strasse", 761, "Straßen", ["Straße links.", "STRASSE rechts."]),
])
def test_clipped_words(env, query, offset, word, literals):
    prefix = "Page 1. ".ljust(offset, ".")
    body = "\n\n".join([prefix + word + ".", *literals, "cloud " * 3000])
    check_citations(env, query, {add_page(env, body): (body, literals)})


def test_consecutive_shifts_after_bare_cr(env):
    first = "ash" + "." * 764
    body = "Page 1.\r\r" + "." * 767 + first + "ash." + "cloud " * 3000
    node = add_page(env, body, title="ash sh")
    check_citations(env, "ash sh", {node: (body, [first, "ash"])}, 16384)
