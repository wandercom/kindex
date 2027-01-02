"""Paragraph boundaries in byte-budgeted, read-only query retrieval."""

import json
from hashlib import sha256
from random import Random

import pytest

from query_context.conftest import env, isolated  # noqa: F401
from query_context.constants import AT
from kindex.query_context import TrustedClientScope, prepare_query_context


def _check_budgets(env, body, excerpt, start=0):
    env.source(body, verified=True)
    store = env.ro()

    def retrieve(limit, expected, offset=0):
        result = prepare_query_context(
            store, query="ash", project_path=env.project,
            client_scope=TrustedClientScope(mode="unscoped_only"),
            evaluation_time=AT, retrieval_max_bytes=limit,
        )["retrieval"]
        wire = result["text"].encode()
        assert result["utf8_bytes"] == len(wire) <= limit
        assert result["text_sha256"] == sha256(wire).hexdigest()
        if expected is None:
            assert wire == b""
        else:
            entry, = json.loads(wire)["entries"]
            literal = expected.encode()
            assert entry["text"] == expected
            assert entry["source"]["source_sha256"] == sha256(body.encode()).hexdigest()
            assert entry["span"] == {
                "start_byte": offset,
                "end_byte": offset + len(literal),
                "sha256": sha256(literal).hexdigest(),
            }
        return wire

    full = retrieve(4096, body)
    assert retrieve(len(full), body) == full
    retrieve(0, None)
    retrieve(len(full) - 1, excerpt, start)


@pytest.mark.parametrize("ending", ["\r", "\n", "\r\n"], ids=["cr", "lf", "crlf"])
def test_blank_line(env, ending):
    _check_budgets(env, "ash" + ending * 2 + "a", "ash")


def test_single_crlf_keeps_paragraph_together(env):
    _check_budgets(env, "ash\r\na", None)


@pytest.mark.parametrize("seed", range(10))
def test_repeated_headings_preserve_offsets(env, seed):
    rng = Random(seed)
    ending = ("\r", "\n", "\r\n")[seed % 3]
    heading = "# Grove" + ending
    prefix = heading + "café " * rng.randint(1, 20) + ending * 2
    match = heading + "ash " + "leaf" * (seed + 1)
    suffix = ending * 2 + heading + "oak " * rng.randint(1, 40)
    _check_budgets(env, prefix + match + suffix, match, len(prefix.encode()))


@pytest.mark.parametrize("split", [1, 2])
def test_cr_break_keeps_query_token_across_window_cutoff(env, split):
    prefix = "oak\r\r" + "é ".ljust(767 - split)
    match = "ASH grove"
    assert len(prefix.encode()) == 5 + 768 - split
    _check_budgets(env, prefix + match, match, len(prefix.encode()))


@pytest.mark.parametrize("ending", ["", "\r", "\n", "\r\n"], ids=["plain", "cr", "lf", "crlf"])
def test_split_match_does_not_shift_later_plain_text_windows(env, ending):
    body = "oak " * 191 + "in " + "ash " + "elm " * 191 + " ash"
    if ending:
        prefix = "oak " * 191 + "in"[:4 - 2 * len(ending)] + ending * 2
        assert len(prefix.encode()) == 768
        body = prefix + body
    env.source(body, verified=True)
    store = env.ro()

    def retrieve(limit):
        return prepare_query_context(
            store, query="ash", project_path=env.project,
            client_scope=TrustedClientScope(mode="unscoped_only"),
            evaluation_time=AT, retrieval_max_bytes=limit,
        )["retrieval"]

    full = retrieve(8192 if ending else 4096)
    entry, = json.loads(full["text"])["entries"]
    assert entry["text"] == body
    # Each escaped line-ending byte takes one extra byte on the wire.
    start = 2304 if ending else 1536
    budget = len(full["text"].encode()) - start - 2 * len(ending) + 3
    result = retrieve(budget)
    assert result["utf8_bytes"] == len(result["text"].encode()) == budget
    entry, = json.loads(result["text"])["entries"]
    assert entry["text"] == "ash"
    assert entry["span"] == {
        "start_byte": start, "end_byte": start + 3, "sha256": sha256(b"ash").hexdigest(),
    }
    assert retrieve(budget - 1)["text"] == ""


@pytest.mark.parametrize("ending", ["\r", "\n", "\r\n"], ids=["cr", "lf", "crlf"])
def test_split_token_preserves_fitting_adjacent_match(env, ending):
    prefix = "oak " * 191 + "in"[:4 - 2 * len(ending)] + ending * 2
    body = prefix + "oak " * 191 + "in " + "ash ash"
    assert body.encode()[1536:] == b"sh ash"
    env.source(body, verified=True)
    store = env.ro()

    def retrieve(limit):
        return prepare_query_context(
            store, query="ash", project_path=env.project,
            client_scope=TrustedClientScope(mode="unscoped_only"),
            evaluation_time=AT, retrieval_max_bytes=limit,
        )["retrieval"]

    full = retrieve(4096)
    # Remove the escaped prefix and account for start_byte growing from 0 to 1536.
    budget = len(full["text"].encode()) - 1536 - 2 * len(ending) + 3
    result = retrieve(budget)
    wire = result["text"].encode()
    assert result["utf8_bytes"] == len(wire) == budget
    assert result["text_sha256"] == sha256(wire).hexdigest()
    entry, = json.loads(wire)["entries"]
    assert entry["text"] == "sh ash"
    assert entry["span"] == {
        "start_byte": 1536, "end_byte": 1542, "sha256": sha256(b"sh ash").hexdigest(),
    }
    assert retrieve(budget - 1)["text"] == ""
