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
