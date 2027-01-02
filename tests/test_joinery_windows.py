"""Literal paragraph selection at the serialized UTF-8 budget boundary."""

import json
from hashlib import sha256
from random import Random

import pytest

from kindex import evidence
from kindex.config import Config, bound_root
from kindex.query_context import TrustedClientScope, prepare_query_context
from kindex.store import Store
from query_context.conftest import AT, env, isolated  # noqa: F401


@pytest.mark.parametrize("staged", [False, True], ids=["continuous", "reopened"])
@pytest.mark.parametrize(
    "width,tail",
    [(3, "x"), (3, "雪"), (3, "🪵"), (3, "é"), (3, "é"),
     (765, "雪"), (766, "雪"), (767, "é"), (767, "🪵"), (768, "🪵")],
)
def test_blank_line_windows(tmp_path, staged, width, tail):
    project = str(tmp_path.resolve())
    prefix = "oak".ljust(width, ".")
    first = prefix if width == 3 else prefix + tail
    expected = first if len(first.encode()) <= 768 else prefix
    with bound_root(tmp_path):
        for variant, space in enumerate((" ", "\u00a0")):
            body = first + "\n" + space + "\n" + tail
            cfg = Config(data_dir=str(tmp_path / str(variant)), embedding={"provider": "none"},
                         llm={"enabled": False})
            cfg._project_path = tmp_path
            rw = Store(cfg, manage_project_storage=False)
            try:
                nid = rw.add_node(
                    "Timber", node_type="document", content=body, node_id="timber",
                    extra={"project_path": project}, queue_embedding=False,
                    prov_who=["fixture"], prov_activity="transcription",
                    prov_source="fixture://timber", prov_when="2025-01-01T00:00:00Z",
                )
                if staged:
                    rw.close()
                    rw = Store(cfg, manage_project_storage=False)
                rw.verify_node(nid, verified_by="reviewer", prov_method="comparison",
                               verified_at="2025-01-02T00:00:00Z", valid_at="2025-01-01T00:00:00Z")
                snap = evidence.source_snapshot(rw, nid, project_path=project)
                identity = dict(node_id=nid, graph_id=rw.graph_id,
                                source_sha256=sha256(body.encode()).hexdigest(),
                                metadata_sha256=snap["metadata_sha256"])
            finally:
                rw.close()

            ro = Store(cfg, read_only=True, migrate=False, manage_project_storage=False)
            try:
                def check(limit, literal):
                    result = prepare_query_context(
                        ro, query="oak", project_path=project, retrieval_max_bytes=limit,
                        client_scope=TrustedClientScope(mode="unscoped_only"),
                        evaluation_time="2030-01-02T12:00:00Z",
                    )["retrieval"]
                    size = len(result["text"].encode())
                    assert size == result["utf8_bytes"] <= limit
                    entry, = json.loads(result["text"])["entries"]
                    assert entry["source"] == identity
                    assert entry["text"] == literal
                    assert entry["span"] == dict(start_byte=0, end_byte=len(literal.encode()),
                                                 sha256=sha256(literal.encode()).hexdigest())
                    return size

                full = check(16384, body)
                if variant == 0:
                    control = full
                # JSON escapes NBSP as six ASCII bytes. The raw end offset
                # also gains a digit when the extra UTF-8 byte crosses 9.
                end = len(body.encode())
                assert full == control + 5 * variant + len(str(end)) - len(str(end - variant))
                check(full, body)
                check(full - 1, expected)
                check(control - 1, expected)
                check(control, expected if variant else body)
            finally:
                ro.close()


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("staged", [False, True])
def test_offset_after_wide_prefix(env, seed, staged):
    rng = Random(seed)
    prefix = "雪" * rng.randint(1, 8)
    pending = []

    def check(node, query, start):
        store = env.ro()

        def retrieve(limit):
            result = prepare_query_context(
                store, query=query, project_path=env.project, evaluation_time=AT,
                client_scope=TrustedClientScope(mode="unscoped_only"),
                retrieval_max_bytes=limit,
            )["retrieval"]
            wire = result["text"].encode()
            assert len(wire) == result["utf8_bytes"] <= limit
            return wire

        full = retrieve(16384)
        whole, = json.loads(full)["entries"]
        assert whole["text"] == env.source_data[node]
        assert whole["source"]["node_id"] == node
        wire = retrieve(len(full) - 1)
        if start is None:
            assert not wire
            return
        entry, = json.loads(wire)["entries"]
        assert entry["source"] == whole["source"]
        assert entry["text"] == query
        assert entry["span"] == {
            "start_byte": start, "end_byte": start + len(query.encode()),
            "sha256": sha256(query.encode()).hexdigest(),
        }
        assert retrieve(len(wire)) == wire
        assert not retrieve(len(wire) - 1)

    for query, gap in [
        ("cedar", "\r\n \r\n"),
        ("birch", "\r\n\u00a0\r\n"),
        ("spruce", "\r\n\t\u202f\u00a0\n"),
        ("willow", "\r\n\u2007\u2028"),
        ("ash", "\n.\n"),
        ("maple", "\r\n\u00a0"),
    ]:
        head = prefix + gap
        node = env.source(head + query)
        pending.append((node, query, None if query in {"maple", "ash"} else len(head.encode())))
        if staged and len(pending) == 2:
            for case in pending:
                check(*case)
    for case in pending:
        check(*case)


@pytest.mark.parametrize("second_match", [False, True])
def test_shifted_cutoff_backfill(env, second_match):
    gap = "\n\u00a0\n"
    # A paragraph reset at byte 12 puts the next cutoff at 780.
    prefix = "a" * 8 + gap + "." * 756
    assert len(prefix.encode()) == 768
    literal = "oak" if not second_match else "oak " + "." * 10 + " elm"
    body = prefix + literal + ("" if second_match else gap + "elm")
    node = env.source(body)
    store = env.ro()

    def retrieve(limit):
        result = prepare_query_context(
            store, query="oak elm" if second_match else "oak",
            project_path=env.project, evaluation_time=AT,
            client_scope=TrustedClientScope(mode="unscoped_only"),
            retrieval_max_bytes=limit,
        )["retrieval"]
        wire = result["text"].encode()
        assert len(wire) == result["utf8_bytes"] <= limit
        return wire

    full = retrieve(8192)
    envelope = json.loads(full)
    entry, = envelope["entries"]
    assert entry["source"]["node_id"] == node
    assert entry["text"] == body
    entry["text"] = literal
    entry["span"] = {
        "start_byte": 768, "end_byte": 768 + len(literal.encode()),
        "sha256": sha256(literal.encode()).hexdigest(),
    }
    # Both end offsets have three digits. The start grows from 0 to 768.
    budget = len(full) - len(json.dumps(body)) + len(json.dumps(literal)) + 2
    assert json.loads(retrieve(budget) or b"{}") == envelope
    smaller = retrieve(budget - 1)
    if second_match:
        assert json.loads(smaller)["entries"][0]["text"] == ".. elm"
    else:
        assert not smaller


def test_equal_score_backfill_prefers_earlier_offset(env):
    gap = "\n\u00a0\n"
    body = "a" * 8 + gap + "." * 756 + "oak" + gap + "oak"
    node = env.source(body)
    store = env.ro()

    def retrieve(limit):
        result = prepare_query_context(
            store, query="oak", project_path=env.project, evaluation_time=AT,
            client_scope=TrustedClientScope(mode="unscoped_only"),
            retrieval_max_bytes=limit,
        )["retrieval"]
        wire = result["text"].encode()
        assert len(wire) == result["utf8_bytes"] <= limit
        return wire

    full = retrieve(8192)
    whole, = json.loads(full)["entries"]
    assert whole["source"]["node_id"] == node
    # Both short matches cost the same, including three-digit byte offsets.
    budget = len(full) - len(json.dumps(body)) + len(json.dumps("oak")) + 2
    wire = retrieve(budget)
    assert len(wire) == budget
    entry, = json.loads(wire)["entries"]
    assert entry["source"] == whole["source"]
    assert entry["text"] == "oak"
    assert entry["span"] == {
        "start_byte": 768, "end_byte": 771, "sha256": sha256(b"oak").hexdigest(),
    }
    assert not retrieve(budget - 1)
