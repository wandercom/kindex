"""Coder regressions on synthetic graphs. Replay is never evidence of use or consent."""
from __future__ import annotations

import asyncio
import hashlib
import json
import subprocess
import sys
from contextlib import closing
from datetime import datetime

import pytest

from kindex.config import Config
from kindex.evidence import retain_evidence, source_snapshot
from kindex.query_context import (
    TrustedClientScope,
    open_query_store,
    prepare_query_context,
)
from kindex.retrieve import hybrid_search
from kindex.sessions import start_tag
from kindex.store import StaleReviewError, Store

NOW = "2026-08-18T12:00:00Z"
LATER = "2026-08-19T12:00:00Z"
PIN = "00000000-0000-0000-0000-000000000000"


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


@pytest.fixture
def graph(tmp_path):
    with closing(Store(Config(data_dir=str(tmp_path / "graph")))) as writer:
        for node_id, text in (("target", "port 80"), ("source", "port 443"),
                              ("decoy", "port 21"), ("other", "unrelated")):
            writer.add_node("Port" if node_id != "other" else "target", text,
                            node_id=node_id, queue_embedding=False)
            writer.verify_node(node_id, verified_by="fixture", prov_method="test",
                               verified_at=NOW)
        candidate = writer.add_capture_candidate(
            title="Corrected port", content="port 443", source_digest=digest("port 443"),
            now=NOW, ttl_days=1)
        # Make an accidental access write observable despite the Store throttle.
        writer.conn.execute("UPDATE nodes SET last_accessed='2000-01-01T00:00:00'")
        writer.conn.commit()
        request = {"candidate_id": candidate, "target_node_id": "target",
                   "evidence_node_ids": ["source"], "evaluation_time": NOW, "replay_id": "case-1"}
        with closing(open_query_store(writer.config)) as reader:
            yield writer, reader, request


def replay(reader, request, **changes):
    from kindex.proposal_replay import replay_proposal

    return replay_proposal(reader, **{**request, **changes})


def test_maintenance_by_stable_id_does_not_count_as_use(graph):
    writer, reader, request = graph
    before = list(writer.conn.iterdump())
    assert writer.peek_node("target")["content"] == "port 80"
    assert writer.resolve_suggestion_node("Port", "node_id") is None
    assert writer.candidate_review_token(request["candidate_id"])
    assert writer.peek_node("source") == reader.peek_nodes(["source"])["source"]
    assert list(writer.conn.iterdump()) == before


def test_replay_is_exact_repeatable_and_inert(graph, monkeypatch):
    """A maintenance read must never train ranking or make the proposal current."""
    writer, reader, request = graph
    writer.deposit_pheromone("target", context="test")
    writer.deposit_coactivation("target", "source")

    def ranking():
        return hybrid_search(reader, "port", trusted_only=True, use_vectors=False,
                             evaluation_time=NOW, recency_time=datetime(2026, 8, 18, 12))

    ranked = ranking()
    assert {row["id"] for row in ranked} == {"source", "target", "decoy"}
    before = list(writer.conn.iterdump())

    def forbidden(*args, **kwargs):
        pytest.fail("shadow tried to resolve by title, search, touch or promote")

    for name in ("get_node", "get_node_by_title", "_rows_matching_title", "_rows_same_title",
                 "fts_search", "accept_capture_candidate"):
        monkeypatch.setattr(reader, name, forbidden)
    result = replay(reader, request)
    assert result["outcome"] == "changed"
    assert result["baseline"]["id"] == "target"
    assert result["baseline"]["body_sha256"] == digest("port 80")
    assert result["proposed"]["body_sha256"] == digest("port 443")
    assert result["proposed"]["status"] == "pending"
    assert result["baseline"]["matching_evidence_ids"] == []
    assert result["proposed"]["matching_evidence_ids"] == ["source"]
    assert result["evidence"][0]["id"] == "source"
    assert result["authoritative"] is False and result["use"] == "not_observed"
    assert "review_token" not in json.dumps(result) and "port 443" not in json.dumps(result)
    receipt = result["receipt"]
    assert receipt["graph_id"] == writer.graph_id and receipt["replay_id"] == "case-1"
    assert receipt["evaluation_time"] == NOW
    assert result == replay(reader, request, evaluation_time="2026-08-18T07:00:00-05:00",
                            expected_receipt_sha256=receipt["sha256"])
    assert reader.conn.total_changes == 0 and not reader.conn.in_transaction
    assert list(writer.conn.iterdump()) == before
    assert replay(reader, request, target_node_id="source")["outcome"] == "unchanged"
    missing = replay(reader, request, target_node_id="Port")
    assert missing["outcome"] == "missing" and missing["receipt"] is None
    assert missing["replay_id"] == "case-1" and missing["evaluation_time"] == NOW
    assert replay(reader, request, evidence_node_ids=["Port"])["outcome"] == "missing"
    assert replay(reader, request, candidate_id="Corrected port")["outcome"] == "missing"
    monkeypatch.undo()
    assert ranking() == ranked
    assert list(writer.conn.iterdump()) == before


def test_use_and_independent_review_are_separate_positive_controls(graph):
    writer, reader, request = graph
    candidate = request["candidate_id"]
    shadow = replay(reader, request)
    with pytest.raises(StaleReviewError):
        writer.accept_capture_candidate(candidate, review_token=shadow["receipt"]["sha256"],
                                        reviewed_by="fixture", prov_method="test", now=NOW)
    assert writer.get_capture_candidate(candidate)["status"] == "pending"
    writer.get_node("target")
    assert writer.peek_node("target")["last_accessed"] != "2000-01-01T00:00:00"
    assert writer.peek_node("decoy")["last_accessed"] == "2000-01-01T00:00:00"
    assert replay(reader, request) == shadow
    accepted = writer.accept_capture_candidate(
        candidate, review_token=writer.candidate_review_token(candidate),
        reviewed_by="fixture", prov_method="test", now=NOW)
    assert writer.peek_node(accepted["created_node_id"])["content"] == "port 443"
    closed = replay(reader, request)
    assert closed["outcome"] == "stale" and closed["receipt"] is None
    assert writer.peek_node("target")["content"] == "port 80"


@pytest.mark.parametrize(("replay_id", "canonical_id"), [
    ("case-1", "case-1"),
    ("A&B", r"A\u0026B"),
    ("left<right", r"left\u003cright"),
    ("left>right", r"left\u003eright"),
])
def test_receipt_binds_exact_proposal_target_evidence_and_request(graph, replay_id, canonical_id):
    writer, reader, request = graph
    request = {**request, "replay_id": replay_id}
    original = replay(reader, request)
    receipt = original["receipt"]
    assert receipt["payload_digest"] == writer.get_capture_candidate(request["candidate_id"])["payload_digest"]
    assert receipt["source_digest"] == digest("port 443")
    unsigned = json.loads(json.dumps(original))
    del unsigned["receipt"]["sha256"]
    # The native receipt hashes compact, sorted ASCII JSON with markup characters
    # escaped losslessly. Both occurrences of this fixture ID must be bound.
    assert original["replay_id"] == receipt["replay_id"] == replay_id
    plain = json.dumps(unsigned, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                       allow_nan=False)
    literal = f'"replay_id":{json.dumps(replay_id)}'
    assert plain.count(literal) == 2
    canonical = plain.replace(literal, f'"replay_id":"{canonical_id}"')
    assert json.loads(canonical) == unsigned
    expected = digest(canonical)
    assert receipt["sha256"] == expected
    assert replay(reader, request, expected_receipt_sha256=expected) == original
    for changes in ({"replay_id": "case-2"}, {"target_node_id": "decoy"},
                    {"evaluation_time": "2026-08-18T12:00:00.000001Z"},
                    {"evidence_node_ids": ["decoy"]}):
        changed = replay(reader, request, **changes)
        assert changed["receipt"]["sha256"] != receipt["sha256"]
        stale = replay(reader, request, **changes, expected_receipt_sha256=receipt["sha256"])
        assert stale["outcome"] == "stale" and stale["receipt"] is None

    # A same-title decoy cannot even change the review binding. An evidence
    # change at the same timestamp and with the same ID must change it.
    writer.update_node("decoy", content="port 443")
    writer.add_edge("target", "decoy", "relates_to", bidirectional=False)
    assert replay(reader, request) == original
    writer.conn.execute("UPDATE nodes SET content='port 443 ' WHERE id='source'")
    writer.conn.commit()
    changed = replay(reader, request)
    assert changed["evidence"][0]["version_sha256"] != original["evidence"][0]["version_sha256"]
    updated = changed["receipt"]
    assert updated["evidence_sha256"] != receipt["evidence_sha256"]
    assert updated["proposal_sha256"] == receipt["proposal_sha256"]
    assert replay(reader, request, expected_receipt_sha256=receipt["sha256"])["outcome"] == "stale"
    writer.conn.execute("UPDATE capture_candidates SET source_digest=?", ("e" * 64,))
    writer.conn.commit()
    assert replay(reader, request)["receipt"]["proposal_sha256"] != updated["proposal_sha256"]
    writer.conn.execute("UPDATE capture_candidates SET content='tampered'")
    writer.conn.commit()
    stale = replay(reader, request)
    assert stale["reason"] == "payload_changed" and stale["receipt"] is None


def test_explicit_time_conflicts_and_unknowns(graph):
    writer, reader, request = graph
    assert replay(reader, request, evaluation_time=LATER)["outcome"] == "stale"
    assert replay(reader, request, evaluation_time="2026-08-19T11:59:59.999999Z")["outcome"] == "changed"
    writer.add_edge("source", "target", "contradicts", bidirectional=False)
    result = replay(reader, request)
    assert result["baseline"]["status"] == result["evidence"][0]["status"] == "conflict"
    assert result["outcome"] == "conflict"
    writer.conn.execute("UPDATE edges SET updated_at=? WHERE type='contradicts'", (LATER,))
    writer.conn.commit()
    replaced = replay(reader, request)
    assert replaced["outcome"] == "conflict"
    assert replaced["receipt"]["evidence_sha256"] != result["receipt"]["evidence_sha256"]
    writer.verify_node("source", verified_at=NOW, verified_by="fixture", prov_method="test",
                       invalid_at=NOW)
    stale = replay(reader, request)
    assert stale["baseline"]["status"] == "current"
    assert stale["outcome"] == "stale" and stale["reason"] == "invalidated"
    writer.add_node("Port", "port 80", node_id="unverified")
    unknown = replay(reader, request, evidence_node_ids=["unverified"])
    assert unknown["outcome"] == "unknown" and unknown["receipt"] is None
    assert writer.get_capture_candidate(request["candidate_id"])["status"] == "pending"


@pytest.mark.parametrize(("extra", "status", "reason"), [
    ({"expires": "2026-08-18"}, "current", "trusted"),
    ({"expires": "2026-08-17"}, "stale", "expired"),
    ({"expires": "invalid"}, "unknown", "unavailable_node"),
    ({"superseded_by": "decoy"}, "stale", "superseded"),
    ({"referent_stale": True}, "stale", "stale_referent"),
    ({"project_path": "/another-synthetic-project"}, "unknown", "unavailable_node"),
])
def test_source_status_at_explicit_time_never_follows_a_redirect(graph, extra, status, reason):
    writer, reader, request = graph
    writer.update_node("source", extra=extra)
    before = list(writer.conn.iterdump())
    observed = replay(reader, request)["evidence"][0]
    assert (observed["id"], observed["status"], observed["reason"]) == ("source", status, reason)
    assert list(writer.conn.iterdump()) == before


def test_only_a_consistent_candidate_can_be_compared(graph):
    writer, reader, request = graph
    writer.conn.execute("UPDATE capture_candidates SET status='conflicted'")
    writer.conn.commit()
    assert replay(reader, request)["outcome"] == "conflict"
    writer.conn.execute("UPDATE capture_candidates SET status='pending'")
    identifier = request["candidate_id"]
    malformed = writer.get_capture_candidate(identifier)
    malformed["connections"] = [{"from_title": "Port", "to_title": "Port"}]
    writer.conn.execute("UPDATE capture_candidates SET connections=?, payload_digest=?",
                        (json.dumps(malformed["connections"]), writer._candidate_payload_digest(malformed)))
    writer.conn.commit()
    assert replay(reader, request)["reason"] == "invalid_connections"
    writer.conn.execute("UPDATE capture_candidates SET domains='broken'")
    writer.conn.commit()
    assert replay(reader, request)["reason"] == "invalid_candidate"
    writer.conn.execute("UPDATE capture_candidates SET domains='[]', source_digest='broken'")
    writer.conn.commit()
    assert replay(reader, request)["reason"] == "invalid_digest"
    writer.conn.execute("UPDATE capture_candidates SET content=?", ("x" * 262144,))
    writer.conn.commit()
    assert replay(reader, request)["reason"] == "candidate_limit"
    writer.conn.execute("UPDATE capture_candidates SET content='password=fixture-only'")
    writer.conn.commit()
    masked = replay(reader, request)
    assert masked["reason"] == "unavailable_candidate" and "fixture-only" not in json.dumps(masked)


def test_snapshot_owned_by_caller_and_interleaved_writer(graph, monkeypatch, tmp_path):
    writer, reader, request = graph
    request["project_path"] = str(tmp_path)
    writer.update_node("target", extra={"project_path": str(tmp_path)})
    before = replay(reader, request)
    peek = reader.peek_nodes

    def concurrent_update(ids):
        writer.update_node("source", content="new body")
        return peek(ids)

    monkeypatch.setattr(reader, "peek_nodes", concurrent_update)
    assert replay(reader, request) == before
    assert not reader.conn.in_transaction
    monkeypatch.setattr(reader, "peek_nodes", peek)
    reader.conn.execute("BEGIN")
    context = prepare_query_context(reader, query="port", evaluation_time=NOW,
                                    client_scope=TrustedClientScope(mode="unscoped_only"),
                                    project_path=str(tmp_path))
    candidate, = context["retrieval"]["candidates"]
    assert candidate["node_id"] == "target"
    newer = replay(reader, request)
    assert newer != before and reader.conn.in_transaction
    writer.update_node("target", content="port 443")
    assert replay(reader, request) == newer
    assert newer["baseline"]["body_sha256"] == candidate["source_sha256"]
    assert reader.conn.in_transaction
    reader.conn.rollback()
    assert replay(reader, request)["outcome"] == "unchanged"


def test_receipt_is_graph_and_client_specific_and_cannot_mask_missing_input(graph):
    writer, reader, request = graph
    receipt = replay(reader, request)["receipt"]["sha256"]
    client = TrustedClientScope(mode="client", client="claude")
    scoped = replay(reader, request, client_scope=client, expected_receipt_sha256=receipt)
    assert scoped["reason"] == "review_mismatch" and scoped["receipt"] is None
    writer.conn.execute("UPDATE meta SET value=? WHERE key='graph_id'", (PIN,))
    writer.conn.commit()
    assert replay(reader, request, expected_receipt_sha256=receipt)["reason"] == "review_mismatch"
    missing = replay(reader, request, target_node_id="Port", expected_receipt_sha256=receipt)
    assert missing["reason"] == "review_mismatch" and missing["baseline"]["status"] == "missing"
    reader.conn.execute("PRAGMA query_only=OFF")
    with pytest.raises(ValueError, match="query-only"):
        replay(reader, request)


@pytest.mark.parametrize("change", [
    {"candidate_id": ""}, {"replay_id": " "}, {"target_node_id": True},
    {"evaluation_time": "2026-08-18T12:00:00"}, {"evaluation_time": None},
    {"evaluation_time": "0001-01-01T00:00:00+23:00"}, {"project_path": ""},
    {"evidence_node_ids": []}, {"evidence_node_ids": ["same", "same"]},
    {"evidence_node_ids": ["a" * 257]}, {"evidence_node_ids": list(map(str, range(13)))},
    {"expected_receipt_sha256": "bad"}, {"evidence_session_id": "session"},
    {"evidence_ids": [PIN]}, {"evidence_session_id": "session", "evidence_ids": ["bad"]},
    {"evidence_session_id": "session", "evidence_ids": [PIN], "evidence_node_ids": [PIN]},
])
def test_invalid_inputs_and_writable_store_are_refused(graph, change):
    writer, reader, request = graph
    with pytest.raises(ValueError):
        replay(reader, request, **change)
    with pytest.raises(ValueError, match="read-only"):
        replay(writer, request)
    assert not reader.conn.in_transaction


def test_retained_evidence_is_bound_to_exact_session_node_and_span(graph, tmp_path):
    writer, reader, request = graph
    project = str(tmp_path)
    session = start_tag(writer, "example", project_path=project)
    writer.update_node("source", content="Δ port 443!", extra={"project_path": project})
    snap = source_snapshot(writer, "source", project_path=project)
    capture = retain_evidence(
        writer, session_id=session, project_path=project, source_ref=snap["source_ref"],
        expected_source_sha256=snap["source_sha256"], expected_metadata_sha256=snap["metadata_sha256"],
        start_byte=3, end_byte=11, operation_id="control",
    )["record"]
    pin = capture["evidence_id"]
    request.update(project_path=project, evidence_session_id=session, evidence_ids=[pin])
    before = list(writer.conn.iterdump())
    result = replay(reader, request)
    assert result["proposed"]["matching_evidence_ids"] == [pin]
    assert result["evidence"][1]["version_sha256"] == capture["record_sha256"]
    assert replay(reader, request, evidence_session_id="example")["outcome"] == "missing"
    assert replay(reader, request, evidence_node_ids=["decoy"])["outcome"] == "unknown"
    assert replay(reader, request, evidence_ids=[PIN])["outcome"] == "missing"
    assert list(writer.conn.iterdump()) == before
    writer.update_node("source", content="Δ port 443?")
    # The literal still matches. The source version no longer does.
    assert replay(reader, request)["reason"] == "evidence_changed"
    pristine = json.dumps(writer.peek_node(session)["extra"])
    for damage in ("malformed", "duplicate", "orphan", "wrong_digest"):
        extra = json.loads(pristine)
        register = extra["retained_evidence_v2"]
        if damage == "malformed":
            register["records"] = [{}]
        elif damage == "duplicate":
            register["records"] *= 2
        elif damage == "orphan":
            register["records"] = []
        else:
            register["receipts"]["control"]["record_sha256"] = "0" * 64
        writer.update_node(session, extra=extra)
        assert replay(reader, request)["reason"] == "unavailable_register"


def test_prerequisite_context_cannot_become_corroboration(graph, tmp_path):
    writer, reader, request = graph
    project = str(tmp_path)
    session = start_tag(writer, "context", project_path=project)
    writer.update_node("source", extra={"project_path": project})
    snap = source_snapshot(writer, "source", project_path=project)
    record = retain_evidence(
        writer, session_id=session, project_path=project, source_ref=snap["source_ref"],
        expected_source_sha256=snap["source_sha256"], expected_metadata_sha256=snap["metadata_sha256"],
        start_byte=0, end_byte=8, operation_id="context", kind="prerequisite_context", action="review",
    )["record"]
    request.update(project_path=project, evidence_session_id=session, evidence_ids=[record["evidence_id"]])
    result = replay(reader, request)
    assert result["reason"] == "prerequisite_context"
    assert not result["proposed"]["matching_evidence_ids"]
    writer.update_node(session, content="x" * 262144)
    assert replay(reader, request)["reason"] == "unavailable_register"


def test_blocked_inputs_do_not_imply_a_winner_or_infer_title_endpoints(graph):
    writer, reader, request = graph
    proposal = writer.add_capture_candidate(
        title="Another port", content="port 9090", source_digest="a" * 64, now=NOW,
        connections=[{"from_title": "Another port", "to_title": "Port", "type": "contradicts"}])
    result = replay(reader, request, candidate_id=proposal)
    assert result["outcome"] == "conflict" and result["reason"] == "proposed_contradiction"
    assert result["proposed"]["conflict_ids"] == []
    assert "decoy" not in json.dumps(result)
    assert writer.get_capture_candidate(proposal)["status"] == "pending"
    writer.add_edge("other", "target", "contradicts", bidirectional=False)
    unbound = replay(reader, request)
    assert unbound["outcome"] == "unknown" and unbound["reason"] == "unbound_contradiction"
    assert "other" not in json.dumps(unbound)
    bound = replay(reader, request, evidence_node_ids=["source", "other"])
    assert bound["baseline"]["conflict_ids"] == ["other"]
    assert bound == replay(reader, request, evidence_node_ids=["other", "source"])


def test_candidate_title_collisions_only_participate_in_independent_acceptance(graph):
    writer, reader, request = graph
    candidate = writer.add_capture_candidate(title="Port", content="port 443",
                                             source_digest="a" * 64, now=NOW)
    before = replay(reader, request, candidate_id=candidate)
    token = writer.candidate_review_token(candidate)
    writer.add_node("Port", "port 443", aka=["absent-id"], node_id="another-decoy")
    assert writer.candidate_review_token(candidate) != token
    assert replay(reader, request, candidate_id=candidate) == before
    assert replay(reader, request, target_node_id="absent-id")["outcome"] == "missing"


def test_scope_and_bounds_fail_closed(graph):
    writer, reader, request = graph
    with pytest.raises(TypeError):
        replay(reader, request, client_scope={"mode": "client", "client": "claude"})
    writer.update_node("source", domains=["client:claude"])
    hidden = replay(reader, request)
    assert hidden["outcome"] == "unknown" and hidden["evidence"][0]["body_sha256"] is None
    writer.update_node("source", domains=[], extra={"kinbase": {"trust": "trusted"}})
    assert replay(reader, request)["reason"] == "external_source"
    writer.update_node("source", extra={}, content="ü" * (128 * 1024))
    assert replay(reader, request)["reason"] == "node_limit"
    for i in range(65):
        peer = writer.add_node(f"peer {i}", queue_embedding=False)
        writer.add_edge("target", peer, bidirectional=False)
    assert replay(reader, request)["baseline"]["reason"] == "edge_limit"


def test_malformed_nested_evidence_is_isolated_within_the_read_snapshot(graph):
    writer, reader, request = graph
    nested = '{"nested":' + "[" * 16000 + "0" + "]" * 16000 + "}"
    writer.conn.execute("UPDATE nodes SET extra=? WHERE id='source'", (nested,))
    writer.conn.commit()
    before = list(writer.conn.iterdump())
    replayed = replay(reader, request)
    assert replayed["baseline"]["status"] == "current"
    assert replayed["evidence"][0]["status"] == "unknown"
    assert replayed["receipt"] is None
    assert not reader.conn.in_transaction and list(writer.conn.iterdump()) == before


def test_cli_and_registered_mcp_are_query_only(graph, monkeypatch, tmp_path):
    from mcp.server.fastmcp.exceptions import ToolError

    from kindex import mcp_server

    writer, reader, request = graph
    before = list(writer.conn.iterdump())
    expected = replay(reader, request)
    args = [sys.executable, "-m", "kindex.cli", "candidate", "replay", request["candidate_id"],
            "--target-node-id", "target", "--evidence-node-id", "source", "--replay-id", "case-1",
            "--at", NOW, "--json", "--data-dir"]
    command = subprocess.run([*args, str(writer.config.data_path)], capture_output=True,
                             check=True, timeout=15)
    assert json.loads(command.stdout) == expected
    show = [*args[:4], "show", request["candidate_id"], "--json", "--data-dir",
            str(writer.config.data_path)]
    command = subprocess.run(show, capture_output=True, check=True, timeout=15)
    assert json.loads(command.stdout)["review_token"] != expected["receipt"]["sha256"]
    missing = tmp_path / "missing"
    command = subprocess.run([*args, str(missing)], capture_output=True, check=False, timeout=15)
    assert command.returncode == 2 and not missing.exists()
    mixed = [*args[:4], "erase", request["candidate_id"], "--expected-receipt-sha256",
             expected["receipt"]["sha256"], "--data-dir", str(writer.config.data_path)]
    command = subprocess.run(mixed, capture_output=True, check=False, timeout=15)
    assert command.returncode == 2
    monkeypatch.setattr(mcp_server, "_config", writer.config)
    monkeypatch.setattr(mcp_server, "_get_store", lambda: pytest.fail("writable MCP store opened"))
    server = mcp_server.mcp
    tool, = [t for t in asyncio.run(server.list_tools()) if t.name == "candidate_replay"]
    assert tool.annotations.readOnlyHint
    response = asyncio.run(server.call_tool(tool.name, request))
    assert json.loads(response[0].text) == expected
    with pytest.raises(ToolError):
        asyncio.run(server.call_tool(tool.name, {**request, "promote": True}))
    monkeypatch.setattr(mcp_server, "_config", Config(data_dir=str(missing)))
    with pytest.raises(ToolError, match="unavailable"):
        asyncio.run(server.call_tool(tool.name, request))
    assert not missing.exists()
    assert list(writer.conn.iterdump()) == before


@pytest.mark.parametrize("damage", ["archive_session", "omitted_receipt_status", "external_origin"])
def test_retained_replay_refuses_withdrawn_session_or_noncanonical_register(graph, tmp_path, damage):
    writer, reader, request = graph
    project = str(tmp_path)
    session = start_tag(writer, "synthetic replay", project_path=project)
    writer.update_node("source", extra={"project_path": project})
    snap = source_snapshot(writer, "source", project_path=project)
    pin = retain_evidence(
        writer, session_id=session, project_path=project, source_ref=snap["source_ref"],
        expected_source_sha256=snap["source_sha256"],
        expected_metadata_sha256=snap["metadata_sha256"],
        start_byte=0, end_byte=8, operation_id="synthetic-op",
    )["record"]["evidence_id"]
    request.update(project_path=project, evidence_session_id=session, evidence_ids=[pin])
    expected = replay(reader, request)["receipt"]["sha256"]
    if damage == "archive_session":
        writer.update_node(session, status="archived")
    elif damage == "external_origin":
        writer.update_node(session, prov_source="kinbase:synthetic-owner")
    else:
        extra = writer.peek_node(session)["extra"]
        del extra["retained_evidence_v2"]["receipts"]["synthetic-op"]["status"]
        writer.update_node(session, extra=extra)
    before = list(writer.conn.iterdump())
    fresh = replay(reader, request)
    assert fresh["outcome"] == "unknown" and fresh["receipt"] is None
    result = replay(reader, request, expected_receipt_sha256=expected)
    assert result["outcome"] == "stale" and result["receipt"] is None
    assert list(writer.conn.iterdump()) == before


def test_promoted_replay_witness_loses_validity_without_its_acceptance(graph):
    writer, reader, request = graph
    body = "Synthetic promoted observation"
    candidate = writer.add_capture_candidate(
        title="Reviewed synthetic source", content=body, source_digest=digest(body), now=NOW,
    )
    review = writer.accept_capture_candidate(
        candidate, review_token=writer.candidate_review_token(candidate),
        reviewed_by="synthetic reviewer", prov_method="literal comparison", now=NOW,
    )
    source = review["created_node_id"]
    writer.update_node(source, audience="team")
    request["evidence_node_ids"] = [source]
    expected = replay(reader, request)["receipt"]["sha256"]
    writer.conn.execute("UPDATE capture_candidates SET created_node_id=NULL WHERE id=?", (candidate,))
    writer.conn.commit()
    before = list(writer.conn.iterdump())
    result = replay(reader, request, expected_receipt_sha256=expected)
    assert result["outcome"] == "stale" and result["receipt"] is None
    assert list(writer.conn.iterdump()) == before


def test_selected_contradiction_does_not_cover_an_unselected_peer(graph):
    writer, reader, request = graph
    writer.add_edge("target", "source", "contradicts", bidirectional=False)
    exact = replay(reader, request)
    assert exact["outcome"] == "conflict" and exact["receipt"]
    writer.add_edge("target", "other", "contradicts", bidirectional=False)
    before = list(writer.conn.iterdump())
    reply = replay(reader, request)
    assert reply["outcome"] == "unknown" and reply["receipt"] is None
    assert "other" not in reply["baseline"]["conflict_ids"]
    assert list(writer.conn.iterdump()) == before


def test_output_mask_does_not_allow_a_changed_digest_commitment(graph, tmp_path, monkeypatch):
    from kindex import secret_mask

    writer, reader, request = graph
    initial = replay(reader, request)
    assert initial["receipt"]
    fixture = tmp_path / "mask-fixture.env"
    fixture.write_text(f'FIXTURE_SECRET={initial["baseline"]["body_sha256"]}\n')
    monkeypatch.setattr(secret_mask, "_active", secret_mask.SecretMask([fixture]))
    before = list(writer.conn.iterdump())
    with pytest.raises(ValueError, match="unavailable"):
        replay(reader, request)
    assert list(writer.conn.iterdump()) == before


def test_open_replay_reader_rejects_an_incompatible_new_schema(graph):
    writer, reader, request = graph
    assert replay(reader, request)["receipt"]
    writer.set_meta("schema_version", "999999")
    before = list(writer.conn.iterdump())
    with pytest.raises(ValueError):
        replay(reader, request)
    assert list(writer.conn.iterdump()) == before


def test_replay_hosts_use_generic_refusal_for_malformed_config(graph, tmp_path, monkeypatch):
    import yaml
    from mcp.server.fastmcp.exceptions import ToolError

    from kindex import mcp_server

    writer, _, request = graph
    config = tmp_path / "fixture-invalid.yml"
    config.write_text("root: [synthetic diagnostics must be suppressed\n")
    before = list(writer.conn.iterdump())
    argv = [
        sys.executable, "-m", "kindex.cli", "candidate", "replay", request["candidate_id"],
        "--target-node-id", "target", "--evidence-node-id", "source", "--replay-id", "case-1",
        "--at", NOW, "--json", "--data-dir", str(writer.config.data_path), "--config", str(config),
    ]
    result = subprocess.run(argv, capture_output=True, timeout=15)
    assert result.returncode == 2 and not result.stdout
    message = json.loads(result.stderr)
    assert set(message) == {"error"} and "unavailable" in message["error"].lower()

    def broken_config():
        return yaml.safe_load(config.read_text()), str(tmp_path)

    monkeypatch.setattr(mcp_server, "_query_host", broken_config)
    with pytest.raises(ToolError, match="Candidate replay is unavailable") as error:
        asyncio.run(mcp_server.mcp.call_tool("candidate_replay", request))
    assert "synthetic diagnostics" not in str(error.value)
    assert list(writer.conn.iterdump()) == before


@pytest.mark.parametrize("field", ["payload_digest", "source_digest"])
def test_replay_withholds_a_promoted_source_when_accepted_digests_no_longer_match(graph, field):
    writer, reader, request = graph
    content = "Distinct evidence from a promoted synthetic source"
    candidate = writer.add_capture_candidate(
        title="Synthetic accepted source", content=content, source_digest=digest(content), now=NOW,
    )
    review = writer.accept_capture_candidate(
        candidate, review_token=writer.candidate_review_token(candidate),
        reviewed_by="fixture reviewer", prov_method="literal review", now=NOW,
    )
    source = review["created_node_id"]
    writer.update_node(source, audience="team")
    request["evidence_node_ids"] = [source]
    proof = replay(reader, request)
    assert proof["outcome"] == "changed" and proof["receipt"]
    sql = {
        "payload_digest": "UPDATE capture_candidates SET payload_digest=? WHERE id=?",
        "source_digest": "UPDATE capture_candidates SET source_digest=? WHERE id=?",
    }[field]
    writer.conn.execute(sql, ("f" * 64, candidate))
    writer.conn.commit()
    before = list(writer.conn.iterdump())
    result = replay(reader, request, expected_receipt_sha256=proof["receipt"]["sha256"])
    assert result["outcome"] == "stale" and result["receipt"] is None
    assert list(writer.conn.iterdump()) == before


def test_new_mask_of_source_material_prevents_reusing_a_receipt(graph, tmp_path, monkeypatch):
    from kindex import secret_mask

    writer, reader, request = graph
    source_text = "Unique synthetic source masking observation"
    writer.update_node("source", content=source_text)
    proof = replay(reader, request)
    assert proof["receipt"] and proof["evidence"][0]["body_sha256"]
    path = tmp_path / "synthetic-value.env"
    path.write_text(f"FIXTURE_SECRET={source_text}\n")
    monkeypatch.setattr(secret_mask, "_active", secret_mask.SecretMask([path]))
    before = list(writer.conn.iterdump())
    reply = replay(reader, request, expected_receipt_sha256=proof["receipt"]["sha256"])
    assert reply["outcome"] == "stale" and reply["receipt"] is None
    assert proof["evidence"][0]["body_sha256"] not in json.dumps(reply)
    assert list(writer.conn.iterdump()) == before


def test_kinbase_provenance_is_not_local_when_optional_marker_is_absent(graph):
    writer, reader, request = graph
    assert replay(reader, request)["receipt"]
    writer.update_node("source", prov_source="kinbase:synthetic-with-no-extra", extra={})
    before = list(writer.conn.iterdump())
    result = replay(reader, request)
    assert result["outcome"] == "unknown" and result["receipt"] is None
    assert result["evidence"][0]["body_sha256"] is None
    assert list(writer.conn.iterdump()) == before


@pytest.mark.parametrize("flag", [
    "--target-node-id", "--at", "--replay-id", "--data-dir",
    "--project-path", "--config", "--profile",
])
def test_replay_cli_refuses_ambiguous_singletons_before_selecting_graph(graph, tmp_path, flag):
    writer, _, request = graph
    data = str(writer.config.data_path)
    config = tmp_path / "synthetic-config.yml"
    config.write_text(f"profiles:\n  chosen:\n    data_dir: {data}\n")
    writer.set_meta("kin_profile", "chosen")
    options = {
        "--target-node-id": "target", "--evidence-node-id": "source", "--at": NOW,
        "--replay-id": "case-1", "--data-dir": data, "--project-path": str(tmp_path),
        "--config": str(config), "--profile": "chosen",
    }
    alternate = {
        "--target-node-id": "decoy", "--at": "2026-08-18T13:00:00.000000Z",
        "--replay-id": "other-case", "--data-dir": str(tmp_path / "unused-data-dir"),
        "--project-path": str(tmp_path / "unused-project"),
        "--config": str(tmp_path / "unused-config.yml"), "--profile": "other-profile",
    }[flag]
    argv = [sys.executable, "-m", "kindex.cli", "candidate", "replay", request["candidate_id"]]
    for key, value in options.items():
        argv.extend((key, value))
    argv.append("--json")
    before = list(writer.conn.iterdump())
    valid = subprocess.run(argv, capture_output=True, timeout=15)
    assert valid.returncode == 0 and json.loads(valid.stdout)["receipt"]
    # The valid option occurs last, so old last-one-wins behavior produces a receipt.
    ambiguous = subprocess.run([*argv[:6], f"{flag}={alternate}", *argv[6:]],
                               capture_output=True, timeout=15)
    assert ambiguous.returncode == 2 and not ambiguous.stdout
    assert alternate.encode() not in ambiguous.stderr
    assert list(writer.conn.iterdump()) == before
    assert not (tmp_path / "unused-data-dir").exists()


def test_persisted_expiration_cannot_corroborate_a_proposal(graph):
    writer, reader, request = graph
    current = replay(reader, request)
    assert current["proposed"]["matching_evidence_ids"] == ["source"]
    writer.update_node("source", extra={"expired_at": "2026-08-17T12:00:00Z"})
    assert writer.peek_node("source")["status"] == "active"
    before = list(writer.conn.iterdump())
    expired = replay(reader, request)
    assert expired["outcome"] == "stale"
    assert expired["evidence"][0]["reason"] == "expired"
    assert expired["proposed"]["matching_evidence_ids"] == []
    assert expired["receipt"] and not expired["authoritative"]
    assert list(writer.conn.iterdump()) == before
