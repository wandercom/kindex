"""Regression coverage for retained evidence and inclusive replay limits."""

import pytest
from pydantic import ValidationError

from kindex.evidence import retain_evidence, source_snapshot
from kindex.sessions import start_tag
from test_proposal_replay import NOW, graph, replay


def test_retained_evidence_detects_verifier_change(graph, tmp_path):
    writer, reader, request = graph
    project = str(tmp_path)
    session = start_tag(writer, "verification", project_path=project)
    writer.update_node("source", content="port 443!", extra={"project_path": project})
    before = source_snapshot(writer, "source", project_path=project)
    record = retain_evidence(
        writer, session_id=session, project_path=project, source_ref=before["source_ref"],
        expected_source_sha256=before["source_sha256"],
        expected_metadata_sha256=before["metadata_sha256"],
        start_byte=0, end_byte=8, operation_id="retain-port",
    )["record"]
    pin = record["evidence_id"]
    request.update(project_path=project, evidence_session_id=session, evidence_ids=[pin])
    control = replay(reader, request)
    assert control["outcome"] == "changed"
    assert control["proposed"]["matching_evidence_ids"] == [pin]

    writer.verify_node("source", verified_by="second-reviewer", prov_method="test", verified_at=NOW)
    after = source_snapshot(writer, "source", project_path=project)
    assert after["source_sha256"] == before["source_sha256"]
    assert after["metadata_sha256"] != before["metadata_sha256"]

    result = replay(reader, request)
    source, retained = result["evidence"]
    assert source["id"] == "source"
    assert source["status"] == "current"
    assert retained["id"] == pin
    assert (retained["status"], retained["reason"]) == ("stale", "evidence_changed")
    assert (result["outcome"], result["reason"]) == ("stale", "evidence_changed")


def test_replay_accepts_twelve_evidence_nodes_and_rejects_thirteen(graph):
    writer, reader, request = graph
    ids = [f"evidence-{i}" for i in range(13)]
    for node_id in ids:
        writer.add_node(node_id, "port 443", node_id=node_id, queue_embedding=False)
        writer.verify_node(node_id, verified_by="fixture", prov_method="test", verified_at=NOW)

    result = replay(reader, request, evidence_node_ids=ids[:12])
    assert result["outcome"] == "changed"
    assert result["proposed"]["matching_evidence_ids"] == sorted(ids[:12])
    assert {item["id"]: item["status"] for item in result["evidence"]} == {
        node_id: "current" for node_id in ids[:12]
    }
    with pytest.raises(ValidationError) as exc:
        replay(reader, request, evidence_node_ids=ids)
    assert exc.value.errors()[0]["loc"] == ("evidence_node_ids",)


def test_replay_accepts_64_incident_edges_and_blocks_the_65th(graph):
    writer, reader, request = graph
    for i in range(64):
        peer = writer.add_node(f"peer {i}", queue_embedding=False)
        writer.add_edge("target", peer, "relates_to", bidirectional=False)

    control = replay(reader, request)
    assert control["outcome"] == "changed"
    assert control["baseline"]["id"] == "target"
    assert control["proposed"]["matching_evidence_ids"] == ["source"]

    writer.add_edge("target", "decoy", "relates_to", bidirectional=False)
    result = replay(reader, request)
    assert (result["outcome"], result["reason"]) == ("unknown", "edge_limit")
    assert result["baseline"]["reason"] == "edge_limit"


def test_replay_counts_incoming_and_outgoing_edges_together(graph):
    writer, reader, request = graph
    for i in range(32):
        incoming = writer.add_node(f"incoming {i}", queue_embedding=False)
        outgoing = writer.add_node(f"outgoing {i}", queue_embedding=False)
        writer.add_edge(incoming, "target", "relates_to", bidirectional=False)
        writer.add_edge("target", outgoing, "relates_to", bidirectional=False)

    control = replay(reader, request)
    assert control["outcome"] == "changed"
    assert control["baseline"]["id"] == "target"
    assert control["proposed"]["matching_evidence_ids"] == ["source"]

    writer.add_edge("decoy", "target", "relates_to", bidirectional=False)
    result = replay(reader, request)
    assert (result["outcome"], result["reason"]) == ("unknown", "edge_limit")
    assert result["baseline"]["reason"] == "edge_limit"
