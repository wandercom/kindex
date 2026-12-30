"""Validation and privacy guarantees shared by both evidence manifest hosts."""
from datetime import datetime, timezone
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from kindex import evidence_manifest, query_context, secret_mask

EVIDENCE_ID = "00000000-0000-4000-8000-000000000001"
EVALUATED_AT = "2030-01-02T12:00:00Z"


@pytest.fixture
def arguments(tmp_path):
    return {
        "evidence_session_id": "invented-session",
        "evidence_ids": [EVIDENCE_ID],
        "project_path": str(tmp_path.resolve()),
        "client_scope": query_context.resolve_client_scope(explicit="codex"),
    }


def test_session_limit_counts_utf8_bytes(arguments):
    session = "é" * 128
    arguments["evidence_session_id"] = session
    assert evidence_manifest.EvidenceManifestRequest(**arguments).evidence_session_id == session

    arguments["evidence_session_id"] = session + "a"
    with pytest.raises(ValidationError, match="evidence_session_id"):
        evidence_manifest.EvidenceManifestRequest(**arguments)


@pytest.mark.parametrize("status, requested_count", [("complete", 2), ("incomplete", 1)])
def test_manifest_rejects_inconsistent_entry_count(status, requested_count):
    entry = evidence_manifest.EvidenceManifestEntry(
        evidence_id=EVIDENCE_ID, node_id="invented-node",
        source_sha256="a" * 64, metadata_sha256="b" * 64, span_sha256="c" * 64,
        start_byte=0, end_byte=1,
    )
    with pytest.raises(ValidationError, match="entire ordered selection or no entries"):
        evidence_manifest.EvidenceManifest(
            status=status, evaluated_at=EVALUATED_AT,
            requested_count=requested_count, entries=[entry],
        )


def test_masked_incomplete_digest_refuses_response(env, arguments, monkeypatch):
    clock = Mock()
    clock.now.return_value = datetime(2030, 1, 2, 12, tzinfo=timezone.utc)
    monkeypatch.setattr(evidence_manifest, "datetime", clock)
    arguments.update(project_path=env.project, evidence_session_id=env.session)
    store = env.ro()
    result = evidence_manifest.prepare_evidence_manifest(store, **arguments)
    assert result["status"] == "incomplete"
    assert result["evaluated_at"] == EVALUATED_AT

    path = env.root / "synthetic.mask"
    path.write_text(f"FIXTURE_SECRET={result['manifest_sha256']}\n")
    monkeypatch.setattr(secret_mask, "_active", secret_mask.SecretMask([path]))
    with pytest.raises(ValueError, match="^Evidence manifest is unavailable$"):
        evidence_manifest.prepare_evidence_manifest(store, **arguments)


def test_invalid_host_arguments_rejected_before_graph_access(arguments, monkeypatch):
    opener = Mock()
    monkeypatch.setattr(query_context, "open_query_store", opener)
    arguments["evidence_ids"] = ["invalid-id"]
    with pytest.raises(ValidationError, match="evidence_ids"):
        evidence_manifest._configured_manifest(object(), **arguments)
    opener.assert_not_called()
