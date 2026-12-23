"""All-or-none commitments to selected retained evidence in one local graph."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing
from datetime import date, datetime, timezone
from typing import Annotated, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    computed_field,
    field_validator,
    model_validator,
)

from . import evidence, query_context
from .privacy import redact
from .query_context import TrustedClientScope
from .schema import SCHEMA_VERSION
from .store import Store, _absent_schema
from .trust import normalize_rfc3339

_UUID = r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"
EvidenceID = Annotated[str, Field(pattern=_UUID)]
EvidenceIDs = Annotated[list[EvidenceID], Field(
    min_length=1, max_length=12, json_schema_extra={"uniqueItems": True})]
EvidenceSessionID = Annotated[str, Field(min_length=1, max_length=256)]
ManifestBytes = Annotated[int, Field(ge=512, le=8192)]
_Digest = Annotated[str, Field(pattern=evidence._DIGEST)]

# Both hosts must withhold configuration, validation and storage diagnostics.
# Raw YAML can have the wrong container type before Config validation, and
# native Store profile and migration refusals derive from RuntimeError.
_HOST_ERRORS = (
    yaml.YAMLError, sqlite3.Error, OSError, RuntimeError, ValueError, TypeError,
    AttributeError, LookupError, OverflowError,
)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)


class EvidenceManifestRequest(_Strict):
    evidence_session_id: EvidenceSessionID
    evidence_ids: EvidenceIDs
    manifest_max_bytes: ManifestBytes = 4096
    project_path: str
    client_scope: TrustedClientScope

    @field_validator("evidence_session_id")
    @classmethod
    def stable_session(cls, value):
        if not value.strip() or len(value.encode("utf-8")) > 256:
            raise ValueError("A stable session ID of at most 256 UTF-8 bytes is required")
        return value

    @field_validator("evidence_ids")
    @classmethod
    def ordered_selection(cls, value):
        if len(set(value)) != len(value):
            raise ValueError("Evidence IDs must be unique")
        return sorted(value)

    @field_validator("project_path")
    @classmethod
    def canonical_project(cls, value):
        return evidence._project(value)

    @field_validator("client_scope", mode="before")
    @classmethod
    def trusted_descriptor(cls, value):
        if isinstance(value, TrustedClientScope):
            return value
        raise ValueError("A trusted client descriptor is required")


class EvidenceManifestEntry(_Strict):
    evidence_id: EvidenceID
    node_id: str = Field(min_length=1)
    source_sha256: _Digest
    metadata_sha256: _Digest
    span_sha256: _Digest
    start_byte: int = Field(ge=0)
    end_byte: int = Field(gt=0)


def _canonical(value: dict) -> str:
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False)


class EvidenceManifest(_Strict):
    schema_id: Literal["kindex.selected_evidence_manifest/1"] = Field(
        default="kindex.selected_evidence_manifest/1", alias="schema")
    status: Literal["complete", "incomplete"]
    evaluated_at: str
    requested_count: int = Field(ge=1, le=12)
    entries: list[EvidenceManifestEntry] = Field(max_length=12)

    @model_validator(mode="after")
    def all_or_none(self):
        ids = [entry.evidence_id for entry in self.entries]
        expected = self.requested_count if self.status == "complete" else 0
        if len(ids) != expected or ids != sorted(set(ids)):
            raise ValueError("A manifest must contain the entire ordered selection or no entries")
        return self

    @computed_field
    @property
    def manifest_sha256(self) -> str:
        payload = self.model_dump(by_alias=True, exclude={"manifest_sha256"})
        return hashlib.sha256(_canonical(payload).encode("utf-8")).hexdigest()


def _accepted_source(store: Store, node: dict | None) -> bool:
    if not node or node["audience"] not in ("public", "team") or node["status"] != "active":
        return False
    extra = node["extra"]
    if (not isinstance(extra, dict) or "kinbase" in extra
            or (node.get("prov_source") or "").startswith("kinbase:")
            or extra.get("superseded_by") or extra.get("expired_at")):
        return False
    expires = extra.get("expires")
    if expires is not None and date.fromisoformat(expires).isoformat() != expires:
        return False
    # A promoted capture must bind back to the accepted candidate for this node.
    # Never read quarantined candidate content to fill a missing source.
    if "capture_candidate_id" in extra or node.get("prov_activity") == "capture-review":
        candidate = extra.get("capture_candidate_id")
        return isinstance(candidate, str) and bool(candidate) and store.conn.execute(
            "SELECT 1 FROM capture_candidates WHERE id=? AND status='accepted' AND created_node_id=?",
            (candidate, node["id"]),
        ).fetchone() is not None
    return True


def _entries(store: Store, request: EvidenceManifestRequest, evaluation: str) -> list[EvidenceManifestEntry]:
    session = store.peek_node(request.evidence_session_id)
    if not session or session["status"] != "active":
        return []
    query_context._client_binding(session, request.client_scope)
    owner, extra = evidence._owner(store, request.evidence_session_id, request.project_path)
    if "kinbase" in extra or evidence.STORAGE_KEY not in extra:
        return []
    register, records = evidence._verified_register(store, extra, owner)
    # Compare canonical JSON so neither construction defaults nor Python's
    # numeric equality (2.0 == 2) can repair a damaged capture on read.
    expected = register.model_copy(update={
        "records": records,
        "receipts": {r["operation_id"]: evidence._receipt(r) for r in records},
    })
    if _canonical(expected.model_dump()) != _canonical(extra[evidence.STORAGE_KEY]):
        return []
    by_id = {record["evidence_id"]: record for record in records}
    entries = []
    for evidence_id in request.evidence_ids:
        record = by_id.get(evidence_id)
        if not record or record["kind"] != "evidence" or record["source_scope"] != "project":
            return []
        node = store.peek_node(record["source_ref"]["node_id"])
        if not _accepted_source(store, node):
            return []
        state, reason, _ = query_context._source_state(
            store, node, request.project_path, request.client_scope, evaluation)
        if reason:
            return []
        # Match every native snapshot field, including the canonical locator,
        # exact metadata, both digests and the full source byte length.
        snapshot = state["snapshot"]
        if (any(record[key] != value for key, value in snapshot.items())
                or not evidence._span_matches(state["body"], record)):
            return []
        material = (node, record, register.receipts[record["operation_id"]])
        if redact(material) != material:
            return []
        entries.append(EvidenceManifestEntry(
            evidence_id=record["evidence_id"], node_id=node["id"],
            source_sha256=snapshot["source_sha256"], metadata_sha256=snapshot["metadata_sha256"],
            span_sha256=record["span_sha256"], start_byte=record["start_byte"], end_byte=record["end_byte"],
        ))
    return entries


def prepare_evidence_manifest(store: Store, *, evidence_session_id: str, evidence_ids: list[str],
                              project_path: str, client_scope: TrustedClientScope,
                              manifest_max_bytes: int = 4096) -> dict:
    """Check only the selected captures. Preserve a caller's existing read transaction."""
    request = EvidenceManifestRequest(
        evidence_session_id=evidence_session_id, evidence_ids=evidence_ids,
        project_path=project_path, client_scope=client_scope, manifest_max_bytes=manifest_max_bytes)
    if not isinstance(store, Store) or store._migrate or store._manage_project_storage:
        raise ValueError("Use a read-only Store with migration and project management disabled")
    with query_context.query_read_snapshot(store, request.project_path):
        # A borrowed connection may predate this snapshot's schema stamp.
        if store.get_meta("schema_version") != str(SCHEMA_VERSION):
            raise ValueError("Evidence manifest requires the current schema")
        evaluation = normalize_rfc3339(datetime.now(timezone.utc), field="evaluated_at")
        count = len(request.evidence_ids)
        try:
            entries = _entries(store, request, evaluation)
            if entries:
                result = EvidenceManifest(status="complete", evaluated_at=evaluation,
                    requested_count=count, entries=entries).model_dump(by_alias=True)
                if len(_canonical(result).encode("utf-8")) <= manifest_max_bytes and redact(result) == result:
                    return result
        except sqlite3.Error as error:
            if _absent_schema(error):
                raise ValueError("Evidence manifest requires the current schema") from None
        except (ValueError, TypeError, KeyError, AttributeError, OverflowError, RecursionError, OSError):
            # No record-specific failure, including malformed persisted data,
            # may identify a hidden row or leave a partial commitment.
            pass
        result = EvidenceManifest(status="incomplete", evaluated_at=evaluation,
            requested_count=count, entries=[]).model_dump(by_alias=True)
        if len(_canonical(result).encode("utf-8")) > manifest_max_bytes or redact(result) != result:
            raise ValueError("Evidence manifest is unavailable")
        return result


def _configured_manifest(config, **arguments) -> str:
    """Validate host inputs before opening the selected graph on either surface."""
    EvidenceManifestRequest(**arguments)
    with closing(query_context.open_query_store(config)) as store:
        return _canonical(prepare_evidence_manifest(store, **arguments))
