"""Compare a quarantined capture with one explicit target, without promoting it.

Only the caller's evidence set participates. A shadow receipt is a local
consistency check, never an acceptance token, authority or observation of use.
"""
from __future__ import annotations

import json
import os
from contextlib import closing
from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from . import evidence
from .privacy import redact, redact_serialized
from .query_context import (
    QueryContextRequest,
    TrustedClientScope,
    _client_binding,
    open_query_store,
    query_read_snapshot,
    resolve_client_scope,
)
from .schema import SCHEMA_VERSION
from .store import _SHA256_RE, Store, _validate_expires, node_expired
from .trust import (
    _base_trust_decision,
    normalize_rfc3339,
    parse_rfc3339,
    validate_interval,
)

_Identity = Annotated[str, Field(min_length=1, max_length=256, pattern=r"^[^\x00-\x1f\x7f]+$")]
_Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
_Blocker = Literal["conflict", "stale", "missing", "unknown"]

# Bound native payloads before Python materializes JSON or UTF-8 bodies.
_PAYLOAD_COLUMNS = {
    "capture_candidates": (
        "title content node_type domains connections source_digest payload_digest status created_at "
        "updated_at expires_at reviewed_at reviewed_by review_method disposition_code conflict_ids "
        "conflict_codes created_node_id"
    ),
    "nodes": (
        "type title content aka intent domains prov_who prov_when prov_source prov_activity prov_why "
        "verified_at verified_by prov_method valid_at invalid_at referent asserted_at true_of standing "
        "status audience created_at updated_at last_accessed extra"
    ),
}


def _limited_ids(store, table, ids):
    columns = _PAYLOAD_COLUMNS[table].split()
    size = "+".join(f"coalesce(length(CAST({col} AS BLOB)),0)" for col in columns)
    markers = ",".join("?" for _ in ids)
    blocked = f"({size}) > ?"
    if table == "nodes":
        # Use the same JSON boundary as the native metadata indexes. Python
        # decoders vary in whether they accept excessively nested objects.
        blocked += " OR NOT json_valid(extra)"
    rows = store.conn.execute(
        f"SELECT id FROM {table} WHERE id IN ({markers}) AND ({blocked})",
        (*ids, 256 * 1024),
    )
    return {row["id"] for row in rows}


def _peek_sources(store, ids):
    limited = _limited_ids(store, "nodes", ids)
    selected = [key for key in ids if key not in limited]
    try:
        return store.peek_nodes(selected), limited
    except (ValueError, RecursionError):
        # Isolate a JSON decoder depth or number limit without losing the
        # other observations. These same IDs are still in the read snapshot.
        nodes = {}
        for key in selected:
            try:
                nodes[key] = store.peek_node(key)
            except (ValueError, RecursionError):
                limited.add(key)
        return nodes, limited


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)


class ReplayRequest(_Strict):
    candidate_id: _Identity
    target_node_id: _Identity
    evidence_node_ids: list[_Identity] = Field(min_length=1, max_length=12)
    evaluation_time: str | datetime
    replay_id: _Identity
    evidence_session_id: _Identity | None = None
    evidence_ids: list[_Identity] | None = Field(default=None, min_length=1, max_length=12)
    expected_receipt_sha256: _Digest | None = None

    @field_validator("evidence_node_ids")
    @classmethod
    def canonical_ids(cls, ids):
        if len(set(ids)) != len(ids):
            raise ValueError("Evidence node IDs must be unique")
        return sorted(ids)

    @model_validator(mode="after")
    def exact_ids(self):
        ids = [self.candidate_id, self.target_node_id, self.replay_id, *self.evidence_node_ids]
        if (self.evidence_ids is None) != (self.evidence_session_id is None):
            raise ValueError("Retained evidence requires its session and explicit evidence IDs")
        if self.evidence_ids:
            QueryContextRequest.canonical_ids(self.evidence_ids)
            if set(self.evidence_ids).intersection(self.evidence_node_ids):
                raise ValueError("Evidence and node IDs must be distinct")
            ids.append(self.evidence_session_id)
        if any(not value.strip() or value.strip() != value for value in ids) or redact(ids) != ids:
            raise ValueError("Replay requires exact, nonblank, privacy-safe IDs")
        return self


class Observation(_Strict):
    id: str
    kind: Literal["node", "candidate", "retained"] = "node"
    status: Literal["current", "pending"] | _Blocker
    reason: str
    body_sha256: _Digest | None = None
    version_sha256: _Digest | None = None
    conflict_ids: list[str] = Field(default_factory=list)


class ComparisonSide(Observation):
    matching_evidence_ids: list[str] = Field(default_factory=list)


class ReviewReceipt(_Strict):
    graph_id: str
    scope_sha256: _Digest
    replay_id: str
    evaluation_time: str
    evidence_session_id: str | None
    payload_digest: _Digest
    source_digest: _Digest
    proposal_sha256: _Digest
    evidence_sha256: _Digest
    sha256: _Digest


class ProposalReplay(_Strict):
    format: Literal["kindex.proposal_replay"] = "kindex.proposal_replay"
    version: Literal[1] = 1
    mode: Literal["shadow"] = "shadow"
    authoritative: Literal[False] = False
    use: Literal["not_observed"] = "not_observed"
    replay_id: str
    evaluation_time: str
    baseline: ComparisonSide
    proposed: ComparisonSide
    evidence: list[Observation]
    outcome: Literal["changed", "unchanged"] | _Blocker
    reason: str
    receipt: ReviewReceipt | None = None


def _proposal(store, candidate_id, at, client):
    digests = {"payload_digest": None, "source_digest": None}

    def result(status, reason, **bindings):
        return ComparisonSide(id=candidate_id, kind="candidate", status=status,
                              reason=reason, **bindings), digests

    if _limited_ids(store, "capture_candidates", [candidate_id]):
        return result("unknown", "candidate_limit")
    try:
        candidate = store.get_capture_candidate(candidate_id, strict=True)
        if candidate is None:
            return result("missing", "missing_candidate")
        state = store._candidate_review_state(candidate)
        if state["status"] not in ("pending", "conflicted"):
            return result("stale", "not_pending")
        _client_binding(candidate, client)
        if redact(candidate) != candidate:
            return result("unknown", "unavailable_candidate")
        if not all(isinstance(candidate[key], str) and _SHA256_RE.fullmatch(candidate[key])
                   for key in digests):
            return result("unknown", "invalid_digest")
        digests = {key: candidate[key] for key in digests}
        version = evidence._hash(candidate)
        if store._candidate_payload_digest(candidate) != state["payload_digest"]:
            return result("stale", "payload_changed")
        if not (parse_rfc3339(candidate["created_at"], field="created_at") <= at
                < parse_rfc3339(candidate["expires_at"], field="expires_at")):
            return result("stale", "outside_candidate_lifetime", version_sha256=version)
        # Native capture connections contain titles only. A declared
        # contradiction blocks comparison but identifies no durable endpoint.
        if store._canonical_connections(candidate["connections"]) != candidate["connections"]:
            return result("unknown", "invalid_connections")
        if state["status"] == "conflicted":
            return result("conflict", "conflicted_candidate", version_sha256=version)
        if any(link["type"] == "contradicts" for link in candidate["connections"]):
            return result("conflict", "proposed_contradiction", version_sha256=version)
        return result("pending", "pending_review", version_sha256=version,
                      body_sha256=evidence._bytes_hash(candidate["content"].encode("utf-8")))
    except (ValueError, TypeError, KeyError, AttributeError, RecursionError, OverflowError):
        return result("unknown", "invalid_candidate")


def _observe(store, node_id, node, at, project, client):
    if node is None:
        return Observation(id=node_id, status="missing", reason="missing_node")
    try:
        evidence._source_scope(node, project)
        _client_binding(node, client)
        if evidence._external_origin(node):
            return Observation(id=node_id, status="unknown", reason="external_source")
        if redact(node) != node or not evidence._accepted_capture_origin(store, node):
            return Observation(id=node_id, status="unknown", reason="unavailable_node")
        validate_interval(node["valid_at"], node["invalid_at"])
        if "expires" in node["extra"]:
            _validate_expires(node["extra"]["expires"])
        body = evidence._bytes_hash(node["content"].encode("utf-8"))
        version = evidence._hash({
            "body_sha256": body,
            "review": store._node_review_state(node), "metadata": evidence._metadata(node),
            **{key: node[key] for key in ("title", "aka", "intent", "domains", "referent",
                                          "asserted_at", "true_of", "audience", "standing",
                                          "prov_why", "created_at", "extra")},
        })
        decision = _base_trust_decision(node, at=at)
    except (ValueError, TypeError, KeyError, AttributeError, RecursionError, OverflowError):
        return Observation(id=node_id, status="unknown", reason="unavailable_node")
    status, reason = "current", decision.reason
    if not decision.eligible:
        status = "unknown" if reason == "unverified" else "stale"
    elif node["extra"].get("expired_at") is not None or node_expired(node, today=at.date().isoformat()):
        status, reason = "stale", "expired"
    elif node["extra"].get("superseded_by"):
        status, reason = "stale", "superseded"
    return Observation(id=node_id, status=status, reason=reason,
                       body_sha256=body, version_sha256=version)


def _check_conflicts(store, observations):
    # Preserve native two-stage admission: only an independently current
    # endpoint can contradict another. Do not follow edges or infer by title.
    current = {key for key, item in observations.items() if item.status == "current"}
    contradictions = {}
    for node_id, item in observations.items():
        if node_id not in current:
            continue
        rows = store.conn.execute(
            "SELECT id, from_id, to_id, type, created_at, updated_at FROM edges "
            "WHERE from_id=? OR to_id=? LIMIT 65",
            (node_id, node_id),
        ).fetchall()
        if len(rows) > 64:
            item.status, item.reason = "unknown", "edge_limit"
            continue
        peers = set()
        for row in rows:
            if row["type"] != "contradicts" or row["from_id"] == row["to_id"]:
                continue
            peer = row["to_id"] if row["from_id"] == node_id else row["from_id"]
            peers.add(peer)
            if peer in observations:
                contradictions[row["id"]] = dict(row)
        if peers - observations.keys():
            item.status, item.reason = "unknown", "unbound_contradiction"
        elif bound := peers & current:
            item.conflict_ids = sorted(bound)
            item.status, item.reason = "conflict", "mutual_contradiction"
    return [contradictions[key] for key in sorted(contradictions)]


def _retained(store, request, project, client, observed, nodes):
    """Bind only requested captures to their explicitly supplied current node versions."""
    session = request.evidence_session_id
    pins = [Observation(id=key, kind="retained", status="unknown", reason="unavailable_register")
            for key in sorted(request.evidence_ids)]
    if _limited_ids(store, "nodes", [session]):
        return pins
    try:
        owner_node = store.peek_node(session)
        if owner_node is None:
            for pin in pins:
                pin.status, pin.reason = "missing", "missing_session"
            return pins
        _client_binding(owner_node, client)
        register, records = evidence._selected_register(store, owner_node, project)
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError, OverflowError):
        return pins
    by_id = {record["evidence_id"]: record for record in records}
    for pin in pins:
        record = by_id.get(pin.id)
        if record is None:
            pin.status, pin.reason = "missing", "missing_evidence"
            continue
        key = record["source_ref"]["node_id"]
        if key not in request.evidence_node_ids or observed[key].status != "current":
            pin.reason = "unavailable_source"
            continue
        if record["kind"] != "evidence":
            pin.reason = "prerequisite_context"
            continue
        material = (record, register.receipts[record["operation_id"]])
        try:
            unchanged = redact(material) == material
        except (ValueError, TypeError, RecursionError):
            unchanged = False
        if not unchanged:
            continue
        node = nodes[key]
        body = node["content"].encode("utf-8")
        pin.version_sha256 = record["record_sha256"]
        if (record["source_scope"] != "project"
                or record["metadata_sha256"] != evidence._hash(evidence._metadata(node))
                or record["source_sha256"] != observed[key].body_sha256
                or record["source_byte_length"] != len(body)
                or record["text"].encode("utf-8") != body[record["start_byte"]:record["end_byte"]]):
            pin.status, pin.reason = "stale", "evidence_changed"
            continue
        pin.status, pin.reason, pin.body_sha256 = "current", "exact_span", record["span_sha256"]
    return pins


def replay_proposal(store: Store, *, candidate_id: str, target_node_id: str,
                    evidence_node_ids: list[str], evaluation_time: str | datetime, replay_id: str,
                    evidence_session_id: str | None = None, evidence_ids: list[str] | None = None,
                    expected_receipt_sha256: str | None = None, project_path: str | None = None,
                    client_scope: TrustedClientScope | None = None) -> dict:
    """Compare exact content for review at one explicit instant on a read-only Store."""
    request = ReplayRequest(candidate_id=candidate_id, target_node_id=target_node_id,
                            evidence_node_ids=evidence_node_ids, evaluation_time=evaluation_time,
                            evidence_session_id=evidence_session_id, evidence_ids=evidence_ids,
                            replay_id=replay_id, expected_receipt_sha256=expected_receipt_sha256)
    try:
        evaluation = normalize_rfc3339(request.evaluation_time, field="evaluation_time")
    except OverflowError:
        raise ValueError("Evaluation time is out of range") from None
    at = parse_rfc3339(evaluation, field="evaluation_time")
    if project_path is None:
        project_path = str(store.config._project_path or os.getcwd())
    project = evidence._project(project_path)
    client = client_scope if client_scope is not None else TrustedClientScope(mode="unscoped_only")
    if not isinstance(client, TrustedClientScope):
        raise TypeError("A trusted client descriptor is required")
    client = TrustedClientScope.model_validate(client)
    with query_read_snapshot(store, project) as graph:
        if store.get_meta("schema_version") != str(SCHEMA_VERSION):
            raise ValueError("Candidate replay is unavailable")
        proposed, digests = _proposal(store, candidate_id, at, client)
        ids = list(dict.fromkeys([target_node_id, *request.evidence_node_ids]))
        nodes, limited = _peek_sources(store, ids)
        observed = {
            key: (Observation(id=key, status="unknown", reason="node_limit") if key in limited
                  else _observe(store, key, nodes.get(key), at, project, client))
            for key in ids
        }
        contradictions = _check_conflicts(store, observed)
        baseline = ComparisonSide(**observed[target_node_id].model_dump())
        sources = [observed[key] for key in request.evidence_node_ids]
        if request.evidence_ids:
            sources.extend(_retained(store, request, project, client, observed, nodes))

    sides = (proposed, baseline, *sources)
    blocked = next((item for item in sides if item.reason == "unbound_contradiction"), None)
    if blocked is None:
        blocked = next((item for item in sides if item.status not in ("current", "pending")), None)
    if blocked:
        outcome, reason = blocked.status, blocked.reason
    else:
        for side in (baseline, proposed):
            side.matching_evidence_ids = [item.id for item in sources
                                          if item.body_sha256 == side.body_sha256]
        outcome = "unchanged" if baseline.body_sha256 == proposed.body_sha256 else "changed"
        reason = "content_" + outcome
    identity = {"replay_id": request.replay_id, "evaluation_time": evaluation}
    result = ProposalReplay(**identity, baseline=baseline, proposed=proposed,
                            evidence=sources, outcome=outcome, reason=reason)
    # A missing, withheld or unreadable version cannot support a review receipt.
    if any(item.version_sha256 is None or item.status == "unknown"
           for item in (proposed, baseline, *sources)):
        if expected_receipt_sha256 is not None:
            result.outcome, result.reason = "stale", "review_mismatch"
        return _public_result(result)
    bindings = {
        **digests, **identity, "graph_id": graph,
        "evidence_session_id": request.evidence_session_id,
        "scope_sha256": evidence._hash([store.config.active_profile, project, client.model_dump()]),
        "proposal_sha256": evidence._hash(proposed.model_dump(exclude={"matching_evidence_ids"})),
        "evidence_sha256": evidence._hash({
            "target": observed[target_node_id].model_dump(),
            "sources": [item.model_dump() for item in sources],
            "contradictions": contradictions,
        }),
    }
    # Hash the complete public replay with only the digest itself omitted.
    digest = evidence._hash({**result.model_dump(mode="json"), "receipt": bindings})
    if expected_receipt_sha256 is not None and expected_receipt_sha256 != digest:
        result.outcome, result.reason = "stale", "review_mismatch"
    else:
        result.receipt = ReviewReceipt(**bindings, sha256=digest)
    return _public_result(result)


def _public_result(result: ProposalReplay) -> dict:
    payload = result.model_dump(mode="json")
    replay_wire(payload)
    return payload


def replay_wire(result: dict) -> str:
    """Refuse a replay whose exact output the existing privacy boundary would rewrite."""
    try:
        rendered = json.dumps(result, allow_nan=False)
        if redact_serialized(rendered) == rendered:
            return rendered
    except (ValueError, TypeError, OverflowError, RecursionError):
        pass
    raise ValueError("Candidate replay is unavailable")


def replay_selected(config, *, project_path=None, **request):
    """Shared CLI/MCP adapter. Never initialize a writable Store or fall back."""
    client = resolve_client_scope(configured=(os.getenv("KIN_CLIENT"), os.getenv("KINDEX_CLIENT")))
    with closing(open_query_store(config)) as store:
        return replay_proposal(store, project_path=project_path, client_scope=client, **request)
