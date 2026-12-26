"""Prospective, selected-graph, read-only decision utility acquisition.

Records a bounded actual legacy and query window for an offline evaluation.
Never activates the shadow ranking, writes a graph, or authenticates a source.
The caller archives this private packet before obtaining outcome judgments.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from datetime import datetime, timezone
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .decision_utility import DecisionUtilityCandidate
from .query_context import TrustedClientScope, _client_binding, _validate_store, query_read_snapshot
from .recall_cues import source_fingerprint
from .retrieve import hybrid_search, recent_decision_nodes
from .sessions import normalize_project_path
from .store import Store, node_expired
from .trust import node_trust_decision, normalize_rfc3339, parse_rfc3339

_ID_PATTERN = r"[A-Za-z0-9][A-Za-z0-9._:-]{0,255}"
_Identity = Annotated[str, Field(pattern=f"^{_ID_PATTERN}$")]
_RESERVED = "outside-scope-slot-"
_MODE = "ensemble-no-vectors-trusted-one-hop"


class DecisionUtilityCaptureRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, frozen=True, revalidate_instances="always",
        hide_input_in_errors=True,
    )
    graph_id: str
    project_path: str
    client_scope: TrustedClientScope
    query: str
    context: _Identity
    episode_id: _Identity
    snapshot_at: str
    baseline_kind: Literal["full", "abridged"]
    candidate_limit: int = Field(default=64, ge=6, le=128)

    @field_validator("graph_id")
    @classmethod
    def canonical_graph(cls, value: str) -> str:
        try:
            if str(UUID(value)) != value:
                raise ValueError
        except (ValueError, TypeError, AttributeError):
            raise ValueError("A canonical native graph identity is required") from None
        return value

    @field_validator("project_path")
    @classmethod
    def explicit_project(cls, value: str) -> str:
        if not value.strip() or not os.path.isabs(value):
            raise ValueError("An explicit absolute project path is required")
        try:
            return normalize_project_path(value)
        except (OSError, ValueError, TypeError):
            raise ValueError("Invalid selected project path") from None

    @field_validator("query")
    @classmethod
    def bounded_query(cls, value: str) -> str:
        try:
            valid = bool(value.strip()) and len(value.encode("utf-8")) <= 4096
        except UnicodeError:
            valid = False
        if not valid:
            raise ValueError("A nonempty bounded UTF-8 query is required")
        return value

    @field_validator("snapshot_at")
    @classmethod
    def canonical_time(cls, value: str) -> str:
        return normalize_rfc3339(value, field="snapshot_at")


def _hash_bytes(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _digest(value) -> str:
    return _hash_bytes(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                  separators=(",", ":"), allow_nan=False))


def _scope_match(node: dict, request: DecisionUtilityCaptureRequest) -> bool:
    extra = node.get("extra")
    project = extra.get("project_path") if isinstance(extra, dict) else None
    try:
        if (not isinstance(project, str) or not project.strip()
                or not os.path.isabs(project)
                or normalize_project_path(project) != request.project_path):
            return False
        _client_binding(node, request.client_scope)
    except (ValueError, TypeError, OSError, UnicodeError):
        return False
    return True


def _candidate_state(store: Store, node: dict, request: DecisionUtilityCaptureRequest,
                     at: datetime) -> tuple[str | None, str | None]:
    """Scope first, then native trust and source shape; never return denied data."""
    if not _scope_match(node, request):
        return None, "scope"
    extra = node.get("extra")
    node_id = node.get("id")
    weight = node.get("weight")
    try:
        if (node.get("type") != "decision" or node.get("status") != "active"
                or (isinstance(extra, dict) and extra.get("kinbase"))
                or not isinstance(node_id, str) or not re.fullmatch(_ID_PATTERN, node_id)
                or isinstance(weight, bool) or not isinstance(weight, (int, float))
                or not math.isfinite(weight) or not isinstance(node.get("updated_at"), str)
                or node_expired(node, today=at.date().isoformat())
                or not node_trust_decision(store, node, at=at).eligible):
            return None, "ineligible"
        fingerprint = source_fingerprint(node)
    except (ValueError, TypeError, UnicodeError, OverflowError, RecursionError):
        return None, "ineligible"
    if node_id.startswith(_RESERVED):
        raise ValueError("Reserved baseline slot identity collision")
    return fingerprint, None


def _prepare(store: Store, request: DecisionUtilityCaptureRequest) -> dict:
    if not isinstance(request, DecisionUtilityCaptureRequest):
        raise ValueError("A selected capture request is required")
    request = DecisionUtilityCaptureRequest.model_validate(request)
    # Validate native identity/safe lazy opening before touching conn. This
    # operation owns a fresh read snapshot rather than adopting caller state.
    if _validate_store(store, request.project_path) != request.graph_id:
        raise ValueError("Selected graph identity mismatch")
    if store.conn.in_transaction:
        raise ValueError("Capture requires a fresh read transaction")
    with query_read_snapshot(store, request.project_path) as graph:
        if graph != request.graph_id:
            raise ValueError("Selected graph identity mismatch")
        start_mono = time.monotonic()
        actual = datetime.now(timezone.utc)
        captured_at = normalize_rfc3339(actual, field="captured_at")
        requested = parse_rfc3339(request.snapshot_at, field="snapshot_at")
        if abs((actual - requested).total_seconds()) > 5:
            raise ValueError("Capture request is not prospective")
        recency = actual.astimezone()
        cap = 5 if request.baseline_kind == "full" else 3

        baseline = recent_decision_nodes(
            store, limit=cap, trusted_only=True, evaluation_time=captured_at,
        )
        nodes: dict[str, dict] = {}
        hashes: dict[str, str] = {}
        baseline_ids: list[str] = []
        baseline_scope_denied = baseline_ineligible_count = 0
        for slot, node in enumerate(baseline, 1):
            fingerprint, denied = _candidate_state(store, node, request, actual)
            if denied:
                if denied == "scope":
                    baseline_scope_denied += 1
                else:
                    baseline_ineligible_count += 1
                baseline_ids.append(f"{_RESERVED}{slot}")
                continue
            node_id = node["id"]
            nodes[node_id] = node
            hashes[node_id] = fingerprint
            baseline_ids.append(node_id)

        def scope_filter(node: dict) -> bool:
            return _candidate_state(store, node, request, actual)[1] is None

        diagnostics: dict = {}
        search = hybrid_search(
            store, request.query, top_k=request.candidate_limit,
            ranking="ensemble", use_vectors=False, expand_graph=True,
            graph_hops=1, trusted_only=True, include_archived=False,
            include_expired=False, evaluation_time=captured_at,
            recency_time=recency.replace(tzinfo=None), node_filter=scope_filter,
            private_query_diagnostics=True, retrieval_diagnostics=diagnostics,
        )
        fresh = store.peek_nodes([r["id"] for r in search
                                  if isinstance(r.get("id"), str)])
        query_scores: dict[str, float] = {}
        query_window_omitted = query_ineligible_count = 0
        seen: set[str] = set()
        for row in search:
            node_id = row.get("id")
            if not isinstance(node_id, str):
                query_ineligible_count += 1
                continue
            if node_id in seen:
                continue
            seen.add(node_id)
            node = fresh.get(node_id)
            confidence = row.get("confidence")
            if (node is None or isinstance(confidence, bool)
                    or not isinstance(confidence, (int, float))
                    or not math.isfinite(confidence) or not 0 <= confidence <= 1):
                query_ineligible_count += 1
                continue
            fingerprint, denied = _candidate_state(store, node, request, actual)
            if denied:
                query_ineligible_count += 1
                continue
            if node_id not in nodes and len(nodes) >= request.candidate_limit:
                query_window_omitted += 1
                continue
            nodes[node_id] = node
            hashes[node_id] = fingerprint
            query_scores[node_id] = float(confidence)

        # Native baseline fallback ordering is distinct from actual served
        # slots. Stable multipass sorting matches weight DESC, updated DESC,
        # id ASC without rewriting a source's weight.
        ordered = sorted(nodes)
        ordered.sort(key=lambda key: nodes[key]["updated_at"], reverse=True)
        ordered.sort(key=lambda key: nodes[key]["weight"], reverse=True)
        ranks = {key: rank for rank, key in enumerate(ordered, 1)}
        candidates = [
            DecisionUtilityCandidate(
                node_id=key, source_sha256=hashes[key], baseline_rank=ranks[key],
                relevance=query_scores.get(key, 0.0),
            ).model_dump(mode="json")
            for key in sorted(nodes)
        ]
        config_digest = _digest({
            "ranking": store.config.ranking.model_dump(mode="json"),
            "attention": store.config.attention.model_dump(mode="json"),
            "recall_cues": store.config.recall_cues.model_dump(mode="json"),
            "mode": _MODE,
        })
        completion = datetime.now(timezone.utc)
        if (completion < actual or (completion - actual).total_seconds() > 30
                or time.monotonic() - start_mono > 30):
            raise ValueError("Capture exceeded prospective observation window")
        fts_degraded = diagnostics.get("fts_degraded") is True
        report = {
            "mode": "prospective-shadow-only",
            "status": "degraded" if fts_degraded else ("prepared" if candidates else "empty"),
            "fts_degraded": fts_degraded,
            "graph_id": graph, "context": request.context, "episode_id": request.episode_id,
            "snapshot_at": request.snapshot_at, "captured_at": captured_at,
            "capture_completion_at": normalize_rfc3339(completion, field="capture_completion_at"),
            "baseline_kind": request.baseline_kind, "top_k": cap, "trusted_only": True,
            "capture_format_version": 1, "ranking_mode": _MODE,
            "candidate_limit": request.candidate_limit, "eligible_total": None,
            "candidate_count": len(candidates), "baseline_ids": baseline_ids,
            "baseline_scope_denied": baseline_scope_denied,
            "baseline_ineligible_count": baseline_ineligible_count,
            "baseline_unscored_ids": sorted(key for key in baseline_ids
                                            if key in nodes and key not in query_scores),
            "query_returned_count": len(search), "query_window_omitted": query_window_omitted,
            "query_window_ceiling_reached": len(search) == request.candidate_limit,
            "query_ineligible_count": query_ineligible_count,
            "query_scored_ids": list(query_scores), "candidates": candidates,
            "query_sha256": _hash_bytes(request.query),
            "project_scope_sha256": _hash_bytes(request.project_path),
            "client_scope_sha256": _digest(request.client_scope.model_dump(mode="json")),
            "ranking_config_sha256": config_digest, "recency_clock": recency.isoformat(),
        }
        report["snapshot_sha256"] = _digest(report)
        return report


def prepare_decision_utility_capture(store: Store, request: DecisionUtilityCaptureRequest) -> dict:
    """Report a prospective selected-graph snapshot; never expose raw failure data."""
    try:
        return _prepare(store, request)
    except Exception:
        # Leave the exception handler before raising so the sensitive
        # original is not retained as the generic exception's context.
        pass
    raise ValueError("Decision utility capture unavailable") from None
