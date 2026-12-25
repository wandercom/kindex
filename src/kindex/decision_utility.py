"""Decision-utility shadow replay, not graph admission or authority.

The caller supplies a bounded pre-outcome candidate snapshot and attributed
historical feedback. This pure evaluator neither authenticates those inputs
nor reads, writes or ranks the live graph. Three arms isolate relevance from
the incremental effect of learned utility.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .trust import normalize_rfc3339, parse_rfc3339

_Identity = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,255}$")]
_Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
_Rank = Annotated[int, Field(ge=1)]
_Relevance = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
_Verdict = Literal["useful", "not_useful"]
_IGNORED = ("trace", "scope", "noncandidate", "stale_version", "other_episode")


class _Strict(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, frozen=True, revalidate_instances="always",
        hide_input_in_errors=True,
    )


class DecisionUtilityCandidate(_Strict):
    node_id: _Identity
    source_sha256: _Digest
    baseline_rank: _Rank
    relevance: _Relevance


class DecisionUtilityFeedback(_Strict):
    event_id: _Identity
    episode_id: _Identity
    context: _Identity
    graph_id: _Identity
    node_id: _Identity
    source_sha256: _Digest
    observed_at: str
    verdict: _Verdict
    source: Literal["human", "trace"]

    @field_validator("observed_at")
    @classmethod
    def canonical_time(cls, value: str) -> str:
        return normalize_rfc3339(value, field="observed_at")


class DecisionUtilityRequest(_Strict):
    graph_id: _Identity
    context: _Identity
    candidates: list[DecisionUtilityCandidate] = Field(min_length=1, max_length=256)
    training: list[DecisionUtilityFeedback] = Field(max_length=4096)
    holdout: list[DecisionUtilityFeedback] = Field(max_length=4096)
    cutoff_at: str
    snapshot_at: str
    snapshot_sha256: _Digest
    evaluation_at: str
    heldout_episode_id: _Identity
    baseline_ids: list[_Identity] = Field(max_length=20)
    baseline_kind: Literal["full", "abridged", "custom"] = "custom"
    protected_ids: list[_Identity] = Field(max_length=256)
    eligible_total: int | None = Field(default=None, ge=1)
    top_k: int = Field(ge=1, le=20)

    @field_validator("cutoff_at", "snapshot_at", "evaluation_at")
    @classmethod
    def canonical_time(cls, value: str) -> str:
        return normalize_rfc3339(value, field="decision_utility_time")

    @model_validator(mode="after")
    def exact_case(self):
        cutoff = parse_rfc3339(self.cutoff_at, field="cutoff_at")
        snapshot = parse_rfc3339(self.snapshot_at, field="snapshot_at")
        evaluation = parse_rfc3339(self.evaluation_at, field="evaluation_at")
        if not cutoff <= snapshot < evaluation:
            raise ValueError("Invalid shadow evaluation chronology")
        ids = {c.node_id for c in self.candidates}
        if len(ids) != len(self.candidates):
            raise ValueError("Duplicate candidate identity")
        if len({c.baseline_rank for c in self.candidates}) != len(ids):
            raise ValueError("Duplicate baseline rank")
        for values in (self.baseline_ids, self.protected_ids):
            if len(set(values)) != len(values):
                raise ValueError("Invalid evaluation case identity set")
        expected_cap = {"full": 5, "abridged": 3}.get(self.baseline_kind)
        if expected_cap is not None and self.top_k != expected_cap:
            raise ValueError("Baseline kind and selection cap disagree")
        if len(self.baseline_ids) > self.top_k:
            raise ValueError("Baseline exceeds requested selection cap")
        # A known total cannot certify complete coverage if the case itself
        # names additional baseline or protected IDs outside the window.
        # This is a consistency lower bound, not a trust/eligibility ruling;
        # callers with uncountable external identities must leave it unknown.
        observed_ids = ids | set(self.baseline_ids) | set(self.protected_ids)
        if self.eligible_total is not None and self.eligible_total < len(observed_ids):
            raise ValueError("Eligible total smaller than observed identity union")
        return self


def _unique_events(events: list[DecisionUtilityFeedback]) -> dict[str, DecisionUtilityFeedback]:
    unique = {}
    for event in events:
        prior = unique.get(event.event_id)
        if prior is not None and prior != event:
            raise ValueError("Conflicting feedback event identity")
        unique[event.event_id] = event
    return unique


def _admit(
    request: DecisionUtilityRequest,
    events: dict[str, DecisionUtilityFeedback],
    candidates: dict[str, DecisionUtilityCandidate],
    *,
    heldout: bool,
) -> tuple[dict[tuple[str, str], set[_Verdict]], dict[str, int]]:
    """Match exact scope/version before chronology; trace is not human evidence."""
    observations: dict[tuple[str, str], set[_Verdict]] = defaultdict(set)
    ignored = dict.fromkeys(_IGNORED, 0)
    cutoff = parse_rfc3339(request.cutoff_at, field="cutoff_at")
    snapshot = parse_rfc3339(request.snapshot_at, field="snapshot_at")
    evaluation = parse_rfc3339(request.evaluation_at, field="evaluation_at")
    for event in events.values():
        candidate = candidates.get(event.node_id)
        if event.source != "human":
            ignored["trace"] += 1
        elif event.graph_id != request.graph_id or event.context != request.context:
            ignored["scope"] += 1
        elif candidate is None:
            ignored["noncandidate"] += 1
        elif event.source_sha256 != candidate.source_sha256:
            ignored["stale_version"] += 1
        elif heldout and event.episode_id != request.heldout_episode_id:
            ignored["other_episode"] += 1
        else:
            at = parse_rfc3339(event.observed_at, field="observed_at")
            if heldout:
                if not snapshot < at <= evaluation:
                    raise ValueError("Holdout observation outside evaluation window")
            elif at > cutoff or event.episode_id == request.heldout_episode_id:
                raise ValueError("Training observation contaminates heldout case")
            key = (event.episode_id, event.node_id)
            observations[key].add(event.verdict)
            if not heldout and len(observations[key]) != 1:
                raise ValueError("Conflicting human training judgments require adjudication")
    return observations, ignored


def _metrics(
    ids: list[str], useful: set[str], not_useful: set[str], ambiguous: set[str],
    protected: set[str],
) -> dict:
    selected = set(ids)
    positive = len(selected & useful)
    negative = len(selected & not_useful)
    ambiguous_count = len(selected & ambiguous)
    judged = positive + negative
    unobserved = len(selected) - judged - ambiguous_count
    protected_selected = len(selected & protected)
    return {
        "selected": len(selected), "judged": judged,
        "useful": positive, "not_useful": negative,
        "unjudged": unobserved + ambiguous_count, "ambiguous": ambiguous_count,
        "unobserved": unobserved,
        "useful_recall": positive / len(useful) if useful else None,
        "protected_selected": protected_selected,
        "protected_recall": protected_selected / len(protected) if protected else None,
    }


def shadow_decision_utility(request: DecisionUtilityRequest) -> dict:
    """Compare baseline, relevance-only and utility shadow selection for one case.

    Useful recall is restricted to judged useful nodes within the caller's
    candidate window. Missing and ambiguous judgments are separately reported.
    No result is an approval, trust decision, complete corpus recall, or
    recommendation to alter/discard a knowledge record.
    """
    if not isinstance(request, DecisionUtilityRequest):
        raise ValueError("A decision utility request model is required")
    # Revalidate nested instances and all case invariants, including inputs
    # manufactured with model_construct, copied with update, or mutated lists.
    request = DecisionUtilityRequest.model_validate(request)
    candidates = {c.node_id: c for c in request.candidates}
    training_events = _unique_events(request.training)
    holdout_events = _unique_events(request.holdout)
    if training_events.keys() & holdout_events.keys():
        raise ValueError("Feedback event identity reused across evaluation arms")
    training, training_ignored = _admit(
        request, training_events, candidates, heldout=False,
    )
    holdout, holdout_ignored = _admit(
        request, holdout_events, candidates, heldout=True,
    )

    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for (_, node_id), verdicts in training.items():
        counts[node_id][0 if verdicts == {"useful"} else 1] += 1
    rows = []
    for node_id, candidate in sorted(candidates.items()):
        positive, negative = counts[node_id]
        support = positive + negative
        utility = (positive + 1) / (support + 2) if support >= 3 else None
        multiplier = 1.0 if utility is None else 0.75 + 0.5 * utility
        rows.append({
            "node_id": node_id, "source_sha256": candidate.source_sha256,
            "baseline_rank": candidate.baseline_rank, "relevance": candidate.relevance,
            "positive": positive, "negative": negative, "utility": utility,
            "state": "unknown" if utility is None else "estimated",
            "score": candidate.relevance * multiplier,
        })

    matched = [row for row in rows if row["relevance"] > 0]
    def ranked(field: str) -> list[str]:
        return [row["node_id"] for row in sorted(
            matched, key=lambda r: (-r[field], r["baseline_rank"], r["node_id"]),
        )[:request.top_k]]

    baseline_ids = list(request.baseline_ids)
    relevance_ids, proposed_ids = ranked("relevance"), ranked("score")
    # Matched holdout is exactly one case; multiple conflicting human
    # judgments for the same version remain ambiguous, not negative.
    useful = {node_id for (_, node_id), v in holdout.items() if v == {"useful"}}
    not_useful = {node_id for (_, node_id), v in holdout.items() if v == {"not_useful"}}
    ambiguous = {node_id for (_, node_id), v in holdout.items() if len(v) > 1}
    protected = set(request.protected_ids)
    candidate_ids = set(candidates)
    canonical_request = json.dumps(
        request.model_dump(mode="json"), sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False,
    ).encode("utf-8")
    count = len(candidates)
    judged = len(useful) + len(not_useful)
    return {
        "mode": "shadow-only", "graph_id": request.graph_id, "context": request.context,
        "top_k": request.top_k, "baseline_kind": request.baseline_kind,
        "cutoff_at": request.cutoff_at, "evaluation_at": request.evaluation_at,
        "request_sha256": hashlib.sha256(canonical_request).hexdigest(),
        "snapshot_at": request.snapshot_at,
        "snapshot_sha256": request.snapshot_sha256,
        "heldout_episode_id": request.heldout_episode_id,
        "eligible_total": request.eligible_total, "candidate_count": count,
        "protected_total": len(protected),
        "protected_candidate_count": len(protected & candidate_ids),
        "protected_outside_window_count": len(protected - candidate_ids),
        "baseline_outside_window_count": len(set(baseline_ids) - candidate_ids),
        "window_coverage": count / request.eligible_total if request.eligible_total else None,
        "judged_candidate_count": judged, "useful_candidate_count": len(useful),
        "ambiguous_candidate_count": len(ambiguous),
        "unobserved_candidate_count": count - judged - len(ambiguous),
        "training_ignored": training_ignored, "holdout_ignored": holdout_ignored,
        "candidates": rows, "baseline_ids": baseline_ids,
        "relevance_ids": relevance_ids, "proposed_ids": proposed_ids,
        "baseline_metrics": _metrics(baseline_ids, useful, not_useful, ambiguous, protected),
        "relevance_metrics": _metrics(relevance_ids, useful, not_useful, ambiguous, protected),
        "proposed_metrics": _metrics(proposed_ids, useful, not_useful, ambiguous, protected),
    }
