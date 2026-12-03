"""Read-only task evidence discovery and conservative classification tests."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from kindex.config import Config
from kindex.store import Store
from kindex.task_backfill_discovery import (
    EvidenceCollector,
    SourceSnapshot,
    classify_discovery,
    discover_tasks,
    load_source_snapshot,
)
from kindex.tasks import create_task, get_task


@pytest.fixture
def store(tmp_path):
    graph = Store(Config(data_dir=str(tmp_path)))
    yield graph
    graph.close()


def _snapshot(now: datetime | None = None, *, linear=(), github=()) -> SourceSnapshot:
    captured_at = (now or datetime.now(timezone.utc)).isoformat()
    return SourceSnapshot(
        captured_at,
        linear={
            item["identifier"]: {**item, "observed_at": captured_at} for item in linear
        },
        github={
            item["repository"].casefold() + "#" + str(item["number"]): {
                **item,
                "observed_at": captured_at,
            }
            for item in github
        },
    )


def _github(repo="wandercom/kindex", number=122, **fields):
    return {
        "repository": repo,
        "number": number,
        "url": f"https://github.com/{repo}/pull/{number}",
        "state": "closed",
        "merged_at": "2026-11-30T12:00:00Z",
        **fields,
    }


def _linear(identifier="PLAT-123", **fields):
    return {
        "identifier": identifier,
        "id": identifier,
        "url": f"https://linear.app/wander/issue/{identifier}",
        "status": "Done",
        "status_type": "completed",
        **fields,
    }


def test_exact_and_neighbor_sources_are_preserved_without_graph_writes(store):
    task_id = create_task(store, "Investigate PLAT-123 follow-up")
    neighbor_id = store.add_node(
        "Related implementation wandercom/kindex#122",
        node_type="decision",
        queue_embedding=False,
    )
    store.add_edge(task_id, neighbor_id, "context_of", provenance="fixture")
    before_edges = store.conn.execute("SELECT COUNT(*) FROM edges").fetchone()[0]
    collector = EvidenceCollector(
        store,
        source_snapshot=_snapshot(linear=[_linear()], github=[_github()]),
        top_k=4,
        max_queries=4,
    )

    result = collector.collect(get_task(store, task_id))

    refs = [item for item in result["evidence"] if item["source_class"] == "external"]
    assert {item["source_identifier"] for item in refs} == {
        "PLAT-123",
        "wandercom/kindex#122",
    }
    assert any("task_text_exact_ref" in item["routes"] for item in refs)
    assert any("neighbor_exact_ref" in item["routes"] for item in refs)
    assert all(item["source_observed_at"] for item in refs)
    assert result["classification"] == "acted_on_still_open"
    assert (
        store.conn.execute("SELECT COUNT(*) FROM edges").fetchone()[0] == before_edges
    )
    assert get_task(store, task_id)["extra"]["task_status"] == "open"


def test_same_external_source_found_by_multiple_routes_is_deduplicated(store):
    task_id = create_task(store, "Follow-up for wandercom/kindex#122")
    neighbor_id = store.add_node(
        "PR: https://github.com/wandercom/kindex/pull/122",
        node_type="session",
        queue_embedding=False,
    )
    store.add_edge(task_id, neighbor_id, "relates_to", provenance="fixture")

    result = EvidenceCollector(
        store, source_snapshot=_snapshot(github=[_github()])
    ).collect(get_task(store, task_id))

    refs = [
        item
        for item in result["evidence"]
        if item.get("source_identifier") == "wandercom/kindex#122"
    ]
    assert len(refs) == 1
    assert {"task_text_exact_ref", "neighbor_exact_ref", "indexed_history_ref"} <= set(
        refs[0]["routes"]
    )
    assert result["classification"] == "acted_on_still_open"


def test_exact_task_id_history_supports_a_qualified_external_reference(store):
    task_id = create_task(store, "Check a handoff follow-up")
    store.add_node(
        "Worker history",
        node_type="session",
        content=(
            f"task_id={task_id}; follow-up PR wandercom/kindex#122. "
            "Stop report, stop receipt, CompleteTask, terminal report, "
            "and successor status are historical prose only."
        ),
        queue_embedding=False,
    )

    result = EvidenceCollector(
        store, source_snapshot=_snapshot(github=[_github()]), top_k=8
    ).collect(get_task(store, task_id))

    pr = next(
        item
        for item in result["evidence"]
        if item.get("source_identifier") == "wandercom/kindex#122"
    )
    assert "indexed_task_id_history_ref" in pr["routes"]
    assert result["classification"] == "acted_on_still_open"
    assert all("markers" not in item for item in result["evidence"])


def test_cross_repo_similar_subject_is_context_not_completion(store):
    task_id = create_task(store, "Refactor booking API client contract")
    store.add_node(
        "Refactor booking API client contract in another repository",
        node_type="concept",
        content="Similar title only; no exact task reference or implementation evidence.",
        queue_embedding=False,
    )

    result = EvidenceCollector(store, source_snapshot=_snapshot()).collect(
        get_task(store, task_id)
    )

    assert result["classification"] == "unknown"
    assert not any(item["source_class"] == "external" for item in result["evidence"])


def test_partial_merged_pr_and_missing_scope_proof_stay_open(store):
    task_id = create_task(
        store,
        "Verify all post-deploy check-ins and investigate any remaining stale monitor; PR wandercom/wander#20315",
    )
    snapshot = _snapshot(github=[_github("wandercom/wander", 20315)])

    result = EvidenceCollector(store, source_snapshot=snapshot).collect(
        get_task(store, task_id)
    )

    assert result["classification"] == "acted_on_still_open"
    assert result["classification"] != "verified_complete"


def test_stale_external_snapshot_is_retained_as_stale_but_not_authoritative(store):
    task_id = create_task(store, "Check PLAT-123")
    now = datetime(2026, 12, 2, tzinfo=timezone.utc)
    old = _snapshot(now - timedelta(days=3), linear=[_linear()])

    result = EvidenceCollector(store, source_snapshot=old, now=now).collect(
        get_task(store, task_id)
    )

    external = next(
        item for item in result["evidence"] if item["source_class"] == "external"
    )
    assert external["source_state"] == "stale_observation"
    assert result["classification"] == "unknown"


def test_duplicate_source_snapshot_identities_are_conflicted(tmp_path):
    capture = "2026-12-02T12:00:00Z"
    rows = [_github(), _github(repo="WanderCom/Kindex")]
    path = tmp_path / "sources.json"
    path.write_text(
        json.dumps({"version": 1, "captured_at": capture, "github_prs": rows}),
        encoding="utf-8",
    )

    snapshot = load_source_snapshot(path)

    assert snapshot.conflicts == {"github_pr:wandercom/kindex#122"}
    assert (
        snapshot.github["wandercom/kindex#122"]["conflict"]
        == "duplicate_snapshot_identity"
    )
    assert "invalid_or_conflicting_github_source" in snapshot.warnings


def test_verified_outcome_requires_terminal_exact_source_and_scope_receipt():
    now = datetime.now(timezone.utc)
    captured_at = now.isoformat()
    task = {"id": "task-1", "extra": {"task_status": "open"}}
    exact = {
        "source_class": "external",
        "source_state": "merged",
        "routes": ["task_text_exact_ref"],
        "scope_matches": True,
        "outcome_satisfied": True,
        "scope_task_id": "task-1",
        "scope_reviewed_by": "reviewer",
        "scope_reviewed_at": captured_at,
        "source_observed_at": captured_at,
        "scope_evidence": "The exact requested behavior appears in the verified diff.",
    }
    assert classify_discovery(task, [exact], now=now) == (
        "verified_complete",
        "exact_source_with_recorded_scope_evidence",
    )
    exact["scope_evidence"] = ""
    assert classify_discovery(task, [exact], now=now)[0] == "acted_on_still_open"


def test_verified_supersession_requires_trusted_exact_decision(store):
    task_id = create_task(store, "Optional diagnostic follow-up")
    decision_id = store.add_node(
        "Supersede optional diagnostic",
        node_type="decision",
        extra={
            "task_resolution": {
                "task_id": task_id,
                "resolution": "superseded",
                "verified": True,
            }
        },
        queue_embedding=False,
    )
    store.add_edge(task_id, decision_id, "context_of", provenance="fixture")

    untrusted = EvidenceCollector(store, source_snapshot=_snapshot()).collect(
        get_task(store, task_id)
    )
    assert untrusted["classification"] != "verified_superseded"

    store.verify_node(decision_id, verified_by="test", prov_method="test fixture")
    trusted = EvidenceCollector(store, source_snapshot=_snapshot()).collect(
        get_task(store, task_id)
    )
    assert trusted["classification"] == "verified_superseded"


def test_discover_tasks_rejects_overlarge_cohorts_and_inactive_defaults(store):
    task_id = create_task(store, "Active task")
    store.conn.execute("UPDATE nodes SET status='archived' WHERE id=?", (task_id,))

    default = discover_tasks(store, source_snapshot=_snapshot())
    explicit = discover_tasks(
        store, task_ids=[task_id], source_snapshot=_snapshot(), include_inactive=True
    )

    assert default["tasks_reviewed"] == 0
    assert explicit["tasks_reviewed"] == 1
    assert explicit["read_only"] is True


def test_source_snapshot_rejects_identifier_url_mismatch(tmp_path):
    capture = "2026-12-02T12:00:00Z"
    path = tmp_path / "sources.json"
    path.write_text(
        json.dumps(
            {
                "version": 1,
                "captured_at": capture,
                "linear_issues": [
                    {
                        "identifier": "PLAT-123",
                        "id": "PLAT-124",
                        "url": "https://linear.app/wander/issue/PLAT-123",
                        "status": "Done",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    snapshot = load_source_snapshot(path)

    assert snapshot.linear == {}
    assert "invalid_or_conflicting_linear_source" in snapshot.warnings
