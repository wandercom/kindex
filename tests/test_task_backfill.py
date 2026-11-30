"""Evidence-backed task graph backfill behavior."""

from __future__ import annotations

import json

import pytest

from kindex.config import Config
from kindex.store import Store
from kindex.task_backfill import run_backfill
from kindex.tasks import claim_task, create_task, get_task


@pytest.fixture
def store(tmp_path):
    graph = Store(Config(data_dir=str(tmp_path)))
    yield graph
    graph.close()


def _plan(task_id: str, target_id: str, version: int = 1) -> dict:
    return {
        "version": 1,
        "entries": [{
            "task_id": task_id,
            "expected_version": version,
            "evidence": [{
                "id": "linear:TOOL-9000",
                "source": "linear",
                "locator": "https://linear.app/wander/issue/TOOL-9000",
                "state": "Done",
                "outcome": "The exact requested graph backfill was implemented and verified.",
                "observed_at": "2026-11-30T12:00:00Z",
            }],
            "links": [{
                "target_id": target_id,
                "relationship": "relates_to",
                "evidence_refs": ["linear:TOOL-9000"],
                "reason": "The owning issue records the implementation outcome.",
            }],
            "completion": {
                "evidence_refs": ["linear:TOOL-9000"],
                "scope_matches": True,
                "outcome_satisfied": True,
                "rationale": "The issue scope and task outcome match exactly.",
            },
        }],
    }


def test_dry_run_then_apply_and_replay_is_idempotent(store):
    task_id = create_task(store, "Backfill exact task links")
    session_id = store.add_node("backfill-session", node_type="session", queue_embedding=False)
    plan = _plan(task_id, session_id)

    preview = run_backfill(store, plan, actor="test-agent")
    assert preview["mode"] == "dry_run"
    assert preview["entries"][0]["links"][0]["status"] == "add"
    assert store.conn.execute("SELECT COUNT(*) FROM edges WHERE from_id=?", (task_id,)).fetchone()[0] == 0

    applied = run_backfill(store, plan, actor="test-agent", apply=True)
    assert applied["summary"]["links_planned"] == 1
    assert applied["summary"]["links_added"] == 1
    assert applied["entries"][0]["links"][0]["status"] == "added"
    assert applied["entries"][0]["close"] == "completed"
    assert get_task(store, task_id)["extra"]["task_status"] == "done"
    provenance = store.conn.execute("SELECT provenance FROM edges WHERE from_id=? AND to_id=?",
                                    (task_id, session_id)).fetchone()[0]
    assert json.loads(provenance)["evidence"][0]["locator"].endswith("TOOL-9000")

    replay = run_backfill(store, plan, actor="test-agent", apply=True)
    assert replay["summary"]["links_planned"] == 0
    assert replay["summary"]["links_existing"] == 1
    assert replay["entries"][0]["status"] == "already_terminal"
    assert replay["entries"][0]["links"][0]["status"] == "existing"
    assert replay["entries"][0]["close"] == "already_terminal"
    assert store.conn.execute("SELECT COUNT(*) FROM edges WHERE from_id=? AND to_id=?",
                              (task_id, session_id)).fetchone()[0] == 1


def test_ambiguous_external_terminal_state_cannot_close_task(store):
    task_id = create_task(store, "Keep ambiguous task open")
    session_id = store.add_node("ambiguous-session", node_type="session", queue_embedding=False)
    plan = _plan(task_id, session_id)
    plan["entries"][0]["evidence"][0].update({
        "source": "github_pr",
        "id": "github_pr:wandercom/kindex#9000",
        "locator": "https://github.com/wandercom/kindex/pull/9000",
        "state": "closed",
    })
    plan["entries"][0]["links"][0]["evidence_refs"] = ["github_pr:wandercom/kindex#9000"]
    plan["entries"][0]["completion"]["evidence_refs"] = ["github_pr:wandercom/kindex#9000"]

    result = run_backfill(store, plan, actor="test-agent", apply=True)

    assert not result["ok"]
    assert "requires Linear Done or a merged GitHub PR" in result["errors"][0]
    assert get_task(store, task_id)["extra"]["task_status"] == "open"
    assert store.conn.execute("SELECT COUNT(*) FROM edges WHERE from_id=?", (task_id,)).fetchone()[0] == 0


def test_recorded_decision_with_active_owner_can_close_discussion_task(store):
    task_id = create_task(store, "Close discussion after recording decision and owner")
    decision_id = store.add_node("resolved decision", node_type="decision", queue_embedding=False)
    plan = _plan(task_id, decision_id)
    entry = plan["entries"][0]
    entry["evidence"] = [
        {"id": f"decision:{decision_id}", "source": "kindex_decision",
         "locator": f"kindex://node/{decision_id}", "state": "recorded",
         "outcome": "The decision records the exact resolved discussion outcome.",
         "observed_at": "2026-11-30T12:00:00Z"},
        {"id": "linear:TOOL-9001", "source": "linear",
         "locator": "https://linear.app/wander/issue/TOOL-9001",
         "state": "Backlog", "outcome": "The remaining implementation work is assigned to this active issue.",
         "observed_at": "2026-11-30T12:00:00Z"},
    ]
    entry["links"][0]["evidence_refs"] = [f"decision:{decision_id}", "linear:TOOL-9001"]
    entry["completion"] = {
        "mode": "captured_by_owner",
        "owner_ref": "linear:TOOL-9001",
        "evidence_refs": [f"decision:{decision_id}", "linear:TOOL-9001"],
        "scope_matches": True,
        "outcome_satisfied": True,
        "rationale": "The discussion is resolved and remaining work has an active owner.",
    }

    result = run_backfill(store, plan, actor="test-agent", apply=True)

    assert result["entries"][0]["close"] == "completed"
    assert get_task(store, task_id)["extra"]["task_status"] == "done"


def test_already_completed_task_is_preserved_as_replay_case(store):
    task_id = create_task(store, "Already completed task")
    session_id = store.add_node("completed-session", node_type="session", queue_embedding=False)
    from kindex.tasks import complete_task

    complete_task(store, task_id, actor="test-agent")
    plan = _plan(task_id, session_id, version=1)

    result = run_backfill(store, plan, actor="test-agent", apply=True)

    assert result["entries"][0]["status"] == "already_terminal"
    assert result["entries"][0]["close"] == "already_terminal"
    assert store.conn.execute("SELECT COUNT(*) FROM edges WHERE from_id=?", (task_id,)).fetchone()[0] == 0


def test_changed_version_is_skipped_without_writing_links(store):
    task_id = create_task(store, "Task whose version changed")
    session_id = store.add_node("version-session", node_type="session", queue_embedding=False)
    plan = _plan(task_id, session_id, version=0)

    result = run_backfill(store, plan, actor="test-agent", apply=True)

    assert result["entries"][0]["status"] == "version_changed"
    assert result["entries"][0]["links"][0]["status"] == "add"
    assert store.conn.execute("SELECT COUNT(*) FROM edges WHERE from_id=?", (task_id,)).fetchone()[0] == 0


def test_foreign_live_claim_is_preserved_and_skipped(store):
    task_id = create_task(store, "Task claimed by another agent")
    session_id = store.add_node("claimed-session", node_type="session", queue_embedding=False)
    claim_task(store, task_id, "other-agent", ttl_minutes=60)
    version = get_task(store, task_id)["extra"]["task_version"]
    plan = _plan(task_id, session_id, version=version)

    result = run_backfill(store, plan, actor="test-agent", apply=True)

    assert result["entries"][0]["status"] == "claimed"
    assert get_task(store, task_id)["extra"]["claim"]["agent"] == "other-agent"
    assert get_task(store, task_id)["extra"]["task_status"] == "in_progress"
    assert store.conn.execute("SELECT COUNT(*) FROM edges WHERE from_id=?", (task_id,)).fetchone()[0] == 0
