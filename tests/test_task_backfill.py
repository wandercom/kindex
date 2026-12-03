"""Evidence-backed task graph backfill behavior."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

from kindex import task_backfill, tasks
from kindex.config import Config, load_config
from kindex.store import Store
from kindex.task_backfill import inventory_open_tasks, run_backfill, validate_plan
from kindex.tasks import claim_task, create_task, get_task


@pytest.fixture
def store(tmp_path):
    graph = Store(Config(data_dir=str(tmp_path)))
    yield graph
    graph.close()


def _plan(task_id: str, target_id: str, version: int = 1) -> dict:
    return {
        "version": 1,
        "entries": [
            {
                "task_id": task_id,
                "expected_version": version,
                "evidence": [
                    {
                        "id": "linear:TOOL-9000",
                        "source": "linear",
                        "locator": "https://linear.app/wander/issue/TOOL-9000",
                        "state": "Done",
                        "outcome": "The exact requested graph backfill was implemented and verified.",
                        "observed_at": "2026-11-30T12:00:00Z",
                    }
                ],
                "links": [
                    {
                        "target_id": target_id,
                        "relationship": "relates_to",
                        "evidence_refs": ["linear:TOOL-9000"],
                        "reason": "The owning issue records the implementation outcome.",
                    }
                ],
                "completion": {
                    "evidence_refs": ["linear:TOOL-9000"],
                    "scope_matches": True,
                    "outcome_satisfied": True,
                    "rationale": "The issue scope and task outcome match exactly.",
                },
            }
        ],
    }


def test_dry_run_then_apply_and_replay_is_idempotent(store):
    task_id = create_task(store, "Backfill exact task links")
    session_id = store.add_node(
        "backfill-session", node_type="session", queue_embedding=False
    )
    plan = _plan(task_id, session_id)

    preview = run_backfill(store, plan, actor="test-agent")
    assert preview["mode"] == "dry_run"
    assert preview["entries"][0]["links"][0]["status"] == "add"
    assert (
        store.conn.execute(
            "SELECT COUNT(*) FROM edges WHERE from_id=?", (task_id,)
        ).fetchone()[0]
        == 0
    )

    applied = run_backfill(store, plan, actor="test-agent", apply=True)
    assert applied["summary"]["links_planned"] == 1
    assert applied["summary"]["links_added"] == 1
    assert applied["entries"][0]["links"][0]["status"] == "added"
    assert applied["entries"][0]["close"] == "completed"
    assert get_task(store, task_id)["extra"]["task_status"] == "done"
    receipt = get_task(store, task_id)["extra"]["backfill_resolutions"][0]
    assert receipt["resolution"] == "completed"
    assert receipt["evidence"][0]["id"] == "linear:TOOL-9000"
    provenance = store.conn.execute(
        "SELECT provenance FROM edges WHERE from_id=? AND to_id=?",
        (task_id, session_id),
    ).fetchone()[0]
    assert json.loads(provenance)["records"][0]["evidence"][0]["locator"].endswith(
        "TOOL-9000"
    )

    replay = run_backfill(store, plan, actor="test-agent", apply=True)
    assert replay["summary"]["links_planned"] == 0
    assert replay["summary"]["links_existing"] == 1
    assert replay["entries"][0]["status"] == "already_terminal"
    assert replay["entries"][0]["links"][0]["status"] == "existing"
    assert replay["entries"][0]["close"] == "already_terminal"
    assert (
        store.conn.execute(
            "SELECT COUNT(*) FROM edges WHERE from_id=? AND to_id=?",
            (task_id, session_id),
        ).fetchone()[0]
        == 1
    )


def test_dry_run_does_not_touch_target_access_timestamp(store):
    task_id = create_task(store, "Read-only target preview")
    target_id = store.add_node(
        "read-only-preview-target", node_type="session", queue_embedding=False
    )
    before = store.conn.execute(
        "SELECT last_accessed FROM nodes WHERE id=?", (target_id,)
    ).fetchone()[0]

    run_backfill(store, _plan(task_id, target_id), actor="test-agent")

    after = store.conn.execute(
        "SELECT last_accessed FROM nodes WHERE id=?", (target_id,)
    ).fetchone()[0]
    assert after == before


def test_apply_rolls_back_edges_when_task_completion_fails(store, monkeypatch):
    task_id = create_task(store, "Atomic task completion")
    target_id = store.add_node(
        "atomic target", node_type="session", queue_embedding=False
    )
    plan = _plan(task_id, target_id)
    original = tasks.update_task

    def fail_completion(graph, node_id, **fields):
        if fields.get("task_status") == "done":
            raise ValueError("simulated version conflict")
        return original(graph, node_id, **fields)

    monkeypatch.setattr(task_backfill.tasks, "update_task", fail_completion)

    result = run_backfill(store, plan, actor="test-agent", apply=True)

    assert result["entries"][0]["status"] == "conflict"
    assert result["entries"][0]["links"][0]["status"] == "add"
    assert get_task(store, task_id)["extra"]["task_status"] == "open"
    assert (
        store.conn.execute(
            "SELECT COUNT(*) FROM edges WHERE from_id=?", (task_id,)
        ).fetchone()[0]
        == 0
    )


def test_ambiguous_external_terminal_state_cannot_close_task(store):
    task_id = create_task(store, "Keep ambiguous task open")
    session_id = store.add_node(
        "ambiguous-session", node_type="session", queue_embedding=False
    )
    plan = _plan(task_id, session_id)
    plan["entries"][0]["evidence"][0].update(
        {
            "source": "github_pr",
            "id": "github_pr:wandercom/kindex#9000",
            "locator": "https://github.com/wandercom/kindex/pull/9000",
            "state": "closed",
        }
    )
    plan["entries"][0]["links"][0]["evidence_refs"] = [
        "github_pr:wandercom/kindex#9000"
    ]
    plan["entries"][0]["completion"]["evidence_refs"] = [
        "github_pr:wandercom/kindex#9000"
    ]

    result = run_backfill(store, plan, actor="test-agent", apply=True)

    assert not result["ok"]
    assert "requires Linear Done or a merged GitHub PR" in result["errors"][0]
    assert get_task(store, task_id)["extra"]["task_status"] == "open"
    assert (
        store.conn.execute(
            "SELECT COUNT(*) FROM edges WHERE from_id=?", (task_id,)
        ).fetchone()[0]
        == 0
    )


def test_recorded_decision_with_active_owner_can_close_discussion_task(store):
    task_id = create_task(store, "Close discussion after recording decision and owner")
    decision_id = store.add_node(
        "resolved decision", node_type="decision", queue_embedding=False
    )
    plan = _plan(task_id, decision_id)
    entry = plan["entries"][0]
    entry["evidence"] = [
        {
            "id": f"decision:{decision_id}",
            "source": "kindex_decision",
            "locator": f"kindex://node/{decision_id}",
            "state": "recorded",
            "outcome": "The decision records the exact resolved discussion outcome.",
            "observed_at": "2026-11-30T12:00:00Z",
        },
        {
            "id": "linear:TOOL-9001",
            "source": "linear",
            "locator": "https://linear.app/wander/issue/TOOL-9001",
            "state": "Backlog",
            "outcome": "The remaining implementation work is assigned to this active issue.",
            "observed_at": "2026-11-30T12:00:00Z",
        },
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


def test_superseded_resolution_is_durable_and_distinct_from_completion(store):
    task_id = create_task(store, "Close task explicitly superseded by a decision")
    decision_id = store.add_node(
        "superseding decision", node_type="decision", queue_embedding=False
    )
    plan = _plan(task_id, decision_id)
    entry = plan["entries"][0]
    entry["evidence"] = [
        {
            "id": f"decision:{decision_id}",
            "source": "kindex_decision",
            "locator": f"kindex://node/{decision_id}",
            "state": "recorded",
            "outcome": "The decision explicitly supersedes this task.",
            "observed_at": "2026-11-30T12:00:00Z",
        }
    ]
    entry["links"][0]["evidence_refs"] = [f"decision:{decision_id}"]
    entry["completion"] = {
        "resolution": "superseded",
        "evidence_refs": [f"decision:{decision_id}"],
        "scope_matches": True,
        "outcome_satisfied": True,
        "rationale": "The recorded decision explicitly replaces this task.",
    }

    result = run_backfill(store, plan, actor="test-agent", apply=True)
    completed = get_task(store, task_id)
    receipt = completed["extra"]["backfill_resolutions"][0]

    assert result["entries"][0]["close"] == "superseded"
    assert result["summary"]["tasks_superseded"] == 1
    assert result["summary"]["tasks_closed"] == 0
    assert completed["extra"]["task_status"] == "cancelled"
    assert receipt["resolution"] == "superseded"
    assert receipt["evidence"][0]["id"] == f"decision:{decision_id}"


def test_superseded_resolution_requires_recorded_decision(store):
    task_id = create_task(store, "Reject unsupported supersession")
    target_id = store.add_node(
        "not-a-decision", node_type="session", queue_embedding=False
    )
    plan = _plan(task_id, target_id)
    plan["entries"][0]["completion"]["resolution"] = "superseded"

    result = run_backfill(store, plan, actor="test-agent", apply=True)

    assert not result["ok"]
    assert any("recorded Kindex decision" in error for error in result["errors"])
    assert get_task(store, task_id)["extra"]["task_status"] == "open"


def test_already_completed_task_is_preserved_as_replay_case(store):
    task_id = create_task(store, "Already completed task")
    session_id = store.add_node(
        "completed-session", node_type="session", queue_embedding=False
    )
    from kindex.tasks import complete_task

    complete_task(store, task_id, actor="test-agent")
    plan = _plan(task_id, session_id, version=1)

    result = run_backfill(store, plan, actor="test-agent", apply=True)

    assert result["entries"][0]["status"] == "already_terminal"
    assert result["entries"][0]["close"] == "already_terminal"
    assert (
        store.conn.execute(
            "SELECT COUNT(*) FROM edges WHERE from_id=?", (task_id,)
        ).fetchone()[0]
        == 0
    )


def test_changed_version_is_skipped_without_writing_links(store):
    task_id = create_task(store, "Task whose version changed")
    session_id = store.add_node(
        "version-session", node_type="session", queue_embedding=False
    )
    plan = _plan(task_id, session_id, version=0)

    result = run_backfill(store, plan, actor="test-agent", apply=True)

    assert result["entries"][0]["status"] == "version_changed"
    assert result["entries"][0]["links"][0]["status"] == "add"
    assert (
        store.conn.execute(
            "SELECT COUNT(*) FROM edges WHERE from_id=?", (task_id,)
        ).fetchone()[0]
        == 0
    )


def test_foreign_live_claim_is_preserved_and_skipped(store):
    task_id = create_task(store, "Task claimed by another agent")
    session_id = store.add_node(
        "claimed-session", node_type="session", queue_embedding=False
    )
    claim_task(store, task_id, "other-agent", ttl_minutes=60)
    version = get_task(store, task_id)["extra"]["task_version"]
    plan = _plan(task_id, session_id, version=version)

    result = run_backfill(store, plan, actor="test-agent", apply=True)

    assert result["entries"][0]["status"] == "claimed"
    assert get_task(store, task_id)["extra"]["claim"]["agent"] == "other-agent"
    assert get_task(store, task_id)["extra"]["task_status"] == "in_progress"
    assert (
        store.conn.execute(
            "SELECT COUNT(*) FROM edges WHERE from_id=?", (task_id,)
        ).fetchone()[0]
        == 0
    )


def test_malformed_unhashable_evidence_refs_return_validation_errors(store):
    task_id = create_task(store, "Reject malformed evidence refs")
    target_id = store.add_node(
        "malformed-ref-target", node_type="session", queue_embedding=False
    )
    plan = _plan(task_id, target_id)
    plan["entries"][0]["links"][0]["evidence_refs"] = [["nested"]]

    result = run_backfill(store, plan, actor="test-agent", apply=True)

    assert not result["ok"]
    assert any("evidence_refs" in error for error in result["errors"])
    assert (
        store.conn.execute(
            "SELECT COUNT(*) FROM edges WHERE from_id=?", (task_id,)
        ).fetchone()[0]
        == 0
    )


def test_decision_locator_requires_exact_id_and_existing_decision(store):
    task_id = create_task(store, "Reject mismatched decision locator")
    target_id = store.add_node(
        "decision-target", node_type="session", queue_embedding=False
    )
    decision_id = store.add_node(
        "decision source", node_type="decision", queue_embedding=False
    )
    plan = _plan(task_id, target_id)
    entry = plan["entries"][0]
    entry["evidence"] = [
        {
            "id": f"decision:prefix{decision_id}suffix",
            "source": "kindex_decision",
            "locator": f"kindex://node/{decision_id}",
            "state": "recorded",
            "outcome": "The decision records the exact resolved discussion outcome.",
            "observed_at": "2026-11-30T12:00:00Z",
        }
    ]
    entry["links"][0]["evidence_refs"] = [entry["evidence"][0]["id"]]
    entry["completion"] = {
        "mode": "captured_by_owner",
        "owner_ref": "linear:TOOL-9001",
        "evidence_refs": [entry["evidence"][0]["id"], "linear:TOOL-9001"],
        "scope_matches": True,
        "outcome_satisfied": True,
        "rationale": "The exact discussion is resolved and owned.",
    }
    entry["evidence"].append(
        {
            "id": "linear:TOOL-9001",
            "source": "linear",
            "locator": "https://linear.app/wander/issue/TOOL-9001",
            "state": "Backlog",
            "outcome": "Remaining work has an active owner.",
            "observed_at": "2026-11-30T12:00:00Z",
        }
    )

    assert validate_plan(plan)

    plan["entries"][0]["evidence"][0]["id"] = "decision:ffffffffffff"
    plan["entries"][0]["links"][0]["evidence_refs"][0] = "decision:ffffffffffff"
    plan["entries"][0]["completion"]["evidence_refs"][0] = "decision:ffffffffffff"
    plan["entries"][0]["evidence"][0]["locator"] = "kindex://node/ffffffffffff"

    result = run_backfill(store, plan, actor="test-agent")

    assert result["entries"][0]["status"] == "invalid_decision_evidence"
    assert result["entries"][0]["close"] == "invalid_decision_evidence"
    assert result["summary"]["tasks_ready_to_close"] == 0
    assert result["summary"]["links_planned"] == 0


@pytest.mark.parametrize("owner_state", ["Duplicate", "Closed", "Canceled", "Done"])
def test_closed_or_terminal_owner_cannot_authorize_discussion_completion(
    store, owner_state
):
    task_id = create_task(store, "Require a live owner")
    decision_id = store.add_node(
        "owner-gate decision", node_type="decision", queue_embedding=False
    )
    plan = _plan(task_id, decision_id)
    entry = plan["entries"][0]
    entry["evidence"] = [
        {
            "id": f"decision:{decision_id}",
            "source": "kindex_decision",
            "locator": f"kindex://node/{decision_id}",
            "state": "recorded",
            "outcome": "The decision records the exact resolved discussion outcome.",
            "observed_at": "2026-11-30T12:00:00Z",
        },
        {
            "id": "linear:TOOL-9002",
            "source": "linear",
            "locator": "https://linear.app/wander/issue/TOOL-9002",
            "state": owner_state,
            "outcome": "The issue is cited as the owner.",
            "observed_at": "2026-11-30T12:00:00Z",
        },
    ]
    entry["links"][0]["evidence_refs"] = [f"decision:{decision_id}", "linear:TOOL-9002"]
    entry["completion"] = {
        "mode": "captured_by_owner",
        "owner_ref": "linear:TOOL-9002",
        "evidence_refs": [f"decision:{decision_id}", "linear:TOOL-9002"],
        "scope_matches": True,
        "outcome_satisfied": True,
        "rationale": "The resolved discussion must have a live owner.",
    }

    assert validate_plan(plan)
    result = run_backfill(store, plan, actor="test-agent", apply=True)
    assert not result["ok"]
    assert get_task(store, task_id)["extra"]["task_status"] == "open"


def test_enrich_preserves_edge_weight_and_timestamps_and_replay_is_stable(store):
    task_id = create_task(store, "Preserve edge metadata")
    target_id = store.add_node(
        "existing edge target", node_type="session", queue_embedding=False
    )
    store.add_edge(
        task_id,
        target_id,
        "relates_to",
        weight=0.91,
        provenance="",
        bidirectional=False,
    )
    store.conn.execute(
        "UPDATE edges SET created_at='2019-01-01', updated_at='2020-01-01' WHERE from_id=? AND to_id=?",
        (task_id, target_id),
    )
    plan = _plan(task_id, target_id)

    applied = run_backfill(store, plan, actor="test-agent", apply=True)
    first = store.conn.execute(
        "SELECT weight, provenance, created_at, updated_at FROM edges WHERE from_id=? AND to_id=?",
        (task_id, target_id),
    ).fetchone()
    replay = run_backfill(store, plan, actor="test-agent", apply=True)
    second = store.conn.execute(
        "SELECT weight, provenance, created_at, updated_at FROM edges WHERE from_id=? AND to_id=?",
        (task_id, target_id),
    ).fetchone()

    assert applied["entries"][0]["links"][0]["status"] == "enriched"
    assert replay["entries"][0]["links"][0]["status"] == "existing"
    assert tuple(first) == tuple(second)
    assert first["weight"] == 0.91
    assert first["created_at"] == "2019-01-01"
    assert first["updated_at"] == "2020-01-01"
    assert json.loads(first["provenance"])["records"][0]["reason"]


def test_readiness_counts_exclude_entries_apply_would_skip(store):
    task_id = create_task(store, "Exclude claimed work from readiness")
    target_id = store.add_node(
        "readiness target", node_type="session", queue_embedding=False
    )
    claim_task(store, task_id, "other-agent", ttl_minutes=60)
    version = get_task(store, task_id)["extra"]["task_version"]
    plan = _plan(task_id, target_id, version=version)

    preview = run_backfill(store, plan, actor="test-agent")
    applied = run_backfill(store, plan, actor="test-agent", apply=True)

    for result in (preview, applied):
        assert result["entries"][0]["status"] == "claimed"
        assert result["summary"]["links_planned"] == 0
        assert result["summary"]["tasks_ready_to_close"] == 0
        assert result["summary"]["tasks_skipped"] == 1


def test_task_dependencies_use_task_model_and_rollback_cycles(store):
    task_id = create_task(store, "Task with an explicit prerequisite")
    target_id = create_task(store, "Prerequisite")
    plan = _plan(task_id, target_id)
    plan["entries"][0]["links"][0]["relationship"] = "depends_on"

    applied = run_backfill(store, plan, actor="test-agent", apply=True)

    assert applied["entries"][0]["links"][0]["status"] == "added"
    assert get_task(store, task_id)["extra"]["dependencies"] == [target_id]
    assert (
        store.conn.execute(
            "SELECT COUNT(*) FROM edges WHERE from_id=? AND to_id=? AND type='depends_on'",
            (task_id, target_id),
        ).fetchone()[0]
        == 1
    )
    assert (
        store.conn.execute(
            "SELECT COUNT(*) FROM edges WHERE from_id=? AND to_id=? AND type='depends_on'",
            (target_id, task_id),
        ).fetchone()[0]
        == 0
    )

    cycle_task = create_task(store, "Cycle candidate", dependencies=[target_id])
    cycle_version = get_task(store, cycle_task)["extra"]["task_version"]
    cycle_plan = _plan(
        target_id,
        cycle_task,
        version=get_task(store, target_id)["extra"]["task_version"],
    )
    cycle_plan["entries"][0]["links"][0]["relationship"] = "depends_on"
    before = get_task(store, target_id)["extra"]["task_version"]
    result = run_backfill(store, cycle_plan, actor="test-agent", apply=True)

    assert result["entries"][0]["status"] == "conflict"
    assert get_task(store, target_id)["extra"]["task_version"] == before
    assert (
        store.conn.execute(
            "SELECT COUNT(*) FROM edges WHERE from_id=? AND to_id=? AND type='depends_on'",
            (target_id, cycle_task),
        ).fetchone()[0]
        == 0
    )
    assert get_task(store, cycle_task)["extra"]["task_version"] == cycle_version


def test_inventory_includes_inbound_edges_and_task_dependencies(store):
    task_id = create_task(store, "Inventory inbound neighbors")
    parent_id = create_task(store, "Inbound neighbor")
    store.conn.execute(
        "INSERT INTO edges (from_id,to_id,type,weight,provenance,created_at,updated_at) VALUES (?,?,?,0.5,'','now','now')",
        (parent_id, task_id, "depends_on"),
    )

    result = inventory_open_tasks(store)
    task = next(item for item in result["tasks"] if item["task_id"] == task_id)
    neighbor = next(item for item in task["neighbors"] if item["id"] == parent_id)

    assert neighbor["direction"] == "inbound"
    assert neighbor["relationship"] == "depends_on"


def test_inventory_excludes_archived_legacy_rows_with_open_task_status(store):
    active_id = create_task(store, "Active open task")
    archived_id = create_task(store, "Archived legacy task")
    store.conn.execute("UPDATE nodes SET status='archived' WHERE id=?", (archived_id,))

    result = inventory_open_tasks(store)

    ids = {item["task_id"] for item in result["tasks"]}
    assert active_id in ids
    assert archived_id not in ids


def test_cli_inventory_and_database_error_use_json_envelopes(tmp_path):
    data_dir = tmp_path / "kindex-data"
    data_dir.mkdir()
    empty_graph = Store(
        load_config(project_path=".", data_dir=str(data_dir)),
        manage_project_storage=False,
    )
    _ = empty_graph.conn
    empty_graph.close()
    good = subprocess.run(
        [
            sys.executable,
            "-m",
            "kindex.task_backfill",
            "--data-dir",
            str(data_dir),
            "--inventory",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert good.returncode == 0
    assert json.loads(good.stdout)["mode"] == "inventory"

    corrupt_dir = tmp_path / "corrupt-data"
    corrupt_dir.mkdir()
    (corrupt_dir / "kindex.db").write_text("not a sqlite database", encoding="utf-8")
    bad = subprocess.run(
        [
            sys.executable,
            "-m",
            "kindex.task_backfill",
            "--data-dir",
            str(corrupt_dir),
            "--inventory",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad.returncode == 2
    assert json.loads(bad.stderr)["ok"] is False
