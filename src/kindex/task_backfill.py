"""Reviewable, evidence-bearing backfills for graph-connected Kindex tasks."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from . import tasks
from .config import load_config
from .privacy import redact
from .store import SchemaMigrationError, Store, _utc_now
from .task_backfill_discovery import discover_tasks, load_source_snapshot

PLAN_VERSION = 1
TERMINAL_EVIDENCE = {"linear": {"done"}, "github_pr": {"merged"}}
TARGET_TYPES = {
    "concept",
    "session",
    "decision",
    "project",
    "artifact",
    "document",
    "question",
    "task",
}
ACTIVE_OWNER_STATES = {
    "backlog",
    "todo",
    "open",
    "unstarted",
    "started",
    "in progress",
    "triage",
    "blocked",
}
MAX_PROVENANCE_RECORDS = 32
MAX_PROVENANCE_BYTES = 256 * 1024


class _StrictModel(BaseModel):
    model_config = ConfigDict(
        strict=True, extra="forbid", frozen=True, str_strip_whitespace=True
    )


class Evidence(_StrictModel):
    id: str = Field(min_length=1, max_length=128)
    source: Literal["linear", "github_pr", "kindex_decision"]
    locator: str = Field(min_length=1, max_length=512)
    state: str = Field(min_length=1, max_length=64)
    outcome: str = Field(min_length=1, max_length=4000)
    observed_at: str = Field(min_length=1, max_length=64)

    @model_validator(mode="after")
    def exact_locator_and_time(self):
        parsed = urlparse(self.locator)
        if self.source == "linear":
            if not (
                parsed.scheme == "https"
                and parsed.hostname == "linear.app"
                and parsed.username is None
                and parsed.password is None
                and re.fullmatch(
                    r"/[^/]+/issue/[A-Z0-9]+-\d+(?:/[^/]+)?/?", parsed.path
                )
            ):
                raise ValueError("locator must identify an exact Linear issue URL")
        elif self.source == "github_pr":
            if not (
                parsed.scheme == "https"
                and parsed.hostname == "github.com"
                and parsed.username is None
                and parsed.password is None
                and re.fullmatch(r"/[^/]+/[^/]+/pull/\d+/?", parsed.path)
            ):
                raise ValueError(
                    "locator must identify an exact GitHub pull request URL"
                )
        else:
            if not self.locator.startswith("kindex://node/"):
                raise ValueError("locator must identify an exact Kindex decision node")
            node_id = self.locator.removeprefix("kindex://node/")
            if not node_id or self.id != f"decision:{node_id}":
                raise ValueError(
                    "decision evidence id must exactly match its locator node id"
                )
        try:
            observed = datetime.fromisoformat(self.observed_at.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError("observed_at must be an ISO timestamp") from exc
        if observed.tzinfo is None:
            raise ValueError("observed_at must include a timezone")
        if observed > datetime.now(timezone.utc).replace(microsecond=0):
            raise ValueError("observed_at cannot be in the future")
        return self


class LinkSpec(_StrictModel):
    target_id: str = Field(min_length=1, max_length=128)
    relationship: Literal["relates_to", "context_of", "implements", "depends_on"] = (
        "relates_to"
    )
    evidence_refs: list[str] = Field(min_length=1, max_length=32)
    reason: str = Field(min_length=1, max_length=2000)


class Completion(_StrictModel):
    evidence_refs: list[str] = Field(min_length=1, max_length=32)
    scope_matches: Literal[True]
    outcome_satisfied: Literal[True]
    rationale: str = Field(min_length=1, max_length=2000)
    resolution: Literal["completed", "superseded"] = "completed"
    mode: Literal["terminal", "captured_by_owner"] = "terminal"
    owner_ref: str | None = Field(default=None, max_length=128)


class PlanEntry(_StrictModel):
    task_id: str = Field(min_length=1, max_length=128)
    expected_version: int = Field(ge=0)
    evidence: list[Evidence] = Field(default_factory=list, max_length=64)
    links: list[LinkSpec] = Field(default_factory=list, max_length=64)
    completion: Completion | None = None

    @model_validator(mode="after")
    def validate_references_and_completion(self):
        evidence_by_id = {item.id: item for item in self.evidence}
        if len(evidence_by_id) != len(self.evidence):
            raise ValueError("evidence ids must be unique")
        link_keys = [(item.target_id, item.relationship) for item in self.links]
        if len(set(link_keys)) != len(link_keys):
            raise ValueError("target/relationship link pairs must be unique")
        for link in self.links:
            if link.target_id == self.task_id:
                raise ValueError("a task cannot link to itself")
            if len(set(link.evidence_refs)) != len(link.evidence_refs):
                raise ValueError("link evidence_refs must be unique")
            if any(ref not in evidence_by_id for ref in link.evidence_refs):
                raise ValueError("link evidence_refs must name evidence in this entry")
        if self.completion is not None:
            completion = self.completion
            if len(set(completion.evidence_refs)) != len(completion.evidence_refs):
                raise ValueError("completion evidence_refs must be unique")
            if any(ref not in evidence_by_id for ref in completion.evidence_refs):
                raise ValueError(
                    "completion evidence_refs must name evidence in this entry"
                )
            selected = [evidence_by_id[ref] for ref in completion.evidence_refs]
            if completion.resolution == "superseded":
                decision = any(
                    item.source == "kindex_decision"
                    and item.state.casefold() in {"recorded", "verified"}
                    for item in selected
                )
                if completion.mode != "terminal" or not decision:
                    raise ValueError(
                        "superseded resolution requires a recorded Kindex decision"
                    )
                if completion.owner_ref is not None:
                    raise ValueError(
                        "owner_ref is only valid for captured_by_owner completion"
                    )
            elif completion.mode == "terminal":
                terminal = any(
                    item.state.casefold() in TERMINAL_EVIDENCE.get(item.source, set())
                    for item in selected
                )
                if not terminal:
                    raise ValueError(
                        "completion requires Linear Done or a merged GitHub PR"
                    )
                if completion.owner_ref is not None:
                    raise ValueError(
                        "owner_ref is only valid for captured_by_owner completion"
                    )
            else:
                decision = any(
                    item.source == "kindex_decision"
                    and item.state.casefold() in {"recorded", "verified"}
                    for item in selected
                )
                owner = evidence_by_id.get(completion.owner_ref or "")
                state = (
                    " ".join(
                        owner.state.casefold()
                        .replace("_", " ")
                        .replace("-", " ")
                        .split()
                    )
                    if owner
                    else ""
                )
                if (
                    not decision
                    or owner is None
                    or owner.source != "linear"
                    or owner.id not in completion.evidence_refs
                    or state not in ACTIVE_OWNER_STATES
                ):
                    raise ValueError(
                        "captured_by_owner requires a recorded decision and an explicitly active Linear owner"
                    )
        return self


class BackfillPlan(_StrictModel):
    version: Literal[PLAN_VERSION]
    entries: list[PlanEntry] = Field(max_length=10000)

    @model_validator(mode="after")
    def unique_tasks(self):
        task_ids = [entry.task_id for entry in self.entries]
        if len(set(task_ids)) != len(task_ids):
            raise ValueError("task_id values must be unique")
        return self


def _text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip()) and len(value) <= 128


def validate_plan(plan: dict) -> list[str]:
    """Validate a reviewed evidence plan before touching the graph."""
    try:
        BackfillPlan.model_validate(plan)
    except ValidationError as exc:
        return [
            f"{'.'.join(str(part) for part in item['loc'])}: {item['msg']}"
            for item in exc.errors(include_url=False, include_input=False)
        ]
    return []


def _edge(store: Store, source: str, target: str, relationship: str):
    return store.conn.execute(
        "SELECT * FROM edges WHERE from_id=? AND to_id=? AND type=?",
        (source, target, relationship),
    ).fetchone()


def _task_readiness(task: dict | None, entry: dict, actor: str) -> str:
    if not task:
        return "missing_task"
    extra = task.get("extra") or {}
    status = extra.get("task_status", "open")
    if status in ("done", "cancelled"):
        return "already_terminal"
    if status not in ("open", "in_progress"):
        return "invalid_task_status"
    if int(extra.get("task_version", 0)) != entry["expected_version"]:
        return "version_changed"
    claim = extra.get("claim")
    if claim and not tasks._claim_expired(claim) and claim.get("agent") != actor:
        return "claimed"
    return "ready"


def _link_record(entry: dict, spec: dict) -> dict:
    evidence = {item["id"]: item for item in entry.get("evidence", [])}
    selected = [evidence[ref] for ref in spec["evidence_refs"]]
    value = redact(
        {
            "task_id": entry["task_id"],
            "target_id": spec["target_id"],
            "relationship": spec["relationship"],
            "reason": spec["reason"],
            "evidence": selected,
        }
    )
    digest = hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
    ).hexdigest()
    return {
        "record_id": digest,
        "reason": value["reason"],
        "evidence": value["evidence"],
    }


def _unpack_provenance(value: str) -> tuple[str, list[dict]]:
    """Flatten provenance written by this runner while retaining all prior text."""
    prior, records = value or "", []
    while prior:
        try:
            parsed = json.loads(prior)
        except (TypeError, json.JSONDecodeError):
            break
        if (
            not isinstance(parsed, dict)
            or parsed.get("kind") != "kindex-task-backfill-v1"
        ):
            break
        nested = parsed.get("prior_provenance", "")
        if isinstance(parsed.get("records"), list):
            records = parsed["records"] + records
        elif parsed.get("record_id"):
            records = [
                {
                    "record_id": parsed["record_id"],
                    "reason": parsed.get("reason", ""),
                    "evidence": parsed.get("evidence", []),
                }
            ] + records
        prior = nested if isinstance(nested, str) else ""
    return prior, records


def _provenance_for(prior: str, record: dict) -> tuple[str, bool]:
    original, records = _unpack_provenance(prior)
    if any(
        isinstance(item, dict) and item.get("record_id") == record["record_id"]
        for item in records
    ):
        return prior, False
    if len(records) >= MAX_PROVENANCE_RECORDS:
        raise ValueError("edge provenance record limit reached")
    serialized = json.dumps(
        {
            "kind": "kindex-task-backfill-v1",
            "prior_provenance": original,
            "records": [*records, record],
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    if len(serialized.encode("utf-8")) > MAX_PROVENANCE_BYTES:
        raise ValueError("edge provenance size limit reached")
    return serialized, True


def _edge_status(store: Store, entry: dict, spec: dict, target_type: str) -> str:
    relationship = spec["relationship"]
    forward = _edge(store, entry["task_id"], spec["target_id"], relationship)
    if not forward:
        return "add"
    bidirectional = not (relationship == "depends_on" and target_type == "task")
    edges = [forward]
    if bidirectional:
        reverse = _edge(store, spec["target_id"], entry["task_id"], relationship)
        if reverse:
            edges.append(reverse)
        else:
            return "enrich"
    try:
        record = _link_record(entry, spec)
        changed = any(_provenance_for(edge["provenance"], record)[1] for edge in edges)
    except ValueError:
        return "provenance_limit"
    return "enrich" if changed else "existing"


def _write_evidence_edge(
    store: Store, entry: dict, spec: dict, actor: str, *, target_type: str
) -> str:
    """Atomically add/enrich evidence while retaining existing edge metadata."""
    conn = store.conn
    record = _link_record(entry, spec)
    relationship = spec["relationship"]
    bidirectional = not (relationship == "depends_on" and target_type == "task")
    now = _utc_now()
    forward = _edge(store, entry["task_id"], spec["target_id"], relationship)
    result_status = "added" if not forward else "existing"
    provenance_changed = False
    for left, right, weight in (
        (entry["task_id"], spec["target_id"], 0.6),
        *([(spec["target_id"], entry["task_id"], 0.48)] if bidirectional else []),
    ):
        existing = _edge(store, left, right, relationship)
        if existing:
            provenance, needs_update = _provenance_for(existing["provenance"], record)
            if needs_update:
                conn.execute(
                    "UPDATE edges SET provenance=? WHERE from_id=? AND to_id=? AND type=?",
                    (provenance, left, right, relationship),
                )
                provenance_changed = True
            continue
        provenance, _ = _provenance_for("", record)
        conn.execute(
            """INSERT INTO edges (from_id,to_id,type,weight,provenance,created_at,updated_at)
               VALUES (?,?,?,?,?,?,?)""",
            (left, right, relationship, weight, provenance, now, now),
        )
        provenance_changed = True
        if left == entry["task_id"]:
            result_status = "added" if not forward else "enriched"
    if forward and provenance_changed:
        result_status = "enriched"
    store._log_in_transaction(
        conn,
        "add_edge",
        f"{entry['task_id']}->{spec['target_id']}",
        "",
        actor,
        {"type": relationship, "evidence_backfill": True},
    )
    return result_status


def _record_resolution(store: Store, task: dict, entry: dict, actor: str) -> dict:
    """Store completion or supersession evidence in task metadata idempotently."""
    completion = entry["completion"]
    evidence_by_id = {item["id"]: item for item in entry["evidence"]}
    evidence = [evidence_by_id[ref] for ref in completion["evidence_refs"]]
    payload = redact(
        {
            "kind": "kindex-task-resolution-v1",
            "resolution": completion["resolution"],
            "rationale": completion["rationale"],
            "evidence": evidence,
            "actor": actor,
        }
    )
    record_id = hashlib.sha256(
        json.dumps(
            payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
    ).hexdigest()
    record = {**payload, "record_id": record_id, "recorded_at": _utc_now()}
    extra = task.get("extra") or {}
    receipts = list(extra.get("backfill_resolutions", []))
    if any(
        isinstance(item, dict) and item.get("record_id") == record_id
        for item in receipts
    ):
        return task
    if len(receipts) >= MAX_PROVENANCE_RECORDS:
        raise ValueError("task resolution record limit reached")
    receipts.append(record)
    extra["backfill_resolutions"] = receipts
    task["extra"] = extra
    return tasks._write_task(store, task)


def _preview_entry(store: Store, entry: dict, actor: str) -> dict:
    task = tasks.get_task(store, entry["task_id"])
    if not task:
        return {
            "task_id": entry["task_id"],
            "status": "missing_task",
            "links": [],
            "close": "missing_task" if entry.get("completion") else "none",
        }
    extra = task.get("extra") or {}
    readiness = _task_readiness(task, entry, actor)
    links = []
    for spec in entry.get("links", []):
        target = store.peek_node(spec["target_id"])
        if not target:
            links.append({"target_id": spec["target_id"], "status": "missing_target"})
        elif target.get("type") not in TARGET_TYPES:
            links.append(
                {"target_id": target["id"], "status": "unsupported_target_type"}
            )
        else:
            edge_status = _edge_status(store, entry, spec, target["type"])
            links.append(
                {
                    "target_id": target["id"],
                    "target_type": target["type"],
                    "relationship": spec["relationship"],
                    "status": edge_status,
                }
            )
    if readiness == "ready" and any(
        link["status"]
        in {"missing_target", "unsupported_target_type", "provenance_limit"}
        for link in links
    ):
        readiness = "invalid_link_target"
    if readiness == "ready":
        for item in entry.get("evidence", []):
            if item["source"] == "kindex_decision":
                node_id = item["locator"].removeprefix("kindex://node/")
                node = store.peek_node(node_id)
                if not node or node.get("type") != "decision":
                    readiness = "invalid_decision_evidence"
                    break
    close = "none" if entry.get("completion") is None else readiness
    return {
        "task_id": task["id"],
        "title": task["title"],
        "status": readiness,
        "task_status": extra.get("task_status", "open"),
        "current_version": int(extra.get("task_version", 0)),
        "links": links,
        "close": close,
    }


def run_backfill(store: Store, plan: dict, *, actor: str, apply: bool = False) -> dict:
    """Plan or apply a curated backfill. Replaying an applied plan is safe."""
    errors = validate_plan(plan)
    if not _text(actor):
        errors.append("actor must be nonempty text")
    if errors:
        return {"ok": False, "errors": errors, "entries": []}
    plan = BackfillPlan.model_validate(plan).model_dump(mode="python")
    results = []
    planned = {"links": 0, "close": 0}
    for entry in plan["entries"]:
        result = _preview_entry(store, entry, actor)
        if result["status"] == "ready":
            planned["links"] += sum(
                link["status"] in {"add", "enrich"} for link in result["links"]
            )
            planned["close"] += int(entry.get("completion") is not None)
        if not apply or result["status"] != "ready":
            results.append(result)
            continue
        initial_link_statuses = [link["status"] for link in result["links"]]
        try:
            with tasks.transaction(store):
                fresh = tasks.get_task(store, entry["task_id"])
                result = _preview_entry(store, entry, actor)
                fresh_readiness = _task_readiness(fresh, entry, actor)
                if fresh_readiness != "ready" or result["status"] != "ready":
                    if fresh_readiness != "ready":
                        result["status"] = fresh_readiness
                    result["close"] = (
                        result["status"] if entry.get("completion") else "none"
                    )
                    results.append(result)
                    continue
                extra = (fresh or {}).get("extra") or {}
                task_dependencies = list(extra.get("dependencies", []))
                new_dependencies = [
                    spec["target_id"]
                    for spec in entry.get("links", [])
                    if spec["relationship"] == "depends_on"
                    and (target := store.peek_node(spec["target_id"]))
                    and target.get("type") == "task"
                    and spec["target_id"] not in task_dependencies
                ]
                if new_dependencies:
                    validated = tasks._dependencies(
                        store, entry["task_id"], task_dependencies + new_dependencies
                    )
                    fresh = tasks.update_task(
                        store,
                        entry["task_id"],
                        actor=actor,
                        expected_version=int(extra.get("task_version", 0)),
                        dependencies=validated,
                    )
                for spec, preview in zip(entry["links"], result["links"], strict=True):
                    if preview["status"] not in {"add", "enrich"}:
                        continue
                    preview["status"] = _write_evidence_edge(
                        store, entry, spec, actor, target_type=preview["target_type"]
                    )
                if entry.get("completion"):
                    latest = tasks.get_task(store, entry["task_id"])
                    latest_version = int(
                        ((latest or {}).get("extra") or {}).get("task_version", 0)
                    )
                    latest = _record_resolution(store, latest, entry, actor)
                    latest_version = int(
                        ((latest or {}).get("extra") or {}).get(
                            "task_version", latest_version
                        )
                    )
                    resolution = entry["completion"]["resolution"]
                    tasks.update_task(
                        store,
                        entry["task_id"],
                        actor=actor,
                        expected_version=latest_version,
                        task_status="cancelled"
                        if resolution == "superseded"
                        else "done",
                    )
                    result["close"] = (
                        "superseded" if resolution == "superseded" else "completed"
                    )
                latest = tasks.get_task(store, entry["task_id"])
                if latest:
                    result["current_version"] = int(
                        (latest.get("extra") or {}).get("task_version", 0)
                    )
        except (ValueError, sqlite3.Error) as exc:
            for link, preview_status in zip(
                result.get("links", []), initial_link_statuses, strict=True
            ):
                link["status"] = preview_status
            result["status"] = "conflict"
            result["close"] = "conflict" if entry.get("completion") else "none"
            result["error"] = str(exc)
        results.append(result)
    links = [link["status"] for item in results for link in item.get("links", [])]
    summary = {
        "tasks_reviewed": len(results),
        "links_planned": planned["links"],
        "links_added": links.count("added"),
        "links_enriched": links.count("enriched"),
        "links_existing": links.count("existing"),
        "tasks_ready_to_close": planned["close"],
        "tasks_closed": sum(item.get("close") == "completed" for item in results),
        "tasks_superseded": sum(item.get("close") == "superseded" for item in results),
        "tasks_skipped": sum(item.get("status") != "ready" for item in results),
    }
    return {
        "ok": True,
        "mode": "apply" if apply else "dry_run",
        "summary": summary,
        "entries": results,
    }


def inventory_open_tasks(store: Store) -> dict:
    """Inventory active open and in-progress tasks with graph neighbors."""
    inventory = []
    for task in tasks.list_tasks(store, status="all", limit=None):
        extra = task.get("extra") or {}
        status = extra.get("task_status", "open")
        # Legacy task rows can retain task_status=open after being archived.
        # Treat the graph node's active/archive state as the current lifecycle
        # boundary; otherwise the backfill denominator includes retired rows.
        if task.get("status") != "active" or status not in ("open", "in_progress"):
            continue
        neighbors = store.conn.execute(
            """SELECT n.id, n.type, n.title, e.type AS relationship, e.provenance,
                      CASE WHEN e.from_id=? THEN 'outbound' ELSE 'inbound' END AS direction
                 FROM edges e JOIN nodes n
                   ON n.id=CASE WHEN e.from_id=? THEN e.to_id ELSE e.from_id END
                WHERE e.from_id=? OR e.to_id=? ORDER BY n.type, n.id, e.type""",
            (task["id"], task["id"], task["id"], task["id"]),
        ).fetchall()
        inventory.append(
            {
                "task_id": task["id"],
                "title": task["title"],
                "status": status,
                "version": int(extra.get("task_version", 0)),
                "claim": extra.get("claim"),
                "dependencies": list(extra.get("dependencies", [])),
                "neighbors": [
                    {
                        "id": row["id"],
                        "type": row["type"],
                        "title": row["title"],
                        "relationship": row["relationship"],
                        "direction": row["direction"],
                        "has_provenance": bool(row["provenance"]),
                    }
                    for row in neighbors
                ],
            }
        )
    return {
        "ok": True,
        "mode": "inventory",
        "open_task_count": len(inventory),
        "tasks": inventory,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "plan", type=Path, nargs="?", help="reviewed JSON evidence plan"
    )
    parser.add_argument(
        "--data-dir", required=True, help="selected Kindex data directory"
    )
    parser.add_argument(
        "--project-path", help="project path used to resolve Kindex config"
    )
    parser.add_argument("--actor", help="Kindex task actor; live claims must match")
    parser.add_argument(
        "--apply", action="store_true", help="apply eligible links and closures"
    )
    parser.add_argument(
        "--inventory",
        action="store_true",
        help="print all open tasks and current neighbors",
    )
    parser.add_argument(
        "--discover",
        action="store_true",
        help="run bounded read-only evidence discovery; this never writes a plan or graph",
    )
    parser.add_argument(
        "--task-id",
        action="append",
        help="task ID to inspect with --discover; repeat for a frozen cohort",
    )
    parser.add_argument(
        "--source-snapshot",
        type=Path,
        help="optional timestamped JSON snapshot of exact Linear/GitHub reads",
    )
    parser.add_argument(
        "--discovery-top-k",
        type=int,
        default=8,
        help="bounded local hits per discovery query (maximum 8)",
    )
    parser.add_argument(
        "--discovery-queries",
        type=int,
        default=4,
        help="bounded local searches per task (maximum 4)",
    )
    parser.add_argument(
        "--include-inactive",
        action="store_true",
        help="include terminal tasks by explicit ID when replaying a frozen cohort",
    )
    args = parser.parse_args(argv)
    if not args.inventory and not args.discover and args.plan is None:
        parser.error("plan is required unless --inventory or --discover is selected")
    if args.inventory and (args.apply or args.discover):
        parser.error("--inventory cannot be combined with --apply or --discover")
    if args.discover and (args.apply or args.plan is not None):
        parser.error("--discover cannot be combined with --apply or a reviewed plan")
    if args.task_id and not args.discover:
        parser.error("--task-id requires --discover")
    if args.source_snapshot and not args.discover:
        parser.error("--source-snapshot requires --discover")
    if args.include_inactive and not args.discover:
        parser.error("--include-inactive requires --discover")
    if not args.inventory and not args.discover and not _text(args.actor):
        parser.error("--actor is required when reviewing or applying a plan")
    try:
        plan = json.loads(args.plan.read_text(encoding="utf-8")) if args.plan else None
    except (OSError, json.JSONDecodeError) as exc:
        print(json.dumps({"ok": False, "errors": [str(exc)]}), file=sys.stderr)
        return 2
    store = None
    try:
        config = load_config(
            project_path=args.project_path or Path.cwd(), data_dir=args.data_dir
        )
        store = Store(
            config,
            read_only=(args.inventory or not args.apply),
            manage_project_storage=False,
        )
        result = (
            inventory_open_tasks(store)
            if args.inventory
            else discover_tasks(
                store,
                task_ids=args.task_id,
                source_snapshot=(
                    load_source_snapshot(args.source_snapshot)
                    if args.source_snapshot
                    else None
                ),
                top_k=args.discovery_top_k,
                max_queries=args.discovery_queries,
                include_inactive=args.include_inactive,
            )
            if args.discover
            else run_backfill(store, plan, actor=args.actor, apply=args.apply)
        )
    except (OSError, ValueError, sqlite3.Error, SchemaMigrationError) as exc:
        print(
            json.dumps({"ok": False, "errors": [str(exc)]}, ensure_ascii=False),
            file=sys.stderr,
        )
        return 2
    finally:
        if store is not None:
            store.close()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
