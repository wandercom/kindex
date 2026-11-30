"""Reviewable, evidence-bearing backfills for graph-connected Kindex tasks."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

from . import tasks
from .config import load_config
from .store import Store

PLAN_VERSION = 1
LINK_TYPES = {"relates_to", "context_of", "implements", "depends_on"}
TERMINAL_EVIDENCE = {"linear": {"done"}, "github_pr": {"merged"}}
EVIDENCE_SOURCES = {"linear", "github_pr", "kindex_decision"}
TARGET_TYPES = {"concept", "session", "decision", "project", "artifact", "document", "question", "task"}


def _text(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def validate_plan(plan: dict) -> list[str]:
    """Validate a reviewed evidence plan before touching the graph."""
    if not isinstance(plan, dict) or plan.get("version") != PLAN_VERSION:
        return [f"plan version must be {PLAN_VERSION}"]
    entries = plan.get("entries")
    if not isinstance(entries, list):
        return ["entries must be a list"]
    errors, seen = [], set()
    for i, entry in enumerate(entries):
        label = f"entries[{i}]"
        if not isinstance(entry, dict):
            errors.append(f"{label} must be an object")
            continue
        task_id = entry.get("task_id")
        if not _text(task_id) or task_id in seen:
            errors.append(f"{label}.task_id must be unique nonempty text")
        else:
            seen.add(task_id)
        if type(entry.get("expected_version")) is not int or entry["expected_version"] < 0:
            errors.append(f"{label}.expected_version must be a nonnegative integer")
        evidence = entry.get("evidence", [])
        if not isinstance(evidence, list):
            errors.append(f"{label}.evidence must be a list")
            evidence = []
        evidence_ids = set()
        for j, item in enumerate(evidence):
            where = f"{label}.evidence[{j}]"
            if not isinstance(item, dict):
                errors.append(f"{where} must be an object")
                continue
            evidence_id = item.get("id")
            if not _text(evidence_id) or evidence_id in evidence_ids:
                errors.append(f"{where}.id must be unique nonempty text")
            else:
                evidence_ids.add(evidence_id)
            if item.get("source") not in EVIDENCE_SOURCES:
                errors.append(f"{where}.source must be linear, github_pr, or kindex_decision")
            locator = item.get("locator", "")
            parsed = urlparse(locator if isinstance(locator, str) else "")
            if item.get("source") == "linear" and not (parsed.scheme == "https" and parsed.netloc == "linear.app" and "/issue/" in parsed.path):
                errors.append(f"{where}.locator must identify an exact Linear issue URL")
            if item.get("source") == "github_pr" and not (parsed.scheme == "https" and parsed.netloc == "github.com" and "/pull/" in parsed.path):
                errors.append(f"{where}.locator must identify an exact GitHub pull request URL")
            if item.get("source") == "kindex_decision" and not (
                    isinstance(locator, str) and locator.startswith("kindex://node/")
                    and _text(item.get("id")) and locator.removeprefix("kindex://node/") in item["id"]):
                errors.append(f"{where}.locator must identify the exact Kindex decision node")
            if not all(_text(item.get(key)) for key in ("locator", "state", "outcome", "observed_at")):
                errors.append(f"{where} requires locator, state, outcome, and observed_at")
            try:
                datetime.fromisoformat(str(item.get("observed_at", "")).replace("Z", "+00:00"))
            except ValueError:
                errors.append(f"{where}.observed_at must be an ISO timestamp")
        links = entry.get("links", [])
        if not isinstance(links, list):
            errors.append(f"{label}.links must be a list")
            links = []
        link_keys = set()
        for j, link in enumerate(links):
            where = f"{label}.links[{j}]"
            if not isinstance(link, dict):
                errors.append(f"{where} must be an object")
                continue
            if not _text(link.get("target_id")):
                errors.append(f"{where}.target_id is required")
            elif link.get("target_id") == task_id:
                errors.append(f"{where} cannot link a task to itself")
            key = (link.get("target_id"), link.get("relationship", "relates_to"))
            if key in link_keys:
                errors.append(f"{where} duplicates a target relationship")
            link_keys.add(key)
            if link.get("relationship", "relates_to") not in LINK_TYPES:
                errors.append(f"{where}.relationship is unsupported")
            refs = link.get("evidence_refs", [])
            if not isinstance(refs, list) or not refs or any(ref not in evidence_ids for ref in refs):
                errors.append(f"{where}.evidence_refs must name evidence in this entry")
            if not _text(link.get("reason")):
                errors.append(f"{where}.reason is required")
        completion = entry.get("completion")
        if completion is not None:
            if not isinstance(completion, dict):
                errors.append(f"{label}.completion must be an object")
                continue
            refs = completion.get("evidence_refs", [])
            if (completion.get("scope_matches") is not True
                    or completion.get("outcome_satisfied") is not True
                    or not _text(completion.get("rationale"))
                    or not isinstance(refs, list) or not refs
                    or any(ref not in evidence_ids for ref in refs)):
                errors.append(f"{label}.completion requires exact scope, satisfied outcome, rationale, and evidence")
            mode = completion.get("mode", "terminal")
            terminal = any(item.get("id") in refs and
                           str(item.get("state", "")).lower() in TERMINAL_EVIDENCE.get(item.get("source"), set())
                           for item in evidence)
            if mode == "terminal" and not terminal:
                errors.append(f"{label}.completion requires Linear Done or a merged GitHub PR")
            elif mode == "captured_by_owner":
                decision = any(item.get("id") in refs and item.get("source") == "kindex_decision"
                               and str(item.get("state", "")).lower() in {"recorded", "verified"}
                               for item in evidence)
                owner_ref = completion.get("owner_ref")
                owner = next((item for item in evidence if item.get("id") == owner_ref), None)
                active_owner = (owner is not None and owner.get("source") == "linear"
                                and owner_ref in refs
                                and str(owner.get("state", "")).lower() not in {"canceled", "cancelled", "done", "completed"})
                if mode != "captured_by_owner" or not decision or not active_owner:
                    errors.append(f"{label}.completion requires Linear Done, a merged GitHub PR, or a recorded decision with an active Linear owner")
            elif mode != "terminal":
                errors.append(f"{label}.completion mode must be terminal when terminal work evidence is used")
    return errors


def _edge(store: Store, source: str, target: str, relationship: str):
    return store.conn.execute("SELECT * FROM edges WHERE from_id=? AND to_id=? AND type=?",
                              (source, target, relationship)).fetchone()


def _preview_entry(store: Store, entry: dict, actor: str) -> dict:
    task = tasks.get_task(store, entry["task_id"])
    if not task:
        return {"task_id": entry["task_id"], "status": "missing_task", "links": []}
    extra = task.get("extra") or {}
    version, status = int(extra.get("task_version", 0)), extra.get("task_status", "open")
    if status in ("done", "cancelled"):
        readiness = "already_terminal"
    elif version != entry["expected_version"]:
        readiness = "version_changed"
    else:
        claim = extra.get("claim")
        readiness = ("claimed" if claim and not tasks._claim_expired(claim)
                     and claim.get("agent") != actor else "ready")
    links = []
    for spec in entry.get("links", []):
        target = store.get_node(spec["target_id"])
        if not target:
            links.append({"target_id": spec["target_id"], "status": "missing_target"})
        elif target.get("type") not in TARGET_TYPES:
            links.append({"target_id": target["id"], "status": "unsupported_target_type"})
        else:
            relation = spec.get("relationship", "relates_to")
            edge = _edge(store, task["id"], target["id"], relation)
            edge_status = "add" if not edge else ("enrich" if not edge["provenance"] else "existing")
            links.append({"target_id": target["id"], "target_type": target["type"],
                          "relationship": relation, "status": edge_status})
    if any(link["status"] in {"missing_target", "unsupported_target_type"} for link in links):
        readiness = "invalid_link_target"
    completion = entry.get("completion")
    close = "none" if completion is None else ("already_terminal" if readiness == "already_terminal" else readiness)
    return {"task_id": task["id"], "title": task["title"], "status": readiness,
            "task_status": status, "current_version": version, "links": links, "close": close}


def run_backfill(store: Store, plan: dict, *, actor: str, apply: bool = False) -> dict:
    """Plan or apply a curated backfill. Replaying an applied plan is safe."""
    errors = validate_plan(plan)
    if not _text(actor):
        errors.append("actor must be nonempty text")
    if errors:
        return {"ok": False, "errors": errors, "entries": []}
    results = []
    for entry in plan["entries"]:
        result = _preview_entry(store, entry, actor)
        for item in entry.get("evidence", []):
            if item.get("source") != "kindex_decision":
                continue
            node_id = str(item.get("locator", "")).removeprefix("kindex://node/")
            node = store.peek_node(node_id)
            if not node or node.get("type") != "decision":
                result["status"] = "invalid_decision_evidence"
                result["evidence_error"] = item.get("id")
                break
        if not apply or result["status"] != "ready":
            results.append(result)
            continue
        for spec, preview in zip(entry.get("links", []), result["links"]):
            if preview["status"] not in {"add", "enrich"}:
                continue
            evidence = [item for item in entry["evidence"] if item["id"] in spec["evidence_refs"]]
            existing = _edge(store, entry["task_id"], spec["target_id"], spec.get("relationship", "relates_to"))
            prior = existing["provenance"] if existing else ""
            provenance = json.dumps({"kind": "kindex-task-backfill-v1", "prior_provenance": prior,
                                     "reason": spec["reason"],
                                     "evidence": evidence}, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
            store.add_edge(entry["task_id"], spec["target_id"], spec.get("relationship", "relates_to"),
                           weight=0.6, provenance=provenance)
            preview["status"] = "added" if preview["status"] == "add" else "enriched"
        if entry.get("completion"):
            fresh = tasks.get_task(store, entry["task_id"])
            fresh_extra = (fresh or {}).get("extra") or {}
            if not fresh or fresh_extra.get("task_status", "open") in ("done", "cancelled"):
                result["close"] = "already_terminal"
            else:
                try:
                    tasks.update_task(store, entry["task_id"], actor=actor,
                                      expected_version=entry["expected_version"], task_status="done")
                    result["close"] = "completed"
                except ValueError as exc:
                    result["close"], result["close_detail"] = "conflict", str(exc)
        results.append(result)
    links = [link["status"] for item in results for link in item.get("links", [])]
    closes = [item.get("close") for item in results if item.get("close") != "none"]
    summary = {
        "tasks_reviewed": len(results),
        "links_planned": links.count("add") + links.count("enrich") + links.count("added") + links.count("enriched"),
        "links_added": links.count("added"),
        "links_enriched": links.count("enriched"),
        "links_existing": links.count("existing"),
        "tasks_ready_to_close": closes.count("ready"),
        "tasks_closed": closes.count("completed"),
        "tasks_skipped": sum(item.get("status") != "ready" for item in results),
    }
    return {"ok": True, "mode": "apply" if apply else "dry_run", "summary": summary, "entries": results}


def inventory_open_tasks(store: Store) -> dict:
    """Inventory open and in-progress tasks with their current graph neighbors."""
    inventory = []
    for task in tasks.list_tasks(store, status="all", limit=None):
        extra = task.get("extra") or {}
        status = extra.get("task_status", "open")
        if status not in ("open", "in_progress"):
            continue
        neighbors = store.conn.execute(
            """SELECT n.id, n.type, n.title, e.type AS relationship, e.provenance
                 FROM edges e JOIN nodes n ON n.id=e.to_id
                WHERE e.from_id=? ORDER BY n.type, n.id""", (task["id"],)
        ).fetchall()
        inventory.append({
            "task_id": task["id"], "title": task["title"], "status": status,
            "version": int(extra.get("task_version", 0)),
            "claim": extra.get("claim"),
            "neighbors": [{"id": row["id"], "type": row["type"], "title": row["title"],
                           "relationship": row["relationship"], "has_provenance": bool(row["provenance"])}
                          for row in neighbors],
        })
    return {"ok": True, "mode": "inventory", "open_task_count": len(inventory), "tasks": inventory}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path, nargs="?", help="reviewed JSON evidence plan")
    parser.add_argument("--data-dir", required=True, help="selected Kindex data directory")
    parser.add_argument("--project-path", help="project path used to resolve Kindex config")
    parser.add_argument("--actor", help="Kindex task actor; live claims must match")
    parser.add_argument("--apply", action="store_true", help="apply eligible links and closures")
    parser.add_argument("--inventory", action="store_true", help="print all open tasks and current neighbors")
    args = parser.parse_args(argv)
    if not args.inventory and args.plan is None:
        parser.error("plan is required unless --inventory is selected")
    if args.inventory and args.apply:
        parser.error("--inventory cannot be combined with --apply")
    if not args.inventory and not _text(args.actor):
        parser.error("--actor is required when reviewing or applying a plan")
    try:
        plan = json.loads(args.plan.read_text(encoding="utf-8")) if args.plan else None
    except (OSError, json.JSONDecodeError) as exc:
        print(json.dumps({"ok": False, "errors": [str(exc)]}), file=sys.stderr)
        return 2
    config = load_config(project_path=args.project_path or args.data_dir, data_dir=args.data_dir)
    store = Store(config, read_only=(args.inventory or not args.apply), manage_project_storage=False)
    try:
        result = inventory_open_tasks(store) if args.inventory else run_backfill(
            store, plan, actor=args.actor, apply=args.apply)
    finally:
        store.close()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
