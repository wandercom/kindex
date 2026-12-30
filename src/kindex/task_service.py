"""Typed, scoped task operations for host adapters and durable replay.

SQLite owns tasks and successful operation receipts. No host task list is kept.
Legacy CLI/MCP surfaces can continue using tasks.py directly; adapters must supply
the actual event scope and stable operation IDs, never a process-cwd fallback.
"""

from __future__ import annotations

from datetime import datetime
import hashlib
from itertools import combinations, product
import json
import sqlite3
import time
from dataclasses import dataclass
import uuid
from pathlib import Path
from typing import Any, Callable

from . import tasks, commit_proof as cp
from .privacy import redact, safe_error

MUTATIONS = frozenset({"create", "update", "complete", "cancel", "claim", "release", "reconcile"})
_FIELDS = {"title", "content", "status", "priority", "due", "owner", "active_form", "effort", "dependencies"}
_ARGUMENTS = {
    "create": _FIELDS | {"scope", "link_to", "domains", "external_id", "namespace"},
    "update": _FIELDS | {"id", "expected_version", "force"},
    "get": {"id"}, "list": {"status", "limit", "cursor"},
    "complete": {"id", "expected_version", "force"},
    "cancel": {"id", "expected_version", "force"},
    "claim": {"id", "expected_version", "ttl_minutes", "note", "force"},
    "release": {"id", "expected_version", "force"},
    "reconcile": {"namespace", "items", "cancel_missing"},
}


class TaskServiceError(ValueError):
    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(message)


def claim_holder(scope: dict) -> str:
    """The identity a host session claims tasks as: its agent and its session.
    A bare agent name ("claude") made every session everywhere one holder,
    free to release or refresh each other's claims."""
    agent = _identifier(scope.get("agent"), "scope.agent")
    session = scope.get("session_id")
    if not (isinstance(session, str) and session):
        return agent
    # The first unescaped colon ends the agent, so ("a:b", "c") and
    # ("a", "b:c") are different holders.
    escaped = agent.replace("%", "%25").replace(":", "%3A")
    return f"{escaped}:{session}"


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _identifier(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > 256:
        raise TaskServiceError("invalid_argument", f"{label} must be a nonempty string of at most 256 characters")
    if any(ord(c) < 32 for c in value):
        raise TaskServiceError("invalid_argument", f"{label} must not contain control characters")
    return value


@dataclass(frozen=True, slots=True)
class _CommitDeadline:
    """Internal pure clock gate; not a caller callback or authorization."""
    expires_at: int
    expires_monotonic: float
    seed: cp._BindingSeed | None = None

    def check(self, anchor=None) -> None:
        if time.time() >= self.expires_at:
            raise TaskServiceError("authorization_mismatch", "Pinned task admission expired")
        if time.monotonic() >= self.expires_monotonic:
            raise TaskServiceError("final_permit_denied", "Trusted final permit expired")
        if self.seed is not None:
            self.proof_sample(anchor)

    def proof_sample(self, anchor=None):
        try:
            observed = cp.sample(time, self.seed.proof.clock_uncertainty_ms,
                                 dict(self.seed.admission_anchor) if anchor is None else anchor)
        except (ValueError, TypeError, OverflowError):
            raise TaskServiceError("final_permit_denied", "Trusted local clock unavailable") from None
        if observed["wall_upper_ms"] >= self.expires_at * 1000:
            raise TaskServiceError("authorization_mismatch", "Pinned task admission expired")
        if observed["monotonic_ns"] >= self.seed.expires_monotonic_ns:
            raise TaskServiceError("final_permit_denied", "Trusted final permit expired")
        return observed


def _operation_key(scoped: dict, operation_id: str) -> str:
    return hashlib.sha256(_json({"scope": scoped, "operation_id": operation_id}).encode()).hexdigest()


def _request_digest(operation: str, clean: dict, scoped: dict) -> str:
    return hashlib.sha256(_json({"operation": operation, "args": clean, "scope": scoped}).encode()).hexdigest()


def lookup_completed(store, operation: str, args: dict, scope: dict) -> dict | None:
    """Confirm a committed effect without reauthorizing or repeating it.

    Authorization expiry affects new effects, never reads of committed receipts.
    The exact sanitized operation and scoped input still must match. A conflicting
    operation-ID reuse raises TaskServiceError; a different scope has no receipt.
    """
    if operation not in MUTATIONS:
        return None
    if not isinstance(args, dict):
        raise TaskServiceError("invalid_argument", "args must be an object")
    scoped, clean = _scope(store, scope), redact(args)
    operation_id = _identifier(clean.get("operation_id"), "operation_id")
    key = "task.operation." + _operation_key(scoped, operation_id)
    row = store.conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    if not row:
        return None
    receipt = json.loads(row["value"])
    if receipt["request_digest"] != _request_digest(operation, clean, scoped):
        raise TaskServiceError("operation_conflict", "operation_id already committed with different arguments")
    return {**receipt["result"], "replayed": True}


def lookup_committed_proof(store, operation: str, args: dict, scope: dict, *,
                           expected_binding_digest: str | None = None, expected_permit_digest: str | None = None,
                           expected_attempt_id: str | None = None, expected_fence: int | None = None) -> dict | None:
    """Read one owned snapshot of exact opaque evidence, never flush or mutate."""
    # Store.conn is lazy and can initialize/migrate a writable database.
    # The caller must already have opened its qualified exact Store.
    if getattr(store, "_conn", None) is None:
        raise TaskServiceError("invalid_admission", "Commit proof requires an already-open store")
    if store.conn.in_transaction:
        raise TaskServiceError("transaction_conflict", "Commit proof requires an independent read snapshot")
    store.conn.execute("BEGIN")
    try:
        return _lookup_committed_proof(store, operation, args, scope,
                                       expected_binding_digest, expected_permit_digest, expected_attempt_id, expected_fence)
    finally:
        store.conn.rollback()


def _lookup_committed_proof(store, operation, args, scope, expected_binding_digest,
                            expected_permit_digest, expected_attempt_id, expected_fence):
    supplied = any(v is not None for v in (expected_permit_digest, expected_attempt_id, expected_fence))
    if (operation != "create" or not isinstance(args, dict) or args.get("scope") != "contextual"
            or not isinstance(scope, dict) or scope.get("include_global") is not False
            or (expected_binding_digest is not None and not cp.is_digest(expected_binding_digest))
            or (supplied and not (cp.is_digest(expected_permit_digest) and cp.is_id(expected_attempt_id)
                                  and cp.is_int(expected_fence, 1)))):
        raise TaskServiceError("invalid_admission", "Invalid scoped commit proof lookup")
    scoped, clean = _scope(store, scope), redact(args)
    operation_id = _identifier(clean.get("operation_id"), "operation_id")
    suffix = _operation_key(scoped, operation_id)
    row = store.conn.execute("SELECT value FROM meta WHERE key=?", ("task.operation." + suffix,)).fetchone()
    if not row:
        orphan = store.conn.execute("SELECT 1 FROM meta WHERE key IN (?,?) LIMIT 1",
                                    ("task.outcome." + suffix, "task.proof-observation." + suffix)).fetchone()
        if orphan is not None:
            raise TaskServiceError("authorization_mismatch", "Committed operation binding is missing")
        return None
    request_digest = _request_digest(operation, clean, scoped)
    try:
        receipt = json.loads(row["value"])
        if receipt["request_digest"] != request_digest:
            raise TaskServiceError("operation_conflict", "operation_id already committed with different arguments")
        if "commit_binding" not in receipt and "binding_digest" not in receipt:
            outcome_row = store.conn.execute("SELECT value FROM meta WHERE key=?", ("task.outcome." + suffix,)).fetchone()
            observation_row = store.conn.execute("SELECT 1 FROM meta WHERE key=?", ("task.proof-observation." + suffix,)).fetchone()
            if (expected_binding_digest is not None or supplied or observation_row is not None
                    or (outcome_row is not None and "binding_digest" in json.loads(outcome_row["value"]))):
                raise TaskServiceError("authorization_mismatch", "Expected commit binding is unavailable")
            return {"state": "legacy", "operation_id": operation_id}
        binding, binding_digest = receipt["commit_binding"], receipt["binding_digest"]
        result = receipt["result"]
        if (not cp.valid_binding(binding) or not cp.is_digest(binding_digest)
                or cp.binding_digest(binding) != binding_digest
                or (expected_binding_digest is not None and expected_binding_digest != binding_digest)
                or (supplied and (binding["permit_digest"] != expected_permit_digest
                                  or binding["proof"]["attempt_id"] != expected_attempt_id
                                  or binding["proof"]["fence"] != expected_fence))
                or binding["request_digest"] != request_digest
                or binding["args_digest"] != cp.digest(clean) or binding["target_scope_digest"] != cp.digest(scoped)
                or binding["admission"]["operation_id"] != operation_id or result["operation_id"] != operation_id
                or binding["marker_task_id"] != result["task"]["id"]
                or binding["result_digest"] != cp.result_digest(result)
                or any(receipt["authorization_binding"].get(k) != binding["admission"][k]
                       for k in ("operation_id", "input_digest", "scope_digest", "policy_revision"))):
            raise TaskServiceError("authorization_mismatch", "Commit binding does not match operation")
    except TaskServiceError:
        raise
    except (ValueError, TypeError, KeyError, AttributeError):
        raise TaskServiceError("authorization_mismatch", "Commit binding is invalid") from None
    try:
        outcome_row = store.conn.execute("SELECT value FROM meta WHERE key=?", ("task.outcome." + suffix,)).fetchone()
        outcome = json.loads(outcome_row["value"])
        if (outcome["binding_digest"] != binding_digest or outcome["scope"] != scoped
                or outcome["operation_id"] != operation_id or outcome["result"] != result
                or cp.digest(outcome["authorization_receipt"]) != binding["persisted_receipt_digest"]
                or any(outcome["authorization_receipt"].get(k) != binding["admission"][k]
                       for k in ("operation_id", "input_digest", "scope_digest", "source_input_digest",
                                 "policy_revision", "adapter_revision", "authorized_at", "expires_at",
                                 "source_tool", "target_tool"))):
            raise TaskServiceError("authorization_mismatch", "Committed outcome does not match binding")
    except TaskServiceError:
        raise
    except (ValueError, TypeError, KeyError, AttributeError):
        raise TaskServiceError("authorization_mismatch", "Committed outcome binding is unavailable") from None
    observed_row = store.conn.execute("SELECT value FROM meta WHERE key=?",
                                     ("task.proof-observation." + suffix,)).fetchone()
    observation = None
    try:
        if observed_row:
            candidate = json.loads(observed_row["value"])
            if cp.valid_observation(candidate, binding, binding_digest):
                observation = candidate
    except (ValueError, TypeError, KeyError, AttributeError):
        pass
    marker = tasks.get_task(store, binding["marker_task_id"])
    matched = marker is not None and task_record(marker) == result["task"]
    state = "committed" if observation is not None and cp.before_deadline(observation, binding) else "outcome_unknown"
    return {"state": state, "marker_state": "missing" if marker is None else "present" if matched else "changed",
            "operation_id": operation_id, "binding": binding,
            "binding_digest": binding_digest, "marker_task_id": binding["marker_task_id"],
            "result_digest": binding["result_digest"], "observation": observation}


def _observe_commit(store, suffix, binding, binding_digest):
    """First postcommit sample and best-effort separate durable observation."""
    try:
        observed = cp.sample(time, binding["proof"]["clock_uncertainty_ms"], binding["admission_observation"])
        observed.update(binding_digest=binding_digest, result_digest=binding["result_digest"],
                        clock_epoch=binding["proof"]["clock_epoch"])
        observed["observation_digest"] = cp.digest(observed)
        if not cp.valid_observation(observed, binding, binding_digest):
            return "outcome_unknown"
        with tasks.transaction(store):
            store.conn.execute("INSERT INTO meta(key,value) VALUES (?,?)",
                               ("task.proof-observation." + suffix, _json(observed)))
        return "committed" if cp.before_deadline(observed, binding) else "outcome_unknown"
    except Exception:
        # The marker already committed; failure to record timing cannot undo it.
        return "outcome_unknown"


def _authorization(value: Any, operation_id: str) -> tuple[dict | None, dict | None]:
    if value is None:
        return None, None
    if not isinstance(value, dict) or value.get("operation_id") != operation_id:
        raise TaskServiceError("authorization_mismatch", "Authorization receipt must identify this operation")
    stable = {key: value.get(key) for key in ("operation_id", "input_digest", "scope_digest", "policy_revision")}
    for key, item in stable.items():
        _identifier(item, f"authorization_receipt.{key}")
    return redact(value), stable


def _scope(store, supplied: dict) -> dict:
    if not isinstance(supplied, dict):
        raise TaskServiceError("invalid_scope", "Explicit project and session scope is required")
    project = supplied.get("project_path")
    if not isinstance(project, str) or not project or not Path(project).is_absolute():
        raise TaskServiceError("invalid_scope", "project_path must be an explicit absolute path")
    session = _identifier(supplied.get("session_id"), "session_id")
    profile = store.config.active_profile or "legacy"
    if supplied.get("profile") not in (None, "", profile):
        raise TaskServiceError("scope_mismatch", "The requested profile does not match the open task store")
    return {"project_path": str(Path(project).resolve()), "session_id": session,
            "profile": profile, "agent": supplied.get("agent") or "",
            "include_global": supplied.get("include_global") is True}


def task_record(node: dict) -> dict:
    """Stable host-neutral task representation; status uses Kindex vocabulary."""
    extra = node.get("extra") or {}
    record = {
        "id": node["id"], "title": node.get("title", ""),
        "content": node.get("content", ""), "status": extra.get("task_status", "open"),
        "version": int(extra.get("task_version", 0)), "priority": extra.get("priority", 3),
        "due": extra.get("due"), "owner": extra.get("owner", ""),
        "dependencies": extra.get("dependencies", []), "claim": extra.get("claim"),
        "project_path": extra.get("project_path"),
        "session_id": extra.get("conversation_id"), "scope": extra.get("scope", "contextual"),
        "external_id": extra.get("external_id", ""),
        "active_form": extra.get("active_form", ""),
    }
    if extra.get("copy_of"):
        # Only on a copy: a new key on every record would read as a change to each task.
        record["copy_of"] = extra["copy_of"]
    return redact(record)


def _in_scope(node: dict, scope: dict, store=None) -> bool:
    extra = node.get("extra") or {}
    if scope["include_global"] and extra.get("scope") == "global":
        return True
    project = extra.get("project_path")
    if not project and store is not None:
        from .project_store import is_project_store
        if is_project_store(store, scope["project_path"]):
            return True  # historical unscoped tasks in this repo's own database
    return bool(project) and str(Path(project).resolve()) == scope["project_path"]


def _get(store, task_id: Any, scope: dict) -> dict:
    node = tasks.get_task(store, _identifier(task_id, "task id"))
    if not node or not _in_scope(node, scope, store):
        raise TaskServiceError("not_found", "Task not found in the requested scope")
    return node


def _strings(value: Any, field: str) -> list[str]:
    if not isinstance(value, list) or any(not isinstance(item, str) or not item for item in value):
        raise TaskServiceError("invalid_argument", f"{field} must be a list of nonempty strings")
    return list(dict.fromkeys(value))


def _validate_fields(args: dict) -> None:
    for field in ("title", "content", "owner", "active_form"):
        if field in args and not isinstance(args[field], str):
            raise TaskServiceError("invalid_argument", f"{field} must be text")
    if "priority" in args and (type(args["priority"]) is not int or not 1 <= args["priority"] <= 5):
        raise TaskServiceError("invalid_argument", "priority must be an integer from 1 to 5")
    if "status" in args and args["status"] not in tasks.VALID_STATUSES:
        raise TaskServiceError("invalid_argument", "Invalid task status")
    if "scope" in args and args["scope"] not in tasks.VALID_SCOPES:
        raise TaskServiceError("invalid_argument", "Invalid task scope")
    if "effort" in args and args["effort"] not in (*tasks.VALID_EFFORTS, "", None):
        raise TaskServiceError("invalid_argument", "Invalid effort")
    if "expected_version" in args and (type(args["expected_version"]) is not int or args["expected_version"] < 0):
        raise TaskServiceError("invalid_argument", "expected_version must be a nonnegative integer")


def _apply(store, operation: str, args: dict, scope: dict, *, source_tool: str = "") -> dict:
    unknown = set(args) - _ARGUMENTS[operation] - {"operation_id"}
    if unknown:
        raise TaskServiceError("unsupported_argument", "Unsupported task arguments: " + ", ".join(sorted(unknown)))
    if operation == "list":
        status = args.get("status", "all")
        if status not in (*tasks.VALID_STATUSES, "all"):
            raise TaskServiceError("invalid_argument", "Invalid task status")
        limit = args.get("limit", 100)
        if type(limit) is not int or not 1 <= limit <= 500:
            raise TaskServiceError("invalid_argument", "limit must be between 1 and 500")
        cursor = args.get("cursor", "")
        if not isinstance(cursor, str):
            raise TaskServiceError("invalid_argument", "cursor must be text")
        found = sorted((node for node in tasks.list_tasks(store, status=status, limit=None)
                        if _in_scope(node, scope, store) and node["id"] > cursor), key=lambda node: node["id"])
        return {"tasks": [task_record(node) for node in found[:limit]],
                "next_cursor": found[limit - 1]["id"] if len(found) > limit else None}
    if operation == "get":
        return {"task": task_record(_get(store, args.get("id"), scope))}
    if operation == "reconcile":
        return _reconcile(store, args, scope, source_tool=source_tool)
    _validate_fields(args)
    if "dependencies" in args:
        for dependency in _strings(args["dependencies"], "dependencies"):
            _get(store, dependency, scope)
    if operation == "create":
        if not args.get("title", "").strip():
            raise TaskServiceError("invalid_argument", "Task title is required")
        if args.get("scope") == "global" and not scope["include_global"]:
            raise TaskServiceError("scope_mismatch", "Global task creation requires explicit global scope")
        if args.get("external_id"):
            _identifier(args["external_id"], "external_id")
            namespace = _identifier(args.get("namespace"), "namespace")
            for prior in tasks.list_tasks(store, status="all", limit=None):
                extra = prior.get("extra") or {}
                if (_in_scope(prior, scope, store) and extra.get("conversation_id") == scope["session_id"]
                        and extra.get("task_namespace") == namespace and extra.get("external_id") == args["external_id"]):
                    raise TaskServiceError("external_id_conflict", "External task ID already exists in this collection")
        task_id = tasks.create_task(
            store, args["title"], content=args.get("content", ""),
            priority=args.get("priority", 3), due=args.get("due"),
            scope=args.get("scope", "contextual"), effort=args.get("effort"),
            link_to=_strings(args.get("link_to", []), "link_to"),
            domains=_strings(args.get("domains", []), "domains"),
            project_path=scope["project_path"], session_id=scope["session_id"],
            owner=args.get("owner", ""), dependencies=args.get("dependencies", []),
            external_id=args.get("external_id", ""), namespace=args.get("namespace", ""),
            source_tool=source_tool)
        if args.get("active_form") or args.get("status", "open") != "open":
            tasks.update_task(store, task_id, actor=claim_holder(scope),
                              task_status=args.get("status", "open"),
                              active_form=args.get("active_form", ""))
        return {"task": task_record(tasks.get_task(store, task_id))}
    node = _get(store, args.get("id"), scope)
    task_id = node["id"]
    if "expected_version" in args and args["expected_version"] != int((node.get("extra") or {}).get("task_version", 0)):
        raise TaskServiceError("version_conflict", "Task changed; read it again before updating")
    actor = claim_holder(scope)
    force = args.get("force") is True
    claim = (node.get("extra") or {}).get("claim") or {}
    holder = claim.get("agent")
    if (not force and holder in (actor, scope["agent"])
            and (operation == "release" or not tasks._claim_expired(claim))
            and _bare_claim(store, node, claim, scope)):
        if holder != scope["agent"]:
            raise tasks.TaskClaimedError(f"Task claimed by {holder}")
        if operation != "claim":
            actor = holder
    if operation == "update":
        # The storage layer checks only status changes that end a claim.
        tasks._refuse_foreign_claim(node.get("extra") or {}, actor, force)
        fields = {key: args[key] for key in ("title", "content", "priority", "due", "owner", "active_form", "effort", "dependencies") if key in args}
        if "status" in args:
            fields["task_status"] = args["status"]
        result = tasks.update_task(store, task_id, actor=actor, force=force, **fields)
    elif operation in ("complete", "cancel"):
        result = tasks.update_task(store, task_id, actor=actor, force=force,
                                   task_status="done" if operation == "complete" else "cancelled")
    elif operation in ("claim", "release"):
        if operation == "claim":
            ttl = args.get("ttl_minutes", 120)
            if type(ttl) is not int or ttl <= 0:
                raise TaskServiceError("invalid_argument", "ttl_minutes must be positive")
            # Like repair_task_owners, persist the complete claim with one
            # version increment and audit row in the service transaction.
            extra = node["extra"]
            tasks._refuse_copy(extra)
            if extra.get("task_status") in ("done", "cancelled"):
                raise ValueError("Cannot claim a completed or cancelled task; reopen it first")
            if claim and not force and holder != actor.strip() and not tasks._claim_expired(claim):
                raise ValueError(f"Task already claimed by {holder}")
            extra["task_status"] = "in_progress"
            extra["claim"] = {
                "agent": actor.strip(), "session_id": scope["session_id"],
                "claimed_at": tasks._now(), "expires_at": tasks._claim_expires_at(ttl),
                "note": args.get("note", ""),
            }
            result = tasks._write_task(store, node)
        else:
            result = tasks.release_task_claim(store, task_id, agent=actor, force=force)
    else:
        raise TaskServiceError("invalid_operation", "Unknown task operation")
    return {"task": task_record(result)}


def _reconcile(store, args: dict, scope: dict, *, source_tool: str = "") -> dict:
    """Reconcile only this session's named TodoWrite collection, atomically."""
    namespace = _identifier(args.get("namespace", "todos"), "namespace")
    items = args.get("items")
    if not isinstance(items, list) or len(items) > 500:
        raise TaskServiceError("invalid_argument", "items must be a list of at most 500 tasks")
    external_ids = []
    for item in items:
        if not isinstance(item, dict):
            raise TaskServiceError("invalid_argument", "Each item must be an object")
        if set(item) - _FIELDS - {"external_id", "expected_version"}:
            raise TaskServiceError("unsupported_argument", "Unsupported task collection item fields")
        external_ids.append(_identifier(item.get("external_id"), "external_id"))
    if len(set(external_ids)) != len(external_ids):
        raise TaskServiceError("invalid_argument", "Duplicate external_id in task collection")
    owned = {node["extra"]["external_id"]: node for node in tasks.list_tasks(store, status="all", limit=None)
             if _in_scope(node, scope, store) and (node.get("extra") or {}).get("conversation_id") == scope["session_id"]
             and (node.get("extra") or {}).get("task_namespace") == namespace
             and (node.get("extra") or {}).get("external_id")}
    results = []
    for item in items:
        existing = owned.get(item["external_id"])
        fields = dict(item)
        if existing:
            fields.pop("external_id")
            fields["id"] = existing["id"]
            results.append(_apply(store, "update", fields, scope, source_tool=source_tool)["task"])
        else:
            fields["namespace"] = namespace
            results.append(_apply(store, "create", fields, scope, source_tool=source_tool)["task"])
    cancelled = []
    if args.get("cancel_missing") is True:
        for external_id, node in owned.items():
            if external_id not in external_ids and node["extra"].get("task_status") in ("open", "in_progress"):
                cancelled.append(_apply(store, "cancel", {"id": node["id"]}, scope,
                                        source_tool=source_tool)["task"])
    return {"tasks": results, "cancelled": cancelled, "namespace": namespace}


def execute(store, operation: str, args: dict, scope: dict, *, source_tool: str = "",
            _pre_effect: Callable[[], None] | None = None,
            _final_guard: Callable[[], _CommitDeadline] | None = None,
            _require_commit_proof: bool = False) -> dict:
    """Execute once; retries return the committed result without reapplying it.

    Mutations require args.operation_id. That ID is bound to operation, sanitized
    arguments and explicit scope. Reusing it for different input is a conflict.
    Task writes, activity and the successful receipt commit in one transaction.
    Error responses do not persist partial work. get/list need no operation ID.
    """
    operation_id = redact(args.get("operation_id")) if isinstance(args, dict) else None
    committing_proof = False
    try:
        if operation not in MUTATIONS | {"get", "list"}:
            raise TaskServiceError("invalid_operation", "Unknown task operation")
        if not isinstance(args, dict):
            raise TaskServiceError("invalid_argument", "args must be an object")
        if (_pre_effect is not None and (operation != "create" or not callable(_pre_effect))
                or _final_guard is not None and (_pre_effect is None or not callable(_final_guard))):
            raise TaskServiceError("invalid_admission", "Invalid internal pinned task admission")
        scoped = _scope(store, scope)
        clean = redact(args)
        if operation not in MUTATIONS:
            return {"ok": True, **_apply(store, operation, clean, scoped, source_tool=source_tool)}
        if store.conn.in_transaction:
            raise TaskServiceError("transaction_conflict", "Task service must own its commit transaction")
        operation_id = _identifier(clean.get("operation_id"), "operation_id")
        auth, auth_binding = _authorization(scope.get("authorization_receipt"), operation_id)
        if _pre_effect is not None and auth_binding is None:
            raise TaskServiceError("invalid_admission", "Internal pre-effect admission requires verified authorization")
        suffix = _operation_key(scoped, operation_id)
        key = "task.operation." + suffix
        digest = _request_digest(operation, clean, scoped)
        binding = None
        with tasks.transaction(store):
            saved = store.conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
            if saved:
                receipt = json.loads(saved["value"])
                if receipt["request_digest"] != digest:
                    raise TaskServiceError("operation_conflict", "operation_id already committed with different arguments")
                if auth_binding is not None and receipt.get("authorization_binding") != auth_binding:
                    raise TaskServiceError("authorization_mismatch", "Operation already committed under different authorization")
                return {**receipt["result"], "replayed": True,
                        **({"commit_proof_state": "replay_unverified"} if _require_commit_proof else {})}
            def guarded_restriction(callback):
                # A trusted restriction may accidentally commit through a
                # Store helper. Private savepoint proves original transaction
                # custody, including commit followed by replacement BEGIN.
                conn = store.conn
                sentinel = "task_admission_" + uuid.uuid4().hex
                conn.execute(f"SAVEPOINT {sentinel}")
                try:
                    return callback()
                finally:
                    try:
                        if store.conn is not conn or not conn.in_transaction:
                            raise TaskServiceError("transaction_conflict", "Task admission lost its owned transaction")
                        conn.execute(f"RELEASE SAVEPOINT {sentinel}")
                        if not conn.in_transaction:
                            raise TaskServiceError("transaction_conflict", "Task admission lost its owned transaction")
                    except sqlite3.Error:
                        raise TaskServiceError("transaction_conflict", "Task admission lost its owned transaction") from None
            if _pre_effect is not None:
                guarded_restriction(_pre_effect)
            deadline = None
            admission_sample = None
            if _final_guard is not None:
                deadline = guarded_restriction(_final_guard)
                if type(deadline) is not _CommitDeadline:
                    raise TaskServiceError("invalid_admission", "Invalid internal permit deadline")
                deadline.check()
                if deadline.seed is not None:
                    admission_sample = dict(deadline.seed.admission_anchor)
            result = redact({"ok": True, "operation_id": operation_id, "replayed": False,
                             **_apply(store, operation, clean, scoped, source_tool=source_tool)})
            operation_record = {"operation": operation, "request_digest": digest,
                                "result": result, "authorization_binding": auth_binding}
            binding_ref = {}
            if deadline is not None and deadline.seed is not None:
                binding = cp.create_binding(deadline.seed, digest, cp.digest(scoped), admission_sample,
                                            deadline.proof_sample(admission_sample), result, cp.digest(auth))
                if not cp.valid_binding(binding):
                    raise TaskServiceError("invalid_admission", "Invalid committed proof binding")
                binding_ref = {"binding_digest": cp.binding_digest(binding)}
                operation_record.update(commit_binding=binding, **binding_ref)
            store.conn.execute("INSERT INTO meta(key,value) VALUES (?,?)", (key, _json(operation_record)))
            if auth is not None:
                store.conn.execute("INSERT INTO meta(key,value) VALUES (?,?)", (
                    "task.outcome." + suffix,
                    _json({"operation_id": operation_id, "scope": scoped,
                           "authorization_receipt": auth, "result": result,
                           "acknowledged": False, **binding_ref})))
            if deadline is not None:
                deadline.check(admission_sample)
            committing_proof = binding is not None
        if binding is not None:
            result["binding_digest"] = binding_ref["binding_digest"]
            try:
                result["commit_proof_state"] = _observe_commit(store, suffix, binding, binding_ref["binding_digest"])
            except Exception:
                result["commit_proof_state"] = "outcome_unknown"
        return result
    except Exception as exc:
        if committing_proof:
            return {"ok": False, "operation_id": operation_id, "commit_proof_state": "outcome_unknown",
                    "error": {"code": "outcome_unknown", "message": "Commit outcome requires exact readback"}}
        if isinstance(exc, TaskServiceError):
            return {"ok": False, "operation_id": operation_id,
                    "error": {"code": exc.code, "message": safe_error(exc)}}
        if isinstance(exc, (ValueError, TypeError, KeyError)):
            return {"ok": False, "operation_id": operation_id,
                    "error": {"code": getattr(exc, "code", "invalid_argument"), "message": safe_error(exc)}}
        if isinstance(exc, sqlite3.Error):
            return {"ok": False, "operation_id": operation_id,
                    "error": {"code": "unavailable", "message": "Durable task storage is unavailable; no task fallback was created"}}
        raise



def pending_outcomes(store, scope: dict) -> list[dict]:
    """Undelivered effect outcomes; retry delivery without repeating the effect."""
    scoped = _scope(store, scope)
    result = []
    for row in store.conn.execute(
        """SELECT value FROM meta WHERE key LIKE 'task.outcome.%'
           AND json_extract(value,'$.acknowledged')=0
           AND json_extract(value,'$.scope')=? ORDER BY key""", (_json(scoped),)):
        outcome = json.loads(row["value"])
        if outcome["scope"] == scoped and not outcome["acknowledged"]:
            result.append(outcome)
    return result


def acknowledge_outcome(store, scope: dict, operation_id: str) -> bool:
    """Mark delivery acknowledged, retaining the original receipt and effect."""
    scoped = _scope(store, scope)
    key = "task.outcome." + _operation_key(scoped, _identifier(operation_id, "operation_id"))
    with tasks.transaction(store):
        row = store.conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        if not row:
            return False
        outcome = json.loads(row["value"])
        outcome["acknowledged"] = True
        store.conn.execute("UPDATE meta SET value=? WHERE key=?", (_json(outcome), key))
    return True


def task_owner_findings_for_nodes(nodes: list[dict], agent: str) -> list[dict]:
    """Describe legacy bare-``claude`` ownership without changing it.

    Native Claude hooks intentionally use ``claude`` and now stamp their
    source tool on creation. Only Kindex's old task_execute lane (and old
    unmarked records) can be repaired by the doctor command.
    """
    target = _identifier(agent, "agent")
    if target == "claude":
        return []
    findings = []
    for node in nodes:
        extra = node.get("extra") or {}
        claim = extra.get("claim") if isinstance(extra.get("claim"), dict) else {}
        owner_is_legacy = extra.get("owner") == "claude"
        claim_is_legacy = claim.get("agent") == "claude"
        if not (owner_is_legacy or claim_is_legacy):
            continue
        source_tool = extra.get("source_tool", "")
        if source_tool == "kindex.task_execute":
            classification, repairable = "legacy_task_execute", True
        elif source_tool:
            classification, repairable = "hook_owned", False
        else:
            classification, repairable = "possibly_stale", True
        findings.append({
            "id": node["id"],
            "title": node.get("title", ""),
            "owner": "claude" if owner_is_legacy else "",
            "claim_agent": "claude" if claim_is_legacy else "",
            "claim_expired": claim_is_legacy and tasks._claim_expired(claim),
            "source_tool": source_tool,
            "classification": classification,
            "repairable": repairable,
        })
    return findings


def task_owner_findings(store, agent: str) -> list[dict]:
    return task_owner_findings_for_nodes(
        tasks.list_tasks(store, status="all", limit=None), agent)


def _legacy_claim_request(receipt: dict, scope: dict) -> bool:
    """Verify a pre-operation-field claim against its persisted request digest.

    The result supplies the claim arguments, but default values may have
    been implicit. A matching writer alone also identifies ordinary edits.
    """
    result = receipt["result"]
    task = result["task"]
    claim = task["claim"]
    try:
        duration = datetime.fromisoformat(claim["expires_at"]) - datetime.fromisoformat(claim["claimed_at"])
    except (KeyError, ValueError, TypeError):
        return False
    ttl = round(duration.total_seconds() / 60)
    args = {"id": task["id"], "operation_id": result["operation_id"]}
    absent = object()
    if "note" not in claim:
        return False
    options = {
        "ttl_minutes": (ttl, absent) if ttl == 120 else (ttl,),
        "note": ("", absent) if claim["note"] == "" else (claim["note"],),
        "force": (absent, None, False, True),
        "expected_version": (absent, task["version"] - 1),
    }
    for values in product(*options.values()):
        fields = {k: v for k, v in zip(options, values) if v is not absent}
        if _request_digest("claim", {**args, **fields}, scope) == receipt.get("request_digest"):
            return True
    return False


def _legacy_update_request(receipt: dict, scope: dict) -> bool:
    """Old receipts saved the resulting task but omitted the edited field names."""
    result = receipt["result"]
    task = result["task"]
    args = {"id": task["id"], "operation_id": result["operation_id"]}
    # Try smaller edits first. Only the fixed update fields in the snapshot
    # can be reconstructed, so arbitrary receipt keys cannot expand the search.
    fields = sorted(_FIELDS.intersection(task))
    for size in range(1, len(fields) + 1):
        for names in combinations(fields, size):
            values = {name: task[name] for name in names}
            if _request_digest("update", {**args, **values}, scope) == receipt.get("request_digest"):
                return True
    return False


def _bare_claim(store, node: dict, claim: dict, scope: dict) -> bool:
    """Resolve unmarked claims from before session and repair provenance."""
    holder = claim["agent"]
    if holder == "claude" or "session_id" in claim:
        return False
    if claim.get("repaired_from") == "claude" or ":" not in holder:
        return True

    # The action index narrows this to historical repairs. The task write
    # immediately preceding a repair records its version, regardless of TZ.
    repair = store.conn.execute(
        """SELECT id FROM activity_log
           WHERE action='repair_task_owner' AND target_id=? AND actor=?
             AND EXISTS (SELECT 1 FROM json_each(details, '$.changes') WHERE value=?)
           ORDER BY id DESC LIMIT 1""",
        (node["id"], holder, "claim.agent: claude -> " + holder)
    ).fetchone()
    version = 0
    if repair:
        row = store.conn.execute(
            """SELECT json_extract(details, '$.task_version') FROM activity_log
               WHERE id<? AND target_id=? AND action='update_node'
               ORDER BY id DESC LIMIT 1""", (repair["id"], node["id"])
        ).fetchone()
        if row:
            version = row[0] or 0

    agent, _, session = holder.partition(":")
    writer = dict(scope, agent=agent.replace("%3A", ":").replace("%25", "%"),
                  session_id=session)
    receipts = store.conn.execute(
        """SELECT key, value FROM meta WHERE key GLOB 'task.operation.*'
           AND json_extract(value, '$.result.task.id')=?
           AND json_extract(value, '$.result.task.version')>?""",
        (node["id"], version))
    ambiguous = False
    for row in receipts:
        receipt = json.loads(row["value"])
        result = receipt["result"]
        task = result["task"]
        if task.get("claim") != claim:
            continue
        if "operation" in receipt:
            if receipt["operation"] == "claim":
                return False
            if receipt["operation"] != "update":
                ambiguous = True
            continue
        # A direct CLI/MCP claim has no service receipt of its own, but
        # a subsequent edit can still contain a copy of that claim.
        verified_edit = False
        for project in {scope["project_path"], task.get("project_path")} - {None}:
            for include_global in (False, True):
                writer.update(project_path=project, include_global=include_global)
                if row["key"] != "task.operation." + _operation_key(writer, result["operation_id"]):
                    continue
                if _legacy_claim_request(receipt, writer):
                    return False
                # A writer match alone cannot distinguish a refresh from
                # an edit. Only accept edits we can positively reconstruct.
                if _legacy_update_request(receipt, writer):
                    verified_edit = True
        if not verified_edit:
            ambiguous = True
    if ambiguous:
        raise tasks.TaskClaimedError(f"Cannot verify historical claim by {holder}")
    return True


def repair_task_owners(store, agent: str) -> list[dict]:
    """Repair opt-in legacy task ownership in one audited transaction.

    Expired claims are released instead of being transferred to a new agent.
    Source-stamped native hook claims are deliberately left alone.
    """
    target = _identifier(agent, "agent")
    repaired = []
    with tasks.transaction(store):
        for finding in task_owner_findings(store, target):
            if not finding["repairable"]:
                continue
            node = tasks.get_task(store, finding["id"])
            if node is None:
                continue
            extra = node.get("extra") or {}
            claim = extra.get("claim") if isinstance(extra.get("claim"), dict) else None
            changes = []
            if extra.get("owner") == "claude":
                extra["owner"] = target
                changes.append("owner: claude -> " + target)
            if claim and claim.get("agent") == "claude":
                if tasks._claim_expired(claim):
                    extra.pop("claim", None)
                    if extra.get("task_status") == "in_progress":
                        extra["task_status"] = "open"
                    changes.append("claim: released expired claude claim")
                else:
                    claim["agent"] = target
                    claim["repaired_from"] = "claude"
                    extra["claim"] = claim
                    changes.append("claim.agent: claude -> " + target)
            if not changes:
                continue
            node["extra"] = extra
            tasks._write_task(store, node)
            store._log_in_transaction(
                store.conn, "repair_task_owner", node["id"], node["title"], target,
                {"changes": changes, "source_tool": finding["source_tool"],
                 "classification": finding["classification"]},
            )
            repaired.append({**finding, "changes": changes})
    return repaired
