"""Graph-connected task lifecycle for Kindex.

Tasks are first-class graph nodes (type='task') with structured metadata
in the extra JSON field. They surface contextually via BFS traversal
through the knowledge graph -- linked concepts propagate task visibility.
"""

from __future__ import annotations

import datetime
import json
import uuid
from collections import deque
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from .trust import state_mark

if TYPE_CHECKING:
    from .store import Store

PRIORITY_LABELS = {1: "urgent", 2: "high", 3: "normal", 4: "low", 5: "someday"}
LABEL_TO_PRIORITY = {v: k for k, v in PRIORITY_LABELS.items()}
PRIORITY_WEIGHTS = {1: 0.9, 2: 0.7, 3: 0.5, 4: 0.3, 5: 0.1}

VALID_STATUSES = ("open", "in_progress", "done", "cancelled")
VALID_SCOPES = ("global", "contextual")
VALID_EFFORTS = ("small", "medium", "large")


def _now() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def _now_dt() -> datetime.datetime:
    # Claim TTLs measure elapsed minutes even when local clocks change.
    return datetime.datetime.now(datetime.timezone.utc)


def _claim_expires_at(ttl_minutes: int | None) -> str:
    ttl = 120 if ttl_minutes is None else ttl_minutes
    now = _now_dt()
    duration = datetime.timedelta(minutes=ttl)
    try:
        expiry = now + duration
    except OverflowError:
        # Local years 1 and 9999 can extend past the UTC datetime range.
        # Shift toward the representable range without changing the instant.
        offset = datetime.timezone.max if ttl < 0 else datetime.timezone.min
        expiry = now.astimezone(offset) + duration
    return expiry.isoformat()


def _claim_expired(claim: dict | None) -> bool:
    if not claim:
        return False
    expires = claim.get("expires_at")
    if not expires:
        return False
    try:
        expiry = datetime.datetime.fromisoformat(expires)
        return expiry <= datetime.datetime.now(expiry.tzinfo)
    except (ValueError, TypeError):
        return False


def _parse_priority(val: int | str) -> int:
    """Accept int 1-5 or label string, return int."""
    if isinstance(val, str):
        val = int(val) if val.isdigit() else LABEL_TO_PRIORITY.get(val.lower(), 3)
    return max(1, min(5, int(val)))


def _due_instant(due: str) -> datetime.datetime:
    """Interpret offset-free dates and times in the local zone on the due date."""
    when = datetime.datetime.fromisoformat(due)
    if when.tzinfo is not None:
        return when
    try:
        return when.astimezone()
    except (ValueError, OverflowError):
        # Local conversion can probe year 0 or 10000 at the datetime limits.
        # Borrow the local offset two days inward, keeping the original wall time.
        if when.year not in (datetime.MINYEAR, datetime.MAXYEAR):
            raise
        nearby = when + datetime.timedelta(days=2 if when.year == datetime.MINYEAR else -2)
        return when.replace(tzinfo=nearby.astimezone().tzinfo)


def compute_task_weight(priority: int, due: str | None = None) -> float:
    """Compute node weight from priority and due-date urgency.

    Returns float in [0.01, 1.0]. Higher = more important.
    """
    base = PRIORITY_WEIGHTS.get(priority, 0.5)

    if due:
        try:
            hours_until = (_due_instant(due) - _now_dt()).total_seconds() / 3600
            if hours_until <= 0:
                base += 0.2  # overdue
            elif hours_until <= 24:
                base += 0.15  # due today
            elif hours_until <= 72:
                base += 0.05  # due within 3 days
        except (ValueError, TypeError):
            pass

    return round(max(0.01, min(1.0, base)), 4)


# ── CRUD ──────────────────────────────────────────────────────────────


def normalize_due(value: str | None) -> str | None:
    """Normalize the documented natural-language and ISO task due dates."""
    if not value:
        return None
    try:
        datetime.datetime.fromisoformat(value)
        return value
    except (ValueError, TypeError):
        from .reminders import parse_time_spec
        due, _, kind = parse_time_spec(value)
        if kind != "once":
            raise ValueError("Task due date must be a one-time date")
        return due


@contextmanager
def transaction(store: Store):
    """Join a task-service transaction, or atomically commit a legacy operation."""
    conn = store.conn
    own = not conn.in_transaction
    if own:
        conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
        if own:
            conn.commit()
    except BaseException:
        if own:
            conn.rollback()
        raise


def get_task(store: Store, task_id: str) -> dict | None:
    row = store.conn.execute(
        "SELECT * FROM nodes WHERE id = ? AND type = 'task'", (task_id,)
    ).fetchone()
    return store._row_to_dict(row) if row else None


def _write_task(store: Store, node: dict, *, create: bool = False) -> dict:
    """Persist all task state and its audit row in the caller's transaction."""
    from .privacy import redact, redact_text
    node["title"] = redact_text(node["title"])
    node["content"] = redact_text(node.get("content") or "")
    extra = redact(node.get("extra") or {})
    status = extra.get("task_status", "open")
    node["status"] = "archived" if status in ("done", "cancelled") else "active"
    extra["task_version"] = int(extra.get("task_version", 0)) + 1
    node["extra"] = extra
    weight = 0.01 if node["status"] == "archived" else compute_task_weight(
        extra.get("priority", 3), extra.get("due"))
    now = _now()
    domains = redact(node.get("domains") or [])
    values = (node["title"], node["content"], weight, json.dumps(domains),
              node["status"], node.get("audience", "private"), json.dumps(extra), now)
    if create:
        store.conn.execute(
            """INSERT INTO nodes (title,content,weight,domains,status,audience,extra,
               updated_at,id,type,created_at,last_accessed,prov_when)
               VALUES (?,?,?,?,?,?,?,?,?,'task',?,?,?)""",
            (*values, node["id"], now, now, now))
    else:
        store.conn.execute(
            """UPDATE nodes SET title=?,content=?,weight=?,domains=?,status=?,
               audience=?,extra=?,updated_at=? WHERE id=?""", (*values, node["id"]))
    store._log_in_transaction(store.conn, "add_node" if create else "update_node",
                              node["id"], node["title"],
                              details={"task_version": extra["task_version"]})
    from .vectors import enqueue_embedding
    enqueue_embedding(store, node["id"], commit=False)
    return get_task(store, node["id"])


def _dependencies(store: Store, task_id: str, refs: list[str]) -> list[str]:
    if not isinstance(refs, list) or any(not isinstance(ref, str) or not ref for ref in refs):
        raise ValueError("Task dependencies must be a list of IDs")
    result = list(dict.fromkeys(refs))
    for ref in result:
        if ref == task_id or get_task(store, ref) is None:
            raise ValueError(f"Invalid task dependency: {ref}")
        pending, seen = [ref], set()
        while pending:
            current = pending.pop()
            if current == task_id:
                raise ValueError("Task dependencies must not contain a cycle")
            if current in seen:
                continue
            seen.add(current)
            node = get_task(store, current)
            if node:
                pending.extend((node.get("extra") or {}).get("dependencies", []))
    return result


def create_task(
    store: Store,
    title: str,
    *,
    content: str = "",
    priority: int | str = 3,
    due: str | None = None,
    scope: str = "contextual",
    effort: str | None = None,
    link_to: list[str] | None = None,
    domains: list[str] | None = None,
    project_path: str | None = None,
    session_id: str | None = None,
    owner: str = "",
    dependencies: list[str] | None = None,
    audience: str = "private",
    external_id: str = "",
    namespace: str = "",
    source_tool: str = "",
    source_refs: list[dict] | None = None,
) -> str:
    """Create a task node and optionally link it to existing nodes."""
    pri = _parse_priority(priority)
    if not isinstance(title, str) or not title.strip():
        raise ValueError("Task title is required")
    due = normalize_due(due)

    extra = {
        "task_status": "open",
        "priority": pri,
        "scope": scope if scope in VALID_SCOPES else "contextual",
    }
    if source_refs:
        extra["source_refs"] = source_refs
    if due:
        extra["due"] = due
    if effort and effort in VALID_EFFORTS:
        extra["effort"] = effort
    if project_path:
        extra["project_path"] = str(Path(project_path).resolve())
    if session_id:
        extra["conversation_id"] = session_id
    if owner:
        extra["owner"] = owner
    if external_id:
        extra["external_id"] = external_id
    if namespace:
        extra["task_namespace"] = namespace
    if source_tool:
        extra["source_tool"] = source_tool
    with transaction(store):
        # Validate every target before minting a node; failed linking is atomic.
        targets = []
        for ref in link_to or []:
            # Store.get_node touches last_accessed and commits. Task mutation
            # must retain its write lock through the operation receipt.
            row = store.conn.execute("SELECT id FROM nodes WHERE id=?", (ref,)).fetchone()
            target = {"id": row["id"]} if row else store.get_node_by_title(ref)
            if not target:
                raise ValueError(f"Task link target not found: {ref}")
            targets.append(target["id"])
        task_id = uuid.uuid4().hex[:12]
        extra["dependencies"] = _dependencies(store, task_id, dependencies or [])
        _write_task(store, {"id": task_id, "title": title, "content": content,
                           "domains": domains or [], "audience": audience,
                           "extra": extra}, create=True)
        for target in set(targets):
            for left, right in ((task_id, target), (target, task_id)):
                store.conn.execute(
                    """INSERT INTO edges (from_id,to_id,type,weight,created_at)
                       VALUES (?,?,'context_of',0.6,?)""", (left, right, _now()))
        return task_id


def complete_task(store: Store, task_id: str, *, actor: str | None = None,
                  force: bool = False) -> dict | None:
    """Mark a task as done."""
    return update_task(store, task_id, actor=actor, force=force, task_status="done")


def cancel_task(store: Store, task_id: str, *, actor: str | None = None,
                force: bool = False) -> dict | None:
    """Cancel a task."""
    return update_task(store, task_id, actor=actor, force=force, task_status="cancelled")


class TaskClaimedError(ValueError):
    """A status change would drop a live claim another agent holds."""

    code = "task_claimed"


class TaskCopyError(TaskClaimedError):
    """The task is planned elsewhere, and this graph only holds a copy to read."""

    code = "task_copy"


def _refuse_copy(extra: dict) -> None:
    """Not even ``force`` decides here: the owner would never hear of it."""
    copy = extra.get("copy_of")
    if copy:
        raise TaskCopyError(
            f"This is a copy of {copy['source']} task {copy['id']}, read at {copy['as_of']}; "
            f"ask {copy['source']} to claim, change or finish it")


def _refuse_foreign_claim(extra: dict, actor: str | None, force: bool) -> None:
    claim = extra.get("claim")
    if not claim or force or _claim_expired(claim):
        return
    holder = str(claim.get("agent") or "")
    if actor is not None and actor.strip() == holder:
        return
    raise TaskClaimedError(
        f"Task claimed by {holder or 'unknown'}; the holder releases it, "
        "or the change is forced")


def update_task(store: Store, task_id: str, *, actor: str | None = None,
                force: bool = False, **fields) -> dict | None:
    """Update task-specific fields: priority, task_status, due, effort, scope.

    A status change that ends a claim (done, cancelled, open) is the claim
    holder's (``actor``) unless ``force``: it used to drop another agent's
    live claim without a word."""
    with transaction(store):
        node = get_task(store, task_id)
        if not node:
            return None
        before = json.dumps(node, sort_keys=True)
        extra = node.get("extra") or {}
        _refuse_copy(extra)
        expected = fields.get("expected_version")
        if expected is not None and expected != int(extra.get("task_version", 0)):
            raise ValueError("Task version conflict")
        if "priority" in fields:
            extra["priority"] = _parse_priority(fields["priority"])
        if "task_status" in fields:
            status = fields["task_status"]
            if status not in VALID_STATUSES:
                raise ValueError(f"Invalid task status: {status}")
            if status == "done":
                extra.setdefault("completed_at", _now())
            else:
                extra.pop("completed_at", None)
            if status in ("done", "cancelled", "open"):
                _refuse_foreign_claim(extra, actor, force)
                extra.pop("claim", None)
            extra["task_status"] = status
        if "due" in fields:
            due = normalize_due(fields["due"])
            if due:
                extra["due"] = due
            else:
                extra.pop("due", None)
        if "effort" in fields:
            extra["effort"] = fields["effort"]
        if "scope" in fields and fields["scope"] in VALID_SCOPES:
            extra["scope"] = fields["scope"]
        for field in ("owner", "active_form"):
            if field in fields:
                extra[field] = fields[field]
        if "dependencies" in fields:
            extra["dependencies"] = _dependencies(store, task_id, fields["dependencies"])
        for field in ("title", "content"):
            if field in fields:
                if field == "title" and not str(fields[field]).strip():
                    raise ValueError("Task title is required")
                node[field] = fields[field]
        node["extra"] = extra
        if json.dumps(node, sort_keys=True) == before:
            return node
        return _write_task(store, node)


def claim_task(
    store: Store,
    task_id: str,
    agent: str,
    *,
    ttl_minutes: int = 120,
    note: str = "",
    force: bool = False,
) -> dict | None:
    """Claim a task for an agent with an expiry to avoid stale locks."""
    if not agent.strip():
        raise ValueError("Agent is required")
    with transaction(store):
        node = get_task(store, task_id)
        if not node:
            return None
        extra = node.get("extra") or {}
        _refuse_copy(extra)
        if extra.get("task_status") in ("done", "cancelled"):
            raise ValueError("Cannot claim a completed or cancelled task; reopen it first")
        existing = extra.get("claim")
        # The holder may refresh its own claim, as a lock holder may.
        if (existing and not _claim_expired(existing) and not force
                and existing.get("agent") != agent.strip()):
            owner = existing.get("agent", "unknown")
            raise ValueError(f"Task already claimed by {owner}")
        extra["task_status"] = "in_progress"
        extra["claim"] = {
            "agent": agent.strip(),
            "claimed_at": _now(),
            "expires_at": _claim_expires_at(ttl_minutes),
            "note": note,
        }

        node["extra"] = extra
        return _write_task(store, node)


def release_task_claim(store: Store, task_id: str, *, agent: str = "", force: bool = False) -> dict | None:
    """Release a task claim. Non-forced releases must match the claiming agent."""
    with transaction(store):
        node = get_task(store, task_id)
        if not node:
            return None
        extra = node.get("extra") or {}
        _refuse_copy(extra)
        claim = extra.get("claim")
        if not claim:
            return node
        if claim.get("agent") != agent and not force:
            raise ValueError(
                f"Task claimed by {claim.get('agent', 'unknown')}")
        extra.pop("claim", None)
        if extra.get("task_status") == "in_progress":
            extra["task_status"] = "open"

        node["extra"] = extra
        return _write_task(store, node)


Words = Annotated[str, Field(pattern=r"\S")]


class TaskCopy(BaseModel):
    """Whose task a copy is, and what its planner last said about it."""

    model_config = ConfigDict(extra="forbid", strict=True)

    source: Words
    id: Words
    version: int = Field(ge=0)
    as_of: str
    repo: Words
    held_by: str | None

    @field_validator("as_of")
    @classmethod
    def _moment(cls, value: str) -> str:
        # Python 3.10 can't read the "Z" that other tools write for UTC.
        value = value[:-1] + "+00:00" if value.endswith("Z") else value
        try:
            when = datetime.datetime.fromisoformat(value)
        except ValueError:
            when = None
        if when is None or when.tzinfo is None:
            raise ValueError("must be a time with an offset")
        return value

    @field_validator("source", "id")
    @classmethod
    def _keepable(cls, value: str) -> str:
        from .privacy import redact_text
        if redact_text(value) != value:
            raise ValueError("would be redacted, so a repeat could not be recognised")
        return value

    def age(self) -> tuple[int, datetime.datetime]:
        """The planner counts its changes; its clock only orders two reads of one version."""
        return self.version, datetime.datetime.fromisoformat(self.as_of)


class PlannedTask(TaskCopy):
    """One ``planned-task/1`` message from the tool that plans the task."""

    message_schema: Literal["planned-task/1"] = Field(alias="schema")
    title: Words
    state: Literal["open", "in_progress", "done"]


def keep_copy(store: Store, message: dict, *, project_path: str | None = None) -> dict:
    """Keep what the tool that plans a task last said about it, for reading.

    The highest version wins whichever message arrives last, so a message that
    arrives twice, or late, changes nothing. Each project keeps its own copy."""
    try:
        said = PlannedTask.model_validate(message)
    except ValidationError as error:
        # Names the field and the rule, and never repeats what was sent.
        raise ValueError("Unsupported task copy: " + "; ".join(
            f"{'.'.join(map(str, e['loc'])) or 'message'}: {e['msg']}"
            for e in error.errors())) from None
    copy = said.model_dump(include=set(TaskCopy.model_fields))
    project = str(Path(project_path).resolve()) if project_path else None
    with transaction(store):
        for node in list_tasks(store, status="all", limit=None):
            extra = node.get("extra") or {}
            if not extra.get("copy_of") or extra.get("project_path") != project:
                continue
            known = TaskCopy.model_validate(extra["copy_of"])
            if (known.source, known.id) == (said.source, said.id):
                if said.age() <= known.age():
                    return node
                break
        else:
            # A priority here would be a rank beside the owner's, so it stays at normal.
            node = get_task(store, create_task(store, said.title, project_path=project))
        extra = node["extra"]
        extra.update(copy_of=copy, task_status=said.state)
        if said.state == "done":
            extra.setdefault("completed_at", _now())
        else:
            extra.pop("completed_at", None)
        node["title"], node["extra"] = said.title, extra
        return _write_task(store, node)


def cleanup_expired_claims(store: Store) -> int:
    """Release expired task claims and return the number cleaned up.

    list_tasks is only a prefilter: each release re-checks expiry inside
    the atomic update (mirrors locks.cleanup_expired_locks) so a claim
    refreshed mid-sweep is not dropped.
    """
    count = 0
    for task in list_tasks(store, status="in_progress", limit=None):
        if not _claim_expired((task.get("extra") or {}).get("claim")):
            continue

        with transaction(store):
            fresh = get_task(store, task["id"])
            if fresh and _claim_expired((fresh.get("extra") or {}).get("claim")):
                release_task_claim(store, task["id"], force=True)
                count += 1
    return count


# ── Queries ───────────────────────────────────────────────────────────


def task_sort_key(task: dict) -> tuple:
    """Order by descending weight, then chronological due date, undated last."""
    extra = task.get("extra") or {}
    due = extra.get("due")
    try:
        instant = _due_instant(due) if due else None
    except (TypeError, ValueError):
        instant = None  # Treat unreadable legacy dates as undated.
    return (-task.get("weight", 0), instant is None, instant)


def list_tasks(
    store: Store,
    *,
    status: str = "open",
    scope: str | None = None,
    domain: str | None = None,
    project_path: str | None = None,
    limit: int | None = 20,
    conversation_id: str | None = None,
    max_priority: int | None = None,
) -> list[dict]:
    """List tasks with filters. Returns sorted by weight DESC, then due date."""
    if status not in (*VALID_STATUSES, "all"):
        raise ValueError(f"Invalid task status: {status}")
    if limit is not None and (type(limit) is not int or limit <= 0):
        raise ValueError("Task list limit must be positive")
    node_status = "active" if status in ("open", "in_progress") else None
    if status == "all":
        node_status = None
    # Filter before limiting: a global high-priority backlog must not hide local work.
    query = "SELECT * FROM nodes WHERE type = 'task'"
    params = []
    if node_status:
        query += " AND status = ?"
        params.append(node_status)
    tasks = [store._row_to_dict(row) for row in store.conn.execute(query, params)]

    result = []
    for t in tasks:
        extra = t.get("extra") or {}
        ts = extra.get("task_status", "open")

        # Status filter
        if status != "all" and ts != status:
            continue

        # Scope filter
        if scope and extra.get("scope") != scope:
            continue
        if max_priority is not None and extra.get("priority", 3) > max_priority:
            continue
        if conversation_id and extra.get("conversation_id") != conversation_id:
            continue

        # Domain filter
        if domain:
            node_domains = t.get("domains") or []
            if domain.lower() not in [d.lower() for d in node_domains]:
                continue

        # Project path filter
        if project_path and extra.get("project_path"):
            current = Path(project_path).resolve()
            target = Path(extra["project_path"]).resolve()
            if current != target and target not in current.parents:
                continue

        result.append(t)

    result.sort(key=task_sort_key)
    return result if limit is None else result[:limit]


# ── Graph traversal ───────────────────────────────────────────────────


def store_bfs(
    store: Store,
    seeds: list[str],
    max_hops: int = 2,
    min_weight: float = 0.1,
    type_filter: str | None = None,
) -> list[dict]:
    """BFS over Store edges with multiplicative weight decay.

    Traverses through ALL node types but can filter results to only
    include nodes of a specific type. This allows discovery through
    intermediate concepts (kitchen -> cooking-dinner -> stir-soup).

    Returns list of dicts with id, title, type, depth, proximity,
    sorted by proximity descending.
    """
    visited = set(seeds)
    frontier = deque((seed, 0, 1.0) for seed in seeds)
    results = []

    while frontier:
        node_id, depth, cum_weight = frontier.popleft()
        if depth >= max_hops:
            continue

        # Follow edges in both directions
        edges = store.edges_from(node_id, semantic_only=True)
        try:
            edges += store.edges_to(node_id, semantic_only=True)
        except AttributeError:
            pass

        for edge in edges:
            # Determine the neighbor
            target = edge["to_id"] if edge.get("from_id") == node_id else edge.get("from_id", edge["to_id"])
            new_weight = cum_weight * edge.get("weight", 0.5)

            if target in visited or new_weight < min_weight:
                continue
            visited.add(target)

            node = store.get_node(target)
            if not node:
                continue

            if not type_filter or node.get("type") == type_filter:
                results.append({
                    "id": target,
                    "title": node.get("title", ""),
                    "type": node.get("type", ""),
                    "depth": depth + 1,
                    "proximity": new_weight,
                    "weight": node.get("weight", 0),
                    "extra": node.get("extra") or {},
                })

            # Always continue traversal regardless of type match
            frontier.append((target, depth + 1, new_weight))

    results.sort(key=lambda r: r["proximity"], reverse=True)
    return results


def nearby_tasks(
    store: Store,
    seed_ids: list[str],
    max_hops: int = 2,
) -> list[dict]:
    """Find open/in-progress tasks reachable from seed nodes via BFS.

    Returns tasks sorted by proximity * weight (graph-boosted priority).
    """
    if not seed_ids:
        return []

    hits = store_bfs(store, seed_ids, max_hops=max_hops, type_filter="task")

    # Filter to actionable tasks
    results = []
    for h in hits:
        ts = h["extra"].get("task_status", "open")
        if ts in ("open", "in_progress"):
            h["score"] = h["proximity"] * h["weight"]
            results.append(h)

    results.sort(key=lambda r: r["score"], reverse=True)
    return results


# ── Formatting ────────────────────────────────────────────────────────


def format_task(task: dict) -> str:
    """Format a single task for display."""
    extra = task.get("extra") or {}
    pri = extra.get("priority", 3)
    p_label = PRIORITY_LABELS.get(pri, "normal")
    ts = extra.get("task_status", "open")
    due = extra.get("due", "")
    effort = extra.get("effort", "")
    scope = extra.get("scope", "contextual")

    lines = [
        f"  {task.get('id', '?')}: {task.get('title', '?')} ({ts})",
        f"    Priority: {p_label} ({pri})  |  Scope: {scope}  |  Weight: {task.get('weight', 0):.2f}",
    ]
    if due:
        lines.append(f"    Due: {due}")
    if effort:
        lines.append(f"    Effort: {effort}")
    claim = extra.get("claim") or {}
    if claim:
        lines.append(
            f"    Claimed by: {claim.get('agent', '?')} until {claim.get('expires_at', '?')}"
        )
    if ts not in ("done", "cancelled") and (mark := state_mark(task)):
        lines.append(f"    State:{mark}")
    copy = extra.get("copy_of")
    if copy:
        lines.append(f"    Copy of {copy['source']} task {copy['id']}, version {copy['version']}, "
                     f"as of {copy['as_of']}  |  Held by: {copy['held_by'] or 'nobody'}")
    if task.get("content"):
        lines.append(f"    Notes: {task['content'][:120]}")
    return "\n".join(lines)


def format_task_list(tasks: list[dict]) -> str:
    """Format a list of tasks for display."""
    if not tasks:
        return "No tasks found."
    lines = []
    for t in tasks:
        extra = t.get("extra") or {}
        pri = extra.get("priority", 3)
        p_tag = f"P{pri}"
        ts = extra.get("task_status", "open")
        due = extra.get("due", "")
        due_str = f" due:{due[:10]}" if due else ""
        scope = extra.get("scope", "contextual")
        scope_tag = " [global]" if scope == "global" else ""
        claim = extra.get("claim") or {}
        claim_str = f" claimed:{claim.get('agent')}" if claim else ""
        copy = extra.get("copy_of")
        if copy:
            claim_str = f" copy of {copy['source']} as of {copy['as_of']}"
            if copy["held_by"]:
                claim_str += f" held:{copy['held_by']}"
        proximity = t.get("proximity")
        prox_str = f" prox={proximity:.2f}" if proximity is not None else ""

        task_ref = t.get("_graph_ref") or t.get("id", "?")[:12]
        line = (f"  [{p_tag}] {t.get('title', '?')}{due_str}{scope_tag}{claim_str}{prox_str}"
                f"  w={t.get('weight', 0):.2f}  {task_ref}")
        if t.get("_graph_source"):
            line += f"  graph:{t['_graph_source']}"
        if ts not in ("done", "cancelled"):
            line += state_mark(t)
        lines.append(line)
    return "\n".join(lines)
