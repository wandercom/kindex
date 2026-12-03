"""Bounded, read-only evidence discovery for task graph backfills.

Discovery returns evidence candidates, never graph mutations or an apply plan.
External GitHub and Linear reads are supplied as a timestamped snapshot because
the standalone CLI has no service credentials or MCP client.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from . import tasks
from .models import DurableSourceRef
from .privacy import redact_text
from .retrieve import hybrid_search
from .store import Store
from .trust import node_trust_decision

MAX_DISCOVERY_TASKS = 250
MAX_DISCOVERY_QUERIES = 4
MAX_DISCOVERY_HITS_PER_QUERY = 8
MAX_EVIDENCE_PER_TASK = 80
MAX_EXCERPT_CHARS = 600
MAX_SOURCE_SNAPSHOT_AGE_HOURS = 48

LINEAR_RE = re.compile(r"\b[A-Z][A-Z0-9]{1,9}-\d+\b")
GITHUB_URL_RE = re.compile(
    r"https://github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)/pull/(\d+)\b",
    re.IGNORECASE,
)
GITHUB_REF_RE = re.compile(r"\b([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)#(\d+)\b")
BACKTICK_RE = re.compile(r"`([^`\n]{3,120})`")
SYMBOL_RE = re.compile(
    r"\b(?:[A-Z][A-Z0-9_]{2,}|[A-Za-z_][A-Za-z0-9_]*[._][A-Za-z0-9_.]+)\b"
)
WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9_-]{3,}")
STOP_WORDS = {
    "about",
    "after",
    "again",
    "already",
    "before",
    "being",
    "between",
    "check",
    "confirm",
    "could",
    "create",
    "current",
    "during",
    "first",
    "from",
    "have",
    "into",
    "issue",
    "only",
    "other",
    "should",
    "their",
    "there",
    "these",
    "those",
    "through",
    "under",
    "using",
    "verify",
    "what",
    "when",
    "which",
    "while",
    "with",
    "would",
    "task",
    "work",
    "production",
    "implementation",
    "related",
    "followup",
    "follow-up",
    "issues",
    "pr",
    "prs",
    "status",
    "review",
    "support",
    "ensure",
    "needed",
    "change",
    "changes",
    "please",
    "make",
    "add",
    "update",
}
HISTORY_TYPES = {"session", "coordination", "task"}
SUBJECT_TYPES = {
    "session",
    "coordination",
    "task",
    "decision",
    "checkpoint",
    "concept",
    "artifact",
    "document",
    "question",
}
HISTORY_MARKERS = {
    "handoff": re.compile(
        r"\b(hand.?off|successor|follow.?up|assigned to)\b", re.IGNORECASE
    ),
    "stop_evidence": re.compile(
        r"\b(stop report|stop receipt|complete.?task|terminal report)\b",
        re.IGNORECASE,
    ),
}


@dataclass(frozen=True)
class ExternalRef:
    source: str
    identifier: str
    locator: str

    @property
    def key(self) -> str:
        identity = (
            self.identifier.casefold()
            if self.source == "github_pr"
            else self.identifier.upper()
        )
        return f"{self.source}:{identity}"


@dataclass
class SourceSnapshot:
    captured_at: str | None
    linear: dict[str, dict[str, Any]] = field(default_factory=dict)
    github: dict[str, dict[str, Any]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    available: bool = True
    conflicts: set[str] = field(default_factory=set)


def _parse_time(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    return parsed.astimezone(timezone.utc)


def load_source_snapshot(path: str | Path) -> SourceSnapshot:
    """Load the canonical v1 source snapshot; malformed sources fail closed."""
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return SourceSnapshot(
            None,
            warnings=[f"snapshot_unavailable:{type(exc).__name__}"],
            available=False,
        )
    if not isinstance(raw, dict) or raw.get("version") != 1:
        return SourceSnapshot(
            None, warnings=["unsupported_snapshot_version"], available=False
        )
    captured_at = raw.get("captured_at")
    if _parse_time(captured_at) is None:
        return SourceSnapshot(
            None, warnings=["invalid_snapshot_capture_time"], available=False
        )

    snapshot = SourceSnapshot(captured_at)
    for error in raw.get("source_errors", []) if isinstance(raw, dict) else []:
        if not isinstance(error, dict):
            snapshot.warnings.append("invalid_external_source_error")
            continue
        requested = error.get("source")
        returned = error.get("returned_identifier")
        if (
            isinstance(requested, str)
            and isinstance(returned, str)
            and LINEAR_RE.fullmatch(requested)
            and LINEAR_RE.fullmatch(returned)
        ):
            snapshot.warnings.append(
                f"external_identifier_mismatch:{requested}:{returned}"
            )
        else:
            snapshot.warnings.append("external_source_unresolved")
    linear_rows = raw.get("linear_issues", [])
    github_rows = raw.get("github_prs", [])
    if not isinstance(linear_rows, list) or not isinstance(github_rows, list):
        return SourceSnapshot(
            captured_at, warnings=["invalid_snapshot_collections"], available=False
        )

    for row in linear_rows:
        if not isinstance(row, dict):
            snapshot.warnings.append("invalid_linear_row")
            continue
        identifier = row.get("identifier")
        url = row.get("url")
        parsed = urlparse(url) if isinstance(url, str) else None
        path_match = (
            re.search(r"/issue/([A-Z][A-Z0-9]{1,9}-\d+)(?:/|$)", parsed.path)
            if parsed
            else None
        )
        if (
            not isinstance(identifier, str)
            or not LINEAR_RE.fullmatch(identifier)
            or not parsed
            or parsed.scheme != "https"
            or parsed.hostname != "linear.app"
            or not path_match
            or path_match.group(1) != identifier
            or row.get("id") not in (None, identifier)
            or identifier in snapshot.linear
        ):
            if isinstance(identifier, str) and identifier in snapshot.linear:
                snapshot.conflicts.add(f"linear:{identifier}")
                snapshot.linear[identifier]["conflict"] = "duplicate_snapshot_identity"
            snapshot.warnings.append("invalid_or_conflicting_linear_source")
            continue
        snapshot.linear[identifier] = _bounded_source_row(row)

    for row in github_rows:
        if not isinstance(row, dict):
            snapshot.warnings.append("invalid_github_row")
            continue
        repository = row.get("repository")
        number = row.get("number")
        url = row.get("url")
        parsed = urlparse(url) if isinstance(url, str) else None
        url_match = GITHUB_URL_RE.fullmatch(url or "")
        key = f"{repository}#{number}"
        canonical_key = key.casefold()
        if (
            not isinstance(repository, str)
            or not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository)
            or type(number) is not int
            or number <= 0
            or not parsed
            or parsed.scheme != "https"
            or parsed.hostname != "github.com"
            or not url_match
            or f"{url_match.group(1)}/{url_match.group(2)}#{url_match.group(3)}" != key
            or canonical_key in snapshot.github
        ):
            if canonical_key in snapshot.github:
                snapshot.conflicts.add(f"github_pr:{canonical_key}")
                snapshot.github[canonical_key]["conflict"] = (
                    "duplicate_snapshot_identity"
                )
            snapshot.warnings.append("invalid_or_conflicting_github_source")
            continue
        snapshot.github[canonical_key] = _bounded_source_row(row)
    return snapshot


def _bounded_source_row(row: dict[str, Any]) -> dict[str, Any]:
    """Copy only supported source fields and cap untrusted text payloads."""
    allowed = {
        "identifier",
        "repository",
        "number",
        "url",
        "title",
        "status",
        "status_type",
        "state",
        "merged_at",
        "updated_at",
        "observed_at",
        "description",
        "body",
        "patch_excerpt",
        "scope_matches",
        "outcome_satisfied",
        "scope_evidence",
        "scope_task_id",
        "scope_reviewed_by",
        "scope_reviewed_at",
    }
    result = {}
    for key in allowed:
        value = row.get(key)
        if isinstance(value, str):
            result[key] = redact_text(value[:16000])
        elif key in {"scope_matches", "outcome_satisfied"} and type(value) is bool:
            result[key] = value
    return result


def _snapshot_fresh(snapshot: SourceSnapshot | None, *, now: datetime) -> bool:
    if snapshot is None or not snapshot.available:
        return False
    captured = _parse_time(snapshot.captured_at)
    return bool(
        captured
        and captured <= now
        and (now - captured).total_seconds() <= MAX_SOURCE_SNAPSHOT_AGE_HOURS * 3600
    )


def extract_external_refs(text: str) -> list[ExternalRef]:
    """Extract exact issue/PR references; bare PR numbers are intentionally omitted."""
    found: dict[str, ExternalRef] = {}
    for match in LINEAR_RE.finditer(text or ""):
        identifier = match.group(0)
        ref = ExternalRef("linear", identifier, f"linear:{identifier}")
        found.setdefault(ref.key, ref)
    for match in GITHUB_URL_RE.finditer(text or ""):
        owner, repo, number = match.groups()
        repository = f"{owner}/{repo}"
        ref = ExternalRef(
            "github_pr",
            f"{repository}#{number}",
            f"https://github.com/{repository}/pull/{number}",
        )
        found.setdefault(ref.key, ref)
    for match in GITHUB_REF_RE.finditer(text or ""):
        repository, number = match.groups()
        ref = ExternalRef(
            "github_pr",
            f"{repository}#{number}",
            f"https://github.com/{repository}/pull/{number}",
        )
        found.setdefault(ref.key, ref)
    return sorted(found.values(), key=lambda item: (item.source, item.identifier))


def _node_ref(store: Store, node_id: str) -> dict[str, Any]:
    """Return Kindex's validated durable locator, not an invented node URL."""
    graph_id = store.graph_id
    if not graph_id:
        raise ValueError("selected Kindex graph has no durable graph identity")
    return DurableSourceRef(
        node_id=node_id,
        graph_id=graph_id,
        db_path=str(store.db_path.resolve()),
        project_path=str(getattr(store.config, "_project_path", None) or ""),
        profile=str(getattr(store.config, "active_profile", None) or ""),
    ).model_dump(mode="json")


def _node_key(store: Store, node_id: str) -> str:
    return f"kindex:{store.graph_id}:{node_id}"


def _excerpt(node: dict[str, Any]) -> str:
    value = " ".join(
        str(part).strip()
        for part in (node.get("title"), node.get("content"))
        if isinstance(part, str) and part.strip()
    )
    return redact_text(value[:MAX_EXCERPT_CHARS])


def _scope_for_node(task: dict, node: dict, *, relation: str = "") -> str:
    task_path = ((task.get("extra") or {}).get("project_path") or "").strip()
    node_extra = node.get("extra") or {}
    node_path = (
        node_extra.get("project_path") or node.get("prov_source") or ""
    ).strip()
    if task_path and node_path and task_path == node_path:
        return "same_project_path"
    if relation:
        return "graph_neighbor"
    return "retrieval_candidate"


class EvidenceCollector:
    """Composable collectors sharing one deduplicated, per-task evidence set."""

    def __init__(
        self,
        store: Store,
        *,
        source_snapshot: SourceSnapshot | None = None,
        top_k: int = MAX_DISCOVERY_HITS_PER_QUERY,
        max_queries: int = MAX_DISCOVERY_QUERIES,
        now: datetime | None = None,
    ) -> None:
        if not 1 <= top_k <= MAX_DISCOVERY_HITS_PER_QUERY:
            raise ValueError(
                f"top_k must be between 1 and {MAX_DISCOVERY_HITS_PER_QUERY}"
            )
        if not 1 <= max_queries <= MAX_DISCOVERY_QUERIES:
            raise ValueError(
                f"max_queries must be between 1 and {MAX_DISCOVERY_QUERIES}"
            )
        self.store = store
        self.snapshot = source_snapshot
        self.top_k = top_k
        self.max_queries = max_queries
        self.now = now or datetime.now(timezone.utc)
        self._fresh_snapshot = _snapshot_fresh(source_snapshot, now=self.now)

    def collect(self, task: dict) -> dict[str, Any]:
        """Run all bounded collectors for one task and classify conservatively."""
        if task.get("type") != "task" or not task.get("id"):
            raise ValueError("discovery requires a task node with an id")
        records: dict[str, dict[str, Any]] = {}
        counts = {
            "exact_references": 0,
            "graph_neighbors": 0,
            "history_hits": 0,
            "subject_search_hits": 0,
            "external_subject_search_hits": 0,
            "history_queries": 0,
            "subject_search_queries": 0,
        }
        warnings = (
            list(self.snapshot.warnings)
            if self.snapshot
            else ["external_snapshot_not_provided"]
        )
        task_text = "\n".join(str(task.get(k) or "") for k in ("title", "content"))
        task_refs = extract_external_refs(task_text)
        neighbors = self._neighbors(task)
        neighbor_refs: list[tuple[ExternalRef, dict, str]] = []
        for neighbor, relation, direction in neighbors:
            counts["graph_neighbors"] += 1
            self._record_node(
                task,
                neighbor,
                records,
                route="graph_neighbor",
                scope=f"{direction}:{relation}",
                relation=relation,
            )
            for ref in extract_external_refs(
                "\n".join(str(neighbor.get(k) or "") for k in ("title", "content"))
            ):
                neighbor_refs.append((ref, neighbor, f"{direction}:{relation}"))
        for dependency_id in (task.get("extra") or {}).get("dependencies", []):
            if not isinstance(dependency_id, str):
                warnings.append("invalid_task_dependency_id")
                continue
            dependency = self.store.peek_node(dependency_id)
            if dependency and dependency.get("type") == "task":
                self._record_node(
                    task,
                    dependency,
                    records,
                    route="task_dependency",
                    scope="canonical_task_dependency",
                    relation="depends_on",
                )
                for ref in extract_external_refs(
                    "\n".join(
                        str(dependency.get(k) or "") for k in ("title", "content")
                    )
                ):
                    neighbor_refs.append((ref, dependency, "task_dependency"))

        for ref, origin in ((ref, task) for ref in task_refs):
            counts["exact_references"] += 1
            self._record_external(
                task,
                ref,
                origin,
                records,
                route="task_text_exact_ref",
                scope="task_text",
            )
        for ref, origin, scope in neighbor_refs:
            counts["exact_references"] += 1
            self._record_external(
                task, ref, origin, records, route="neighbor_exact_ref", scope=scope
            )

        searched, search_warnings = self._search_history_and_subject(
            task, task_refs, neighbor_refs, records
        )
        counts["history_hits"] = searched["history_hits"]
        counts["subject_search_hits"] = searched["subject_search_hits"]
        counts["external_subject_search_hits"] = searched[
            "external_subject_search_hits"
        ]
        counts["history_queries"] = searched["history_queries"]
        counts["subject_search_queries"] = searched["subject_search_queries"]
        warnings.extend(search_warnings)

        limited = list(records.values())[:MAX_EVIDENCE_PER_TASK]
        if len(records) > MAX_EVIDENCE_PER_TASK:
            warnings.append("evidence_limit_reached")
        for item in limited:
            item["routes"] = sorted(set(item["routes"]))
            item["match_scopes"] = sorted(set(item["match_scopes"]))
            item["markers"] = sorted(set(item["markers"]))
        classification, reason = classify_discovery(task, limited, now=self.now)
        return {
            "task_id": task["id"],
            "task_status": (task.get("extra") or {}).get("task_status", "open"),
            "classification": classification,
            "classification_reason": reason,
            "evidence": limited,
            "collector_counts": counts,
            "warnings": sorted(set(warnings)),
            "source_snapshot": {
                "status": "fresh" if self._fresh_snapshot else "unavailable_or_stale",
                "captured_at": self.snapshot.captured_at if self.snapshot else None,
                "max_age_hours": MAX_SOURCE_SNAPSHOT_AGE_HOURS,
            },
        }

    def _neighbors(self, task: dict) -> list[tuple[dict, str, str]]:
        rows = self.store.conn.execute(
            """SELECT n.*, e.type AS edge_type,
                      CASE WHEN e.from_id=? THEN 'outbound' ELSE 'inbound' END AS direction
                 FROM edges e JOIN nodes n
                   ON n.id=CASE WHEN e.from_id=? THEN e.to_id ELSE e.from_id END
                WHERE e.from_id=? OR e.to_id=?
                ORDER BY n.type, n.id, e.type LIMIT 250""",
            (task["id"], task["id"], task["id"], task["id"]),
        ).fetchall()
        result = []
        for row in rows:
            node = self.store._row_to_dict(row)
            result.append((node, row["edge_type"], row["direction"]))
        return result

    def _record_external(self, task, ref, origin, records, *, route, scope):
        row = self._external_row(ref)
        record = self._base_record(
            task, ref.locator, "external", "exact_reference", scope
        )
        self._merge_record(
            records,
            f"external:{ref.key}",
            record,
            route=route,
            source_type=ref.source,
            source_identifier=ref.identifier,
            source_state=self._source_state(ref, row),
            source_observed_at=(row or {}).get("observed_at")
            or (self.snapshot.captured_at if self.snapshot else None),
            source_url=(row or {}).get("url")
            or (ref.locator if ref.source == "github_pr" else None),
            scope_matches=(row or {}).get("scope_matches"),
            outcome_satisfied=(row or {}).get("outcome_satisfied"),
            scope_evidence=(row or {}).get("scope_evidence"),
            scope_task_id=(row or {}).get("scope_task_id"),
            scope_reviewed_by=(row or {}).get("scope_reviewed_by"),
            scope_reviewed_at=(row or {}).get("scope_reviewed_at"),
            origin_ref=_node_ref(self.store, origin["id"]) if origin else None,
            origin_title=(
                redact_text(str(origin.get("title") or "")[:240]) if origin else None
            ),
            excerpt=_excerpt(row or origin or {}),
        )

    def _source_state(self, ref, row):
        if row is None:
            return "not_observed"
        if not self._fresh_snapshot:
            return "stale_observation"
        if row.get("conflict"):
            return "conflicting_observation"
        captured = _parse_time(self.snapshot.captured_at) if self.snapshot else None
        observed = _parse_time(row.get("observed_at")) or captured
        if observed and captured and observed > captured:
            return "conflicting_observation"
        if observed and observed < self.now - timedelta(
            hours=MAX_SOURCE_SNAPSHOT_AGE_HOURS
        ):
            return "stale_observation"
        if ref.source == "linear":
            return str(row.get("status") or row.get("status_type") or "unknown")
        return (
            "merged"
            if row.get("merged_at")
            else str(row.get("state") or "unknown").casefold()
        )

    def _external_row(self, ref):
        if not self.snapshot or not self.snapshot.available:
            return None
        if ref.source == "linear":
            return self.snapshot.linear.get(ref.identifier.upper())
        return self.snapshot.github.get(ref.identifier.casefold())

    def _record_node(self, task, node, records, *, route, scope, relation=""):
        ref = _node_ref(self.store, node["id"])
        record = self._base_record(task, ref, "kindex_node", route, scope)
        extra = node.get("extra") or {}
        markers = [
            name
            for name, pattern in HISTORY_MARKERS.items()
            if pattern.search(f"{node.get('title') or ''}\n{node.get('content') or ''}")
        ]
        trust = node_trust_decision(self.store, node, at=self.now)
        self._merge_record(
            records,
            _node_key(self.store, node["id"]),
            record,
            route=route,
            source_type=str(node.get("type") or "unknown"),
            source_identifier=str(node["id"]),
            source_state=str(node.get("status") or "unknown"),
            source_observed_at=extra.get("observed_at"),
            source_recorded_at=node.get("updated_at") or node.get("created_at"),
            origin_ref=_node_ref(self.store, task["id"]),
            relation=relation,
            source_title=redact_text(str(node.get("title") or "")[:240]),
            scope_context=_scope_for_node(task, node, relation=relation),
            excerpt=_excerpt(node),
            markers=markers,
            referent_stale=bool(extra.get("referent_stale")),
            explicit_supersedes_task_id=extra.get("supersedes_task_id"),
            explicit_task_resolution=extra.get("task_resolution"),
            source_trust_status="trusted" if trust.eligible else trust.reason,
        )
        node_text = "\n".join(str(node.get(key) or "") for key in ("title", "content"))
        for external_ref in extract_external_refs(node_text):
            self._record_external(
                task,
                external_ref,
                node,
                records,
                route=(
                    "indexed_task_id_history_ref"
                    if route == "indexed_task_id_history"
                    else "indexed_history_ref"
                ),
                scope=scope,
            )

    def _base_record(self, task, source_ref, source_class, match_kind, scope):
        return {
            "task_id": task["id"],
            "source_ref": source_ref,
            "source_class": source_class,
            "match_kind": match_kind,
            "match_scopes": [scope],
            "routes": [],
            "markers": [],
            "collected_at": self.now.isoformat(timespec="seconds"),
        }

    def _merge_record(self, records, key, base, *, route, **fields):
        item = records.setdefault(key, dict(base))
        item["routes"].append(route)
        item["match_scopes"].extend(base.get("match_scopes", []))
        for name, value in fields.items():
            if name == "markers":
                item.setdefault(name, []).extend(value or [])
            elif value is not None and (
                name not in item or item[name] in (None, "", "unknown", "not_observed")
            ):
                item[name] = value
            elif (
                value is not None
                and name in {"source_state", "source_observed_at"}
                and item[name] != value
            ):
                item.setdefault("conflicts", []).append(
                    {"field": name, "existing": item[name], "observed": value}
                )

    def _search_history_and_subject(self, task, task_refs, neighbor_refs, records):
        queries: list[tuple[str, str, set[str]]] = []
        exact_refs = []
        for ref in [*task_refs, *(item[0] for item in neighbor_refs)]:
            if ref.key not in {value.key for value in exact_refs}:
                exact_refs.append(ref)
        queries.append(("task_id_history", task["id"], HISTORY_TYPES))
        for ref in exact_refs[:1]:
            queries.append(("history", ref.identifier, HISTORY_TYPES))
        task_text = f"{task.get('title') or ''} {task.get('content') or ''}"
        symbols = []
        for match in [*BACKTICK_RE.findall(task_text), *SYMBOL_RE.findall(task_text)]:
            term = match.strip().strip("`")
            if (
                len(term) >= 4
                and term.casefold() not in STOP_WORDS
                and term not in symbols
            ):
                symbols.append(term)
        if symbols and len(queries) < self.max_queries:
            queries.append(("subject_search", symbols[0], SUBJECT_TYPES))
        words = [
            word
            for word in WORD_RE.findall(task.get("title") or "")
            if word.casefold() not in STOP_WORDS
        ]
        if words and len(queries) < self.max_queries:
            queries.append(("subject_search", " ".join(words[:6]), SUBJECT_TYPES))
        queries = queries[: self.max_queries]
        counts = {
            "history_hits": 0,
            "subject_search_hits": 0,
            "external_subject_search_hits": 0,
            "history_queries": 0,
            "subject_search_queries": 0,
        }
        warnings = []
        graph_failed = False
        for collector_name, query, allowed_types in queries:
            if graph_failed:
                break
            try:
                hits = hybrid_search(
                    self.store,
                    query,
                    top_k=self.top_k,
                    expand_graph=False,
                    use_vectors=False,
                    include_archived=False,
                    node_filter=lambda node, types=allowed_types: (
                        node.get("type") in types and node.get("status") == "active"
                    ),
                )
            except Exception as exc:  # noqa: BLE001 - optional retrieval fails closed
                graph_failed = True
                warnings.append(f"{collector_name}_unavailable:{type(exc).__name__}")
                continue
            query_counter = (
                "history_queries"
                if collector_name in {"history", "task_id_history"}
                else "subject_search_queries"
            )
            counts[query_counter] += 1
            hit_counter = (
                "history_hits"
                if collector_name in {"history", "task_id_history"}
                else "subject_search_hits"
            )
            for node in hits:
                if node.get("id") == task["id"]:
                    continue
                counts[hit_counter] += 1
                if collector_name == "task_id_history":
                    haystack = "\n".join(
                        str(node.get(key) or "") for key in ("title", "content")
                    )
                    if task["id"].casefold() not in haystack.casefold():
                        continue
                    route = "indexed_task_id_history"
                elif collector_name == "history":
                    route = "indexed_session_or_coordination_search"
                else:
                    route = "bounded_subject_search"
                self._record_node(
                    task,
                    node,
                    records,
                    route=route,
                    scope=f"{collector_name}:{query[:80]}",
                )
                if collector_name == "subject_search":
                    counts["external_subject_search_hits"] += self._search_snapshot(
                        task, query, records
                    )
        return counts, warnings

    def _search_snapshot(self, task, query, records) -> int:
        """Search only the bounded local snapshot; never fetch network sources."""
        if not self._fresh_snapshot or not self.snapshot:
            return 0
        tokens = [
            token.casefold()
            for token in WORD_RE.findall(query)
            if token.casefold() not in STOP_WORDS
        ]
        if not tokens:
            return 0
        candidates = []
        for source, rows in (
            ("linear", self.snapshot.linear),
            ("github_pr", self.snapshot.github),
        ):
            for identifier, row in rows.items():
                text = " ".join(
                    str(row.get(key) or "") for key in ("title", "description", "body")
                ).casefold()
                matched = {
                    token
                    for token in tokens
                    if re.search(rf"(?<![\w]){re.escape(token)}(?![\w])", text)
                }
                required = 1 if len(tokens) == 1 else min(3, len(tokens))
                if len(matched) < required:
                    continue
                candidates.append(
                    (
                        len(matched),
                        source,
                        identifier,
                        row,
                    )
                )
        candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
        for _, source, identifier, row in candidates[: self.top_k]:
            ref = ExternalRef(source, identifier, row["url"])
            self._record_external(
                task,
                ref,
                None,
                records,
                route="bounded_external_subject_search",
                scope=f"snapshot_subject:{query[:80]}",
            )
        return min(len(candidates), self.top_k)


def classify_discovery(
    task: dict,
    evidence: list[dict],
    *,
    now: datetime | None = None,
) -> tuple[str, str]:
    """Use only explicit task-resolution receipts and task-specific evidence."""
    now = now or datetime.now(timezone.utc)
    extra = task.get("extra") or {}
    status = extra.get("task_status", "open")
    receipts = extra.get("backfill_resolutions", [])
    if isinstance(receipts, list):
        for receipt in receipts:
            if (
                not isinstance(receipt, dict)
                or receipt.get("kind") != "kindex-task-resolution-v1"
            ):
                continue
            if receipt.get("resolution") == "completed" and status == "done":
                return "verified_complete", "durable_task_resolution_receipt"
            if receipt.get("resolution") == "superseded" and status == "cancelled":
                return "verified_superseded", "durable_task_resolution_receipt"

    task_id = task.get("id")
    for item in evidence:
        state = str(item.get("source_state") or "").casefold()
        reviewed_at = _parse_time(item.get("scope_reviewed_at"))
        source_observed_at = _parse_time(item.get("source_observed_at"))
        exact_route = bool(
            set(item.get("routes", []))
            & {
                "task_text_exact_ref",
                "neighbor_exact_ref",
                "indexed_task_id_history_ref",
            }
        )
        if (
            item.get("source_class") == "external"
            and exact_route
            and state in {"done", "completed", "merged"}
            and item.get("scope_matches") is True
            and item.get("outcome_satisfied") is True
            and item.get("scope_task_id") == task_id
            and isinstance(item.get("scope_reviewed_by"), str)
            and item["scope_reviewed_by"].strip()
            and reviewed_at is not None
            and source_observed_at is not None
            and reviewed_at <= source_observed_at
            and source_observed_at
            >= now - timedelta(hours=MAX_SOURCE_SNAPSHOT_AGE_HOURS)
            and isinstance(item.get("scope_evidence"), str)
            and len(item["scope_evidence"].strip()) >= 20
        ):
            return "verified_complete", "exact_source_with_recorded_scope_evidence"
    for item in evidence:
        if item.get("source_type") != "decision" or item.get("referent_stale"):
            continue
        if item.get("source_trust_status") != "trusted":
            continue
        resolution = item.get("explicit_task_resolution")
        if isinstance(resolution, dict) and resolution.get("verified") is True:
            if (
                resolution.get("task_id") == task_id
                and resolution.get("resolution") == "superseded"
            ):
                return "verified_superseded", "explicit_verified_decision_target"
            if (
                resolution.get("task_id") == task_id
                and resolution.get("resolution") == "completed"
            ):
                return "verified_complete", "explicit_verified_decision_target"
        if item.get("explicit_supersedes_task_id") == task_id:
            return "verified_superseded", "explicit_verified_decision_target"

    strong = [
        item
        for item in evidence
        if item.get("source_class") == "external"
        and item.get("source_state")
        not in {
            None,
            "unknown",
            "not_observed",
            "stale_observation",
            "conflicting_observation",
        }
        and set(item.get("routes", []))
        & {
            "task_text_exact_ref",
            "neighbor_exact_ref",
            "indexed_task_id_history_ref",
        }
    ]
    if strong:
        # A terminal source establishes prior work, not the full outcome of an
        # umbrella/narrow task. Completion remains with the reviewed plan gate.
        return "acted_on_still_open", "exact_external_reference_without_scope_receipt"
    contextual = [
        item for item in evidence if item.get("source_class") == "kindex_node"
    ]
    if contextual:
        return "unknown", "related_history_requires_scope_review"
    return "unknown", "no_qualified_evidence"


def discover_tasks(
    store: Store,
    *,
    task_ids: list[str] | None = None,
    source_snapshot: SourceSnapshot | None = None,
    top_k: int = MAX_DISCOVERY_HITS_PER_QUERY,
    max_queries: int = MAX_DISCOVERY_QUERIES,
    include_inactive: bool = False,
) -> dict[str, Any]:
    """Run collectors for selected active tasks or an explicit frozen cohort."""
    all_tasks = {
        item["id"]: item for item in tasks.list_tasks(store, status="all", limit=None)
    }
    selected_ids = (
        task_ids
        if task_ids is not None
        else [
            task_id
            for task_id, item in all_tasks.items()
            if item.get("status") == "active"
            and (item.get("extra") or {}).get("task_status", "open")
            in {"open", "in_progress"}
        ]
    )
    if len(selected_ids) > MAX_DISCOVERY_TASKS:
        raise ValueError(f"discovery task limit is {MAX_DISCOVERY_TASKS}")
    missing = [task_id for task_id in selected_ids if task_id not in all_tasks]
    if missing:
        raise ValueError(f"unknown task IDs in discovery request: {len(missing)}")
    selected = []
    for task_id in selected_ids:
        task = all_tasks[task_id]
        if not include_inactive and (
            task.get("status") != "active"
            or (task.get("extra") or {}).get("task_status", "open")
            not in {"open", "in_progress"}
        ):
            continue
        selected.append(task)
    collector = EvidenceCollector(
        store, source_snapshot=source_snapshot, top_k=top_k, max_queries=max_queries
    )
    results = [collector.collect(task) for task in selected]
    return {
        "ok": True,
        "mode": "discovery",
        "read_only": True,
        "tasks_reviewed": len(results),
        "collector_limits": {
            "tasks": MAX_DISCOVERY_TASKS,
            "queries_per_task": max_queries,
            "hits_per_query": top_k,
            "evidence_per_task": MAX_EVIDENCE_PER_TASK,
            "vectors": False,
        },
        "classification_counts": {
            status: sum(item["classification"] == status for item in results)
            for status in (
                "verified_complete",
                "verified_superseded",
                "acted_on_still_open",
                "unknown",
            )
        },
        "results": results,
    }
