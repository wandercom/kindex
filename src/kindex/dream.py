"""Dream cycle — post-session knowledge consolidation.

Performs memory consolidation on the knowledge graph:
- Fuzzy deduplication (title similarity + content overlap)
- Suggestion auto-application
- Bounded, reviewable domain-link proposals

Three invocation modes:
- lightweight: dedup + suggestions only, <5s target
- full: all non-LLM consolidation
- deep: includes LLM-powered cluster summarisation (in dream_deep.py)

Designed to run from CLI (kin dream), cron (daemon.py), or
as a detached subprocess from the Claude Code Stop hook.
"""

from __future__ import annotations

import datetime
import difflib
import fcntl
import logging
import os
import sqlite3
import subprocess
from copy import copy
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .config import Config
    from .store import Store

from .schema import EDIT_POLICY, edit_class_for

from .privacy import protect_logger
from .privacy import redacting_print as print

logger = protect_logger(logging.getLogger(__name__))

# Node types that dream must never touch (CD008). Derived from the schema
# edit policy as the single source of truth: additive types (history matters
# — a merge rewrites content the edit policy forbids) plus managed types
# (task/session/coordination — subsystem-owned state lives in extra and a
# merge would destroy members/cursors/messages/locks).
PROTECTED_TYPES = (frozenset(EDIT_POLICY["additive"])
                   | frozenset(EDIT_POLICY["managed"]))

# Similarity thresholds (CD002)
DEFAULT_MERGE_THRESHOLD = 0.95
DEFAULT_SUGGEST_THRESHOLD = 0.85
DEFAULT_MAX_NEW_SUGGESTIONS = 100
DEFAULT_MAX_DOMAIN_LINK_SUGGESTIONS = 50
DOMAIN_SUGGESTION_SOURCE = "dream-cycle-domain"
# Fuzzy near-miss pairs staged by dedup: weaker links kept for review.
DEDUP_SUGGESTION_SOURCE = "dream-cycle"
CLUSTER_SUMMARY_SOURCE = "dream-deep-cluster-summary"

# Runaway-merge guards.
#
# Merging appends source content into the target, so a target can absorb
# without bound. On machine-generated content the similarity test is nearly
# always a false positive — minified symbols (`class Ha`, `class Za`), the same
# handler class defined in twenty files, a vendored LICENSE, generated Prisma
# schemas are all mutually similar by construction, and `content_overlap`
# compares only the first 500 chars, where generated files are identical.
# Unguarded, that produced a 35 MB "concept" node holding a merged pile of
# minified Astro build output, and five such nodes held 86% of the graph's
# content by bytes.
#
# Both caps are refusals, not truncations: an oversized or heavily-absorbed
# target is evidence the cluster is generated noise rather than a real
# duplicate, so the source stays its own node. Nothing is lost, and the graph
# stops growing. Refusals are counted in meta so the condition is visible to
# `kin doctor` instead of being silently tolerated.
MAX_MERGE_RESULT_CHARS = 100_000
MAX_MERGE_ABSORPTIONS = 25
MERGE_MARKER = "[Merged from:"
MERGE_REFUSAL_COUNTER = "dream.merge_refusals"

LAST_DREAM_STARTED_META = "last_dream_started"
LAST_DREAM_RUN_META = "last_dream_run"
LAST_DREAM_MODE_META = "last_dream_mode"
DEFAULT_DREAM_MIN_INTERVAL = 3600


# ── Locking ───────────────────────────────────────────────────────────


def _lock_path(config: Config) -> Path:
    return config.data_path / "dream.lock"


def _acquire_lock(config: Config) -> int | None:
    """Try to acquire exclusive dream lock. Returns fd or None if locked."""
    lock_file = _lock_path(config)
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(str(lock_file), os.O_CREAT | os.O_RDWR)
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return fd
    except OSError:
        return None


def _release_lock(fd: int, config: Config) -> None:
    """Release dream lock."""
    try:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)
    except OSError:
        pass


def _now() -> datetime.datetime:
    return datetime.datetime.now()


def _parse_timestamp(value: str | None) -> datetime.datetime | None:
    if not value:
        return None
    try:
        return datetime.datetime.fromisoformat(value)
    except ValueError:
        return None


def _dream_min_interval(config: Config) -> int:
    return max(
        0,
        int(getattr(config.reminders, "dream_min_interval", DEFAULT_DREAM_MIN_INTERVAL) or 0),
    )


def dream_due(
    store: Store,
    *,
    min_interval_seconds: int,
    now: datetime.datetime | None = None,
) -> dict:
    """Return whether scheduled dream work should run now.

    Uses the last start marker, not only the successful completion marker, so a
    killed or long-running detached dream cannot be immediately respawned by the
    next hook event.
    """
    if min_interval_seconds <= 0:
        return {"due": True}

    now = now or _now()
    last_value = (
        store.get_meta(LAST_DREAM_STARTED_META)
        or store.get_meta(LAST_DREAM_RUN_META)
    )
    last = _parse_timestamp(last_value)
    if last is None:
        return {"due": True}

    elapsed = (now - last).total_seconds()
    if elapsed >= min_interval_seconds:
        return {"due": True, "last_started": last_value, "elapsed_seconds": int(elapsed)}

    next_allowed = last + datetime.timedelta(seconds=min_interval_seconds)
    return {
        "due": False,
        "skipped": "recent",
        "last_started": last_value,
        "next_allowed": next_allowed.isoformat(timespec="seconds"),
        "remaining_seconds": int(min_interval_seconds - elapsed),
    }


def mark_dream_started(store: Store, mode: str, *, when: datetime.datetime | None = None) -> str:
    timestamp = (when or _now()).isoformat(timespec="seconds")
    store.set_meta(LAST_DREAM_STARTED_META, timestamp)
    store.set_meta(LAST_DREAM_MODE_META, mode)
    return timestamp


# ── Similarity ────────────────────────────────────────────────────────


def title_similarity(a: str, b: str) -> float:
    """Normalised title similarity using SequenceMatcher."""
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio()


def content_overlap(a: str, b: str) -> float:
    """Content similarity via SequenceMatcher on first 500 chars."""
    if not a or not b:
        return 0.0
    a_trunc = a[:500].lower()
    b_trunc = b[:500].lower()
    return difflib.SequenceMatcher(None, a_trunc, b_trunc).ratio()


def combined_similarity(node_a: dict, node_b: dict) -> float:
    """Weighted combination: 70% title, 30% content."""
    t_sim = title_similarity(node_a.get("title", ""), node_b.get("title", ""))
    c_sim = content_overlap(node_a.get("content", ""), node_b.get("content", ""))
    return 0.7 * t_sim + 0.3 * c_sim


# ── Core operations ──────────────────────────────────────────────────


def _merge_protected(node: dict) -> bool:
    # Summary identity comes from the cluster members. A matching title and
    # body can belong to an unrelated note or a completely different cluster.
    return (
        node.get("type") in PROTECTED_TYPES
        or node.get("prov_source") == CLUSTER_SUMMARY_SOURCE
    )


def _summary_title(store: Store, signature: str, title: str, *, shared: bool = False) -> str:
    """Choose a display label that doesn't shadow a title, alias or node ID."""
    if not shared and not store.peek_node(title) and not store.get_node_by_title(title):
        return title

    if signature:
        marker = f"{signature[:8]} · "
        # Reuse the signed label when a later note copies a numbered title.
        prefix, _, unprefixed = title.partition(" · ")
        if prefix.isdecimal() and unprefixed.startswith(marker):
            title = unprefixed
        if not title.startswith(marker):
            title = marker + title

    # Older summaries can have recorded members but no signature.
    candidate = title
    number = 2
    while store.peek_node(candidate) or store.get_node_by_title(candidate):
        candidate = f"{number} · {title}"
        number += 1
    return candidate


class _SummaryTransaction:
    """Run update_node inside the caller's transaction."""

    def __init__(self, connection: sqlite3.Connection):
        self.execute = connection.execute

    def commit(self) -> None:
        """The writer commits the summary and audit row together."""


def _qualify_in_transaction(store: Store, summary: dict, *, action: str = "update_node") -> bool:
    """Qualify a label without claiming the old title as an alias."""
    from .store import _trunc, active_lock

    if (active_lock(summary) is not None
            or edit_class_for("concept", store.config.edit_policy) != "editable"):
        return False
    nid = summary["id"]
    extra = summary["extra"]
    signature = extra.get("cluster_signature") if isinstance(extra, dict) else None
    candidate = _summary_title(
        store, signature if isinstance(signature, str) else "", summary["title"],
    )
    # As in coordination archival, let update_node share the writer's transaction.
    writer = copy(store)
    writer._conn = _SummaryTransaction(store.conn)
    writer.update_node(nid, title=candidate, _log_activity=False)
    store._log_in_transaction(
        store.conn, action, nid, candidate, "dream-cycle",
        {"fields": ["title"], "type": summary["type"],
         "diffs": {"title": {"old": _trunc(summary["title"]), "new": _trunc(candidate)}}},
    )
    _retire_title_suggestions(store, summary["title"])
    # Match edit_node's best-effort refresh. It commits with the new label.
    try:
        from .vectors import enqueue_embedding
        queued = enqueue_embedding(store, nid, commit=False)
    except Exception:
        queued = False
    if not queued:
        logger.warning("Could not queue embedding refresh for node %s", nid)
    return True


def _retire_title_suggestions(store: Store, title: str) -> None:
    """Retire suggestions that named a node by the title a summary gives up.

    Two nodes had the title, so the suggestion can mean either. Once one node
    keeps it, auto-apply would link that node. A stale pair can be raised again.
    """
    ids = [row["id"] for row in store.conn.execute(
        """SELECT id FROM suggestions
            WHERE status = 'pending' AND kind = 'bridge' AND identity_kind = 'title'
              AND lower(?) IN (lower(concept_a), lower(concept_b))""",
        (title,),
    ).fetchall()]
    if ids:
        store.conn.executemany(
            "UPDATE suggestions SET status = 'stale' WHERE id = ?", [(i,) for i in ids],
        )
        store._log_in_transaction(
            store.conn, "retire_suggestions", "", "", "dream-cycle",
            {"count": len(ids), "ids": ids[:50]},
        )


def _disambiguate_summary_titles(config: Config, store: Store) -> None:
    """Keep an independently written note addressable after a copied title."""
    if edit_class_for("concept", config.edit_policy) != "editable":
        return

    # Scan without a writer lock. Only actual collisions need a transaction.
    summaries = store.conn.execute(
        """SELECT id, title FROM nodes
            WHERE status = 'active' AND type = 'concept' AND prov_source = ?
              AND json_valid(extra) AND lower(title) IN (
                  SELECT lower(title) FROM nodes WHERE status = 'active'
                  GROUP BY lower(title) HAVING count(*) > 1
              ) ORDER BY id""",
        (CLUSTER_SUMMARY_SOURCE,),
    ).fetchall()
    for row in summaries:
        store.conn.execute("BEGIN IMMEDIATE")
        with store.conn:
            # Either party can have been renamed or retired since the scan.
            # Read the signature and lock from the same snapshot as the edit.
            summary = store.peek_node(row["id"])
            if (not summary or summary["status"] != "active" or summary["type"] != "concept"
                    or summary["prov_source"] != CLUSTER_SUMMARY_SOURCE
                    or summary["title"] != row["title"]):
                continue
            other = store.conn.execute(
                """SELECT 1 FROM nodes WHERE status = 'active' AND id != ?
                    AND lower(title) = lower(?) LIMIT 1""",
                (row["id"], row["title"]),
            ).fetchone()
            if other:
                _qualify_in_transaction(store, summary, action="edit_node")


def find_duplicates(
    store: Store,
    merge_threshold: float = DEFAULT_MERGE_THRESHOLD,
    suggest_threshold: float = DEFAULT_SUGGEST_THRESHOLD,
) -> dict:
    """Find near-duplicate node pairs.

    Returns {"merge": [(a, b, score)], "suggest": [(a, b, score)]}.
    """
    nodes = store.all_nodes(status="active", limit=5000)
    nodes = [n for n in nodes if not _merge_protected(n)]

    merge_pairs: list[tuple[str, str, float]] = []
    suggest_pairs: list[tuple[str, str, float]] = []
    seen: set[tuple[str, str]] = set()
    min_title_for_suggest = max(0.0, (suggest_threshold - 0.3) / 0.7)

    # Group by first 4 chars of lowercase title for O(n*k) instead of O(n^2)
    # Cap bucket size at 50 to bound worst-case pairwise comparisons
    buckets: dict[str, list[dict]] = {}
    for n in nodes:
        title = (n.get("title") or "").lower()
        if len(title) < 4:
            continue
        key = title[:4]
        bucket = buckets.setdefault(key, [])
        if len(bucket) < 50:
            bucket.append(n)

    for bucket_nodes in buckets.values():
        if len(bucket_nodes) < 2:
            continue
        for i, a in enumerate(bucket_nodes):
            for b in bucket_nodes[i + 1:]:
                pair_key = tuple(sorted([a["id"], b["id"]]))
                if pair_key in seen:
                    continue
                seen.add(pair_key)

                t_sim = title_similarity(a.get("title", ""), b.get("title", ""))
                if t_sim < min_title_for_suggest:
                    continue
                c_sim = content_overlap(a.get("content", ""), b.get("content", ""))
                score = 0.7 * t_sim + 0.3 * c_sim
                if score >= merge_threshold:
                    merge_pairs.append((a["id"], b["id"], score))
                elif score >= suggest_threshold:
                    suggest_pairs.append((a["id"], b["id"], score))

    return {"merge": merge_pairs, "suggest": suggest_pairs}


def merge_refusal(source: dict, target: dict) -> str | None:
    """Why merging `source` into `target` would be refused, or None."""
    source_content = source.get("content", "") or ""
    target_content = target.get("content", "") or ""
    absorptions = target_content.count(MERGE_MARKER)
    would_be = len(target_content) + len(source_content)
    if absorptions >= MAX_MERGE_ABSORPTIONS:
        return (f"target has already absorbed {absorptions} merges "
                f"(cap {MAX_MERGE_ABSORPTIONS})")
    if would_be > MAX_MERGE_RESULT_CHARS:
        return (f"merged content would be {would_be} chars "
                f"(cap {MAX_MERGE_RESULT_CHARS})")
    return None


_REFUSED_PAIRS_META = "dream.refused_merge_pairs"


def _note_refused_pair(store: Store, source_id: str, target_id: str, refusal: str) -> None:
    """Count a refused pair once. The same pair is found on every cycle; it
    inflated the doctor counter each time."""
    import json

    key = f"{source_id}->{target_id}"
    try:
        seen = json.loads(store.get_meta(_REFUSED_PAIRS_META) or "[]")
    except (TypeError, ValueError):
        seen = []
    if key in seen:
        return
    seen = (seen + [key])[-500:]
    try:
        store.set_meta(_REFUSED_PAIRS_META, json.dumps(seen))
        store.bump_meta_counter(MERGE_REFUSAL_COUNTER)
    except Exception:
        pass
    logger.warning("dream merge refused: %s -> %s: %s", source_id, target_id, refusal)


def merge_nodes(store: Store, source_id: str, target_id: str) -> bool:
    """Merge source into target: move edges, merge content, archive source.

    Returns True if merge succeeded.
    """
    source = store.get_node(source_id)
    target = store.get_node(target_id)
    if not source or not target or source["id"] == target["id"]:
        return False
    # Recheck both endpoints even when a caller bypasses find_duplicates.
    if _merge_protected(source) or _merge_protected(target):
        return False

    # Runaway guards, checked BEFORE any mutation so a refusal leaves both
    # nodes exactly as they were. This is the single choke point every merge
    # path goes through, so the caps hold no matter which caller asked.
    source_content = source.get("content", "") or ""
    target_content = target.get("content", "") or ""
    refusal = merge_refusal(source, target)
    if refusal:
        try:
            store.bump_meta_counter(MERGE_REFUSAL_COUNTER)
        except Exception:
            pass
        logger.warning(
            "dream merge refused: %s -> %s: %s. Repeated refusals usually mean "
            "generated or minified content was ingested and is being matched "
            "against itself.",
            source_id, target_id, refusal,
        )
        return False

    # Move edges from source to target
    for edge in store.edges_from(source_id, semantic_only=True):
        if edge["to_id"] != target_id:
            store.add_edge(
                target_id, edge["to_id"],
                edge_type=edge.get("type", "relates_to"),
                weight=edge.get("weight", 0.3),
                provenance="dream-cycle merge",
            )
    for edge in store.edges_to(source_id, semantic_only=True):
        if edge["from_id"] != target_id:
            store.add_edge(
                edge["from_id"], target_id,
                edge_type=edge.get("type", "relates_to"),
                weight=edge.get("weight", 0.3),
                provenance="dream-cycle merge",
            )

    # Merge content if source has unique content
    if source_content and source_content not in target_content:
        merged = f"{target_content}\n\n[Merged from: {source['title']}]\n{source_content}"
        store.update_node(target_id, content=merged)

    # Boost target weight
    sw = source.get("weight", 0.5) or 0.5
    tw = target.get("weight", 0.5) or 0.5
    store.update_node(target_id, weight=min(1.0, max(tw, sw)))

    # Archive source (CD001: never delete, only archive). Preserve the
    # existing extra (locks, claims, expiry, ...) — only annotate the merge.
    merged_extra = dict(source.get("extra") or {})
    merged_extra.update({"merged_into": target_id, "merged_by": "dream-cycle"})
    store.update_node(
        source_id, status="archived", weight=0.01,
        extra=merged_extra,
    )
    return True


def auto_apply_suggestions(store: Store) -> int:
    """Apply pending suggestions where nodes clearly relate.

    Returns count of suggestions applied.
    """
    suggestions = store.pending_suggestions(limit=100)
    applied = 0
    unresolved: list[str] = []

    for s in suggestions:
        # Domain co-membership is a weak, derived signal, and a dedup
        # near-miss is a pair that fell short of merging. Dream stages both
        # for review; auto-apply must not turn them into edges (every
        # near-miss cleared the 0.7 title bar, so all were applied in the run
        # that staged them).
        if s.get("source") in (DOMAIN_SUGGESTION_SOURCE, DEDUP_SUGGESTION_SOURCE):
            continue
        concept_a = s.get("concept_a", "")
        concept_b = s.get("concept_b", "")

        # Resolve to actual nodes
        identity_kind = s.get("identity_kind", "title")
        try:
            node_a = store.resolve_suggestion_node(concept_a, identity_kind)
            node_b = store.resolve_suggestion_node(concept_b, identity_kind)
        except ValueError as exc:
            unresolved.append(f"suggestion {s['id']}: {exc}")
            continue

        if not node_a or not node_b:
            missing = []
            if not node_a:
                missing.append(concept_a)
            if not node_b:
                missing.append(concept_b)
            unresolved.append(
                f"suggestion {s['id']} endpoint(s) no longer resolve under "
                f"{identity_kind} identity: {', '.join(missing)}"
            )
            continue
        if node_a.get("status") != "active" or node_b.get("status") != "active":
            continue

        # Check title similarity for auto-apply confidence
        sim = title_similarity(
            node_a.get("title", ""), node_b.get("title", ""),
        )
        if sim < 0.7:
            continue

        # Check edge doesn't already exist
        existing_out = {
            e["to_id"]
            for e in store.edges_from(node_a["id"], semantic_only=True)
        }
        existing_in = {
            e["from_id"]
            for e in store.edges_to(node_a["id"], semantic_only=True)
        }
        if node_b["id"] in existing_out or node_b["id"] in existing_in:
            store.update_suggestion(s["id"], "accepted")
            applied += 1
            continue

        store.add_edge(
            node_a["id"], node_b["id"],
            edge_type="relates_to",
            weight=0.4,
            provenance="dream-cycle auto-apply",
        )
        store.update_suggestion(s["id"], "accepted")
        applied += 1

    # These stay pending and fail again on every cycle, so report them once a run.
    if unresolved:
        logger.warning("%d suggestions were not auto-applied; first: %s",
                       len(unresolved), unresolved[0])
    return applied


def propose_domain_links(
    store: Store,
    *,
    limit: int = DEFAULT_MAX_DOMAIN_LINK_SUGGESTIONS,
) -> tuple[list[dict], bool]:
    """Return bounded, sparse domain-link proposals without mutating topology.

    Each domain contributes a star around its highest-weight member instead of
    all pairwise combinations. The returned boolean says whether another valid
    proposal existed beyond ``limit``.
    """
    import json

    limit = max(0, int(limit))
    # Use an identity-ordered bounded population. Relevance weights decay, so
    # taking the top weighted rows would churn both representatives and
    # candidate membership even when graph content had not changed.
    rows = store.conn.execute(
        "SELECT * FROM nodes WHERE status = 'active' ORDER BY id ASC LIMIT 2000"
    ).fetchall()
    nodes = [store._row_to_dict(row) for row in rows]
    domain_index: dict[str, dict[str, dict]] = {}
    for n in nodes:
        if n.get("type", "concept") in PROTECTED_TYPES:
            continue
        domains = n.get("domains") or []
        if isinstance(domains, str):
            try:
                domains = json.loads(domains)
            except (json.JSONDecodeError, TypeError):
                domains = []
        for d in domains:
            if isinstance(d, str) and d:
                domain_index.setdefault(d, {})[n["id"]] = n

    proposals: list[dict] = []
    seen_pairs: set[tuple[str, str]] = set()
    neighbor_cache: dict[str, set[str]] = {}

    def semantic_neighbors(node_id: str) -> set[str]:
        if node_id not in neighbor_cache:
            outgoing = {
                edge["to_id"]
                for edge in store.edges_from(node_id, semantic_only=True)
            }
            incoming = {
                edge["from_id"]
                for edge in store.edges_to(node_id, semantic_only=True)
            }
            neighbor_cache[node_id] = outgoing | incoming
        return neighbor_cache[node_id]

    ranked_domains: list[tuple[str, list[dict]]] = []
    for domain, members_by_id in sorted(domain_index.items()):
        if len(members_by_id) < 2:
            continue
        # IDs are the only immutable node identity. Weight decays and titles
        # can be edited, so either would make a rejected star reappear around
        # a different representative on a later Dream cycle.
        members = sorted(members_by_id.values(), key=lambda node: node["id"])
        ranked_domains.append((domain, members))
    # Round-robin across domains so one broad tag cannot consume the entire
    # graph-wide review budget before narrower domains receive one proposal.
    domain_round = [(domain, members, 1) for domain, members in ranked_domains]
    while domain_round:
        next_round: list[tuple[str, list[dict], int]] = []
        for domain, members, spoke_index in domain_round:
            if spoke_index + 1 < len(members):
                next_round.append((domain, members, spoke_index + 1))
            representative = members[0]
            member = members[spoke_index]
            pair = tuple(sorted((representative["id"], member["id"])))
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            if member["id"] in semantic_neighbors(representative["id"]):
                continue
            if store.suggestion_exists(
                representative["id"], member["id"], status=None
            ):
                continue
            if len(proposals) >= limit:
                return proposals, True
            proposals.append(
                {
                    "from_id": representative["id"],
                    "from_title": representative.get("title", ""),
                    "to_id": member["id"],
                    "to_title": member.get("title", ""),
                    "domain": domain,
                }
            )
        domain_round = next_round

    return proposals, False


# ── Dream cycles ─────────────────────────────────────────────────────


def dream_lightweight(
    config: Config,
    store: Store,
    *,
    verbose: bool = False,
    dry_run: bool = False,
) -> dict:
    """Fast dream: dedup detection + suggestion auto-apply.

    Target: <5s for graphs under 5000 nodes (CD009).
    No LLM calls (CD003).
    """
    results: dict = {}

    if not dry_run:
        _disambiguate_summary_titles(config, store)

    # Fuzzy dedup
    dupes = find_duplicates(store)

    # Auto-merge high-confidence pairs. Reviewed stopgap (PRD lineage
    # item 2): snapshot the DB before any automated destructive merge so a
    # false merge is recoverable. Fail-closed: if the snapshot cannot be
    # taken, the merges are skipped — housekeeping never proceeds
    # unprotected.
    merged = 0
    merges_skipped_unprotected = 0
    # A pair the guards would refuse is set aside before the snapshot: a
    # whole-database copy and integrity check only to learn that no merge
    # could happen ran on every cycle.
    merge_pairs = []
    merges_refused = 0
    for source_id, target_id, score in dupes["merge"]:
        source, target = store.get_node(source_id), store.get_node(target_id)
        refusal = merge_refusal(source, target) if source and target else None
        if refusal and not dry_run:
            _note_refused_pair(store, source_id, target_id, refusal)
            merges_refused += 1
            continue
        merge_pairs.append((source_id, target_id, score))
    results["merges_refused"] = merges_refused
    snapshot_ok = True
    if merge_pairs and not dry_run:
        try:
            from .snapshots import snapshot_db
            snapshot_db(store, "dream-merge")
        except Exception as exc:
            snapshot_ok = False
            merges_skipped_unprotected = len(merge_pairs)
            logger.warning(
                "pre-merge snapshot failed (%s); skipping %d auto-merge(s)",
                exc, len(merge_pairs),
            )
    for source_id, target_id, score in merge_pairs:
        if dry_run:
            logger.info("Would merge %s -> %s (score=%.3f)", source_id, target_id, score)
            merged += 1
            continue
        if not snapshot_ok:
            continue
        if merge_nodes(store, source_id, target_id):
            merged += 1
            if verbose:
                print(f"  Merged: {source_id} -> {target_id} (score={score:.3f})")

    # Create suggestions for near-misses. This path runs from hooks, so keep
    # writes bounded even if the graph has a large duplicate backlog.
    max_new_suggestions = max(
        0,
        int(
            getattr(
                config.reminders,
                "dream_max_new_suggestions",
                DEFAULT_MAX_NEW_SUGGESTIONS,
            )
            or 0
        ),
    )
    suggested = 0
    existing_suggestions = 0
    suggestion_candidates = len(dupes["suggest"])
    suggestion_capped = False
    for a_id, b_id, score in dupes["suggest"]:
        if dry_run:
            suggested += 1
            continue
        if suggested >= max_new_suggestions:
            suggestion_capped = True
            break
        if store.suggestion_exists(a_id, b_id, status=None):
            existing_suggestions += 1
            continue
        store.add_suggestion(
            concept_a=a_id, concept_b=b_id,
            reason=f"Fuzzy match (score={score:.3f})",
            source=DEDUP_SUGGESTION_SOURCE,
            identity_kind="node_id",
        )
        suggested += 1

    # A suggestion whose endpoint has left the graph can never apply; retire
    # it before auto-apply, which would otherwise warn about it every run.
    retired = store.retire_departed_suggestions(dry_run=dry_run)

    # Auto-apply pending suggestions
    applied = 0
    if not dry_run:
        applied = auto_apply_suggestions(store)

    results["merged"] = merged
    results["merges_skipped_unprotected"] = merges_skipped_unprotected
    results["suggested"] = suggested
    results["suggestion_candidates"] = suggestion_candidates
    results["suggestion_existing"] = existing_suggestions
    results["suggestion_cap"] = max_new_suggestions
    results["suggestion_capped"] = suggestion_capped
    results["suggestions_applied"] = applied
    results["suggestions_retired"] = retired

    return results


def dream_full(
    config: Config,
    store: Store,
    *,
    verbose: bool = False,
    dry_run: bool = False,
) -> dict:
    """Full dream cycle: lightweight work plus domain-link suggestions.

    No LLM calls.
    """
    results = dream_lightweight(config, store, verbose=verbose, dry_run=dry_run)

    limit = max(
        0,
        int(
            getattr(
                config.reminders,
                "dream_max_domain_link_suggestions",
                DEFAULT_MAX_DOMAIN_LINK_SUGGESTIONS,
            )
            or 0
        ),
    )
    pending = store.conn.execute(
        """SELECT COUNT(*) FROM suggestions
             WHERE status = 'pending' AND kind = 'bridge' AND source = ?""",
        (DOMAIN_SUGGESTION_SOURCE,),
    ).fetchone()[0]
    available = max(0, limit - pending)
    proposals, capped = propose_domain_links(store, limit=available)
    created = 0
    if not dry_run:
        for proposal in proposals:
            store.add_suggestion(
                proposal["from_id"],
                proposal["to_id"],
                reason=f"Shared domain: {proposal['domain']}",
                source=DOMAIN_SUGGESTION_SOURCE,
                identity_kind="node_id",
            )
            created += 1
    results["domain_link_proposals"] = proposals
    results["domain_link_proposal_limit"] = limit
    results["domain_link_proposals_capped"] = capped
    results["domain_link_suggestions_created"] = created
    results["domain_link_suggestions_pending"] = pending + created

    return results


# ── Entry points ─────────────────────────────────────────────────────


def dream_cycle(
    config: Config,
    store: Store,
    *,
    mode: str = "full",
    verbose: bool = False,
    dry_run: bool = False,
) -> dict:
    """Run a dream cycle with file locking.

    Args:
        mode: 'lightweight', 'full', or 'deep'.
        verbose: Print progress.
        dry_run: Report without making changes.

    Returns dict of results, or {"skipped": "locked"} if another cycle is running.
    """
    fd = _acquire_lock(config)
    if fd is None:
        if verbose:
            print("Dream cycle already running (locked). Skipping.")
        return {"skipped": "locked"}

    try:
        if dry_run:
            started = _now().isoformat(timespec="seconds")
        else:
            started = mark_dream_started(store, mode)

        if mode == "lightweight":
            results = dream_lightweight(config, store, verbose=verbose, dry_run=dry_run)
        elif mode == "deep":
            from .dream_deep import dream_deep
            results = dream_deep(config, store, verbose=verbose, dry_run=dry_run)
        else:
            results = dream_full(config, store, verbose=verbose, dry_run=dry_run)

        results["mode"] = mode
        results["started_at"] = started
        results["timestamp"] = _now().isoformat(timespec="seconds")

        # Store last dream marker
        if not dry_run:
            store.set_meta(LAST_DREAM_RUN_META, results["timestamp"])
            store.set_meta(LAST_DREAM_MODE_META, mode)

        return results
    finally:
        _release_lock(fd, config)


def detach_dream(config: Config, mode: str = "lightweight", *, force: bool = False) -> dict:
    """Spawn a detached dream subprocess if the scheduled cadence allows it.

    Uses start_new_session=True so the child survives parent exit (CD005).
    """
    from .store import Store
    from .setup import _find_kin_path, _kin_command_parts

    min_interval = _dream_min_interval(config)
    fd = _acquire_lock(config)
    if fd is None:
        return {"detached": False, "skipped": "locked", "mode": mode}

    store = Store(config)
    try:
        decision = dream_due(store, min_interval_seconds=min_interval)
        if not force and not decision.get("due", False):
            return {
                "detached": False,
                "mode": mode,
                "min_interval_seconds": min_interval,
                **decision,
            }
        started = mark_dream_started(store, mode)
    finally:
        store.close()
        _release_lock(fd, config)

    from .logstamp import ENV_VAR

    log_dir = config.data_path / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "dream.log"

    # The child resolves its own config: name the graph this call selected, or
    # one chosen by flag would leave the child merging notes in the default.
    graph = ["--profile", config.active_profile] if config.active_profile else []
    if not graph or not config._stamp_on_open:  # no profile, or --data-dir over it
        graph += ["--data-dir", str(config.data_path)]
    cmd = [*_kin_command_parts(_find_kin_path()), "dream", f"--{mode}", *graph]

    with open(log_file, "a", encoding="utf-8") as log_fd:
        proc = subprocess.Popen(
            cmd,
            start_new_session=True,
            stdout=log_fd,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            env={**os.environ, ENV_VAR: "1"},
        )

    return {
        "detached": True,
        "pid": proc.pid,
        "mode": mode,
        "started_at": started,
        "min_interval_seconds": min_interval,
    }
