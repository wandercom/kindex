"""Deep dream — LLM-powered cluster consolidation.

Separated from dream.py to structurally enforce CD003:
lightweight/detach mode cannot accidentally invoke LLM calls
because the import boundary prevents it.

Only invoked when user explicitly passes --deep flag.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import subprocess
from copy import copy
from typing import TYPE_CHECKING, AbstractSet

if TYPE_CHECKING:
    from .config import Config
    from .store import Store

from .dream import (
    CLUSTER_SUMMARY_SOURCE,
    DEFAULT_MERGE_THRESHOLD,
    PROTECTED_TYPES,
    _summary_title,
    combined_similarity,
    dream_full,
)

from .privacy import protect_logger, redact_text
from .privacy import redacting_print as print
from .schema import edit_class_for
from .store import active_lock

logger = protect_logger(logging.getLogger(__name__))

DEFAULT_CLUSTER_OVERLAP_THRESHOLD = 0.6
CLUSTER_LINK_PROVENANCE = "dream-cycle cluster summary"


class _SummaryTransaction:
    """Run update_node inside the caller's transaction."""

    def __init__(self, connection: sqlite3.Connection):
        self.execute = connection.execute

    def commit(self) -> None:
        """The writer commits the summary and audit row together."""


def _qualify_in_transaction(store: Store, summary: dict) -> None:
    """Qualify a generated label without claiming the shared title as an alias."""
    if (active_lock(summary) is not None
            or edit_class_for("concept", store.config.edit_policy) != "editable"):
        return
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
        store.conn, "update_node", nid, candidate, "dream-cycle",
        {"fields": ["title"], "diffs": {"title": {"old": summary["title"], "new": candidate}}},
    )


def _qualify_previous_summary(store: Store, node_id: str, title: str) -> None:
    """Recheck a previous result under the write lock after another LLM call."""
    store.conn.execute("BEGIN IMMEDIATE")
    with store.conn:
        node = store.peek_node(node_id)
        if (node and node["status"] == "active" and node["type"] == "concept"
                and node["prov_source"] == CLUSTER_SUMMARY_SOURCE and node["title"] == title):
            _qualify_in_transaction(store, node)


def _reserve_summary_titles(store: Store) -> None:
    """Keep labels unambiguous immediately for writes on this connection.

    Every Dream cycle protects summaries independently of these local triggers.
    """
    # Replacing a SQLite function is forbidden while a cursor is active.
    # The triggers and the function share the lifetime of this connection.
    if store.conn.execute(
        "SELECT 1 FROM sqlite_temp_master WHERE type = 'trigger' AND name = 'kindex_summary_insert'"
    ).fetchone():
        return

    def disambiguate(title: str, content: str, node_type: str) -> None:
        # Look up current labels, including summaries created on later runs.
        # Use the same initial candidate buckets as find_duplicates.
        candidates = [
            store._row_to_dict(row) for row in store.conn.execute(
                """SELECT * FROM nodes
                    WHERE status = 'active' AND type = 'concept' AND prov_source = ?
                      AND lower(substr(title, 1, 4)) = lower(substr(?, 1, 4))""",
                (CLUSTER_SUMMARY_SOURCE, title),
            )
        ]
        incoming = title.lower()
        exact = [n for n in candidates if n["title"].lower() == incoming]
        if exact:
            for summary in exact:
                _qualify_in_transaction(store, summary)
            return

        # Only consider punctuation variants of an unedited, copied label.
        # A rename keeps the previous title in aka. Never move a chosen label
        # or treat a protected node as a fuzzy duplicate.
        if node_type in PROTECTED_TYPES:
            return
        note = {"title": title, "content": content}
        label = incoming.rstrip(".!?")
        for summary in candidates:
            if summary["aka"] or summary["title"].lower().rstrip(".!?") != label:
                continue
            score = max(combined_similarity(summary, note), combined_similarity(note, summary))
            if score >= DEFAULT_MERGE_THRESHOLD:
                _qualify_in_transaction(store, summary)

    store.conn.create_function("kindex_disambiguate_summary", 3, disambiguate)
    for event, operation in (("insert", "INSERT"), ("edit", "UPDATE OF title, content, status")):
        store.conn.execute(f"""
            CREATE TEMP TRIGGER IF NOT EXISTS kindex_summary_{event}
            AFTER {operation} ON main.nodes
            WHEN NEW.status = 'active' AND NEW.prov_source != '{CLUSTER_SUMMARY_SOURCE}'
            BEGIN
                SELECT kindex_disambiguate_summary(NEW.title, NEW.content, NEW.type);
            END
        """)


def _context_links(store: Store, summary_id: str) -> dict[str, str]:
    """Keep every existing link for repair, including manually attributed ones."""
    return {
        edge["to_id"]: edge["provenance"] for edge in store.edges_from(summary_id)
        if edge["type"] == "context_of"
    }


def _transferred_members(store: Store, summary_id: str) -> frozenset[str]:
    """Recover membership from Dream's own links when a transfer omitted extra."""
    links = _context_links(store, summary_id)
    generated = frozenset(
        nid for nid, provenance in links.items() if provenance == CLUSTER_LINK_PROVENANCE
    )
    # Public exports clear provenance and legacy imports default it to
    # "import". A separately attributed context link is not a member.
    return generated or frozenset(
        nid for nid, provenance in links.items() if not provenance or provenance == "import"
    )


def _link_members(store: Store, summary_id: str, members: AbstractSet[str]) -> None:
    """Resume an interrupted series of individually committed edge writes."""
    for member_id in sorted(members - _context_links(store, summary_id).keys()):
        store.add_edge(
            summary_id, member_id,
            edge_type="context_of",
            weight=0.5,
            provenance=CLUSTER_LINK_PROVENANCE,
        )


def dream_deep(
    config: Config,
    store: Store,
    *,
    verbose: bool = False,
    dry_run: bool = False,
    timeout: int = 300,
) -> dict:
    """Deep dream: full cycle + LLM-powered cluster consolidation.

    Uses claude -p for semantic analysis. Only invoked via --deep flag.
    """
    results = dream_full(config, store, verbose=verbose, dry_run=dry_run)

    # Find dense clusters for summarisation
    clusters = _find_clusters(store, min_size=4, max_hops=2)
    summaries_created = 0
    summaries_by_members: dict[frozenset[str], str] = {}
    signatures_without_members: set[str] = set()
    linked_only: set[frozenset[str]] = set()
    summaries = store.conn.execute(
        """SELECT id, extra FROM nodes
             WHERE status = 'active' AND prov_source = ? AND json_valid(extra)""",
        (CLUSTER_SUMMARY_SOURCE,),
    ).fetchall()
    for row in summaries:
        extra = json.loads(row["extra"] or "{}")
        if not isinstance(extra, dict):
            continue
        signature = extra.get("cluster_signature")
        if not isinstance(signature, str):
            signature = ""
        members = extra.get("cluster_members")
        if isinstance(members, list) and members and all(isinstance(m, str) for m in members):
            summaries_by_members[frozenset(members)] = row["id"]
        elif signature:
            # Preserve signature-only suppression, but never infer missing
            # edges from a digest without a recorded set of members.
            signatures_without_members.add(signature)
        else:
            # A filtered export may show only a subset. Require an exact match
            # and never use inferred membership to reconstruct missing links.
            linked_only.add(_transferred_members(store, row["id"]))

    attempts = 0
    # A label maps to the first unqualified result, or None once qualified.
    generated_titles: dict[str, tuple[str, str] | None] = {}
    for cluster in clusters:
        # Failed calls cost too: attempts are bounded, not just successes.
        if summaries_created >= MAX_SUMMARIES or attempts >= MAX_SUMMARY_ATTEMPTS:
            break
        member_ids = frozenset(node["id"] for node in cluster)
        if member_ids in summaries_by_members:
            if not dry_run:
                _link_members(store, summaries_by_members[member_ids], member_ids)
            continue
        if member_ids in linked_only:
            continue
        signature = _cluster_signature(cluster)
        if signature in signatures_without_members or any(
            _clusters_overlap(member_ids, existing)
            for existing in summaries_by_members
        ):
            continue
        if dry_run:
            logger.info("Would summarise cluster: %s", [n["title"] for n in cluster])
            summaries_created += 1
            continue

        attempts += 1
        summary = _llm_summarise_cluster(cluster, timeout=timeout)
        if not summary:
            continue

        # Commit each result and its links before the next interruptible call.
        # If a later cluster shares the label, qualify the first one then.
        label = summary["title"].lower()
        title = _summary_title(store, signature, summary["title"], shared=label in generated_titles)
        nid = store.add_node(
            title=title,
            content=summary["content"],
            node_type="concept",
            prov_activity="dream-cycle",
            prov_source=CLUSTER_SUMMARY_SOURCE,
            prov_why="Deep Dream grouped these connected members by shared domain.",
            weight=max(n.get("weight", 0.5) for n in cluster),
            extra={
                "cluster_signature": signature,
                "cluster_members": sorted(member_ids),
            },
        )
        _link_members(store, nid, member_ids)
        summaries_by_members[member_ids] = nid
        summaries_created += 1
        previous = generated_titles.get(label)
        if previous is not None:
            _qualify_previous_summary(store, *previous)
        generated_titles[label] = (nid, title) if title == summary["title"] else None
        if verbose:
            print(f"  Cluster summary: {title} ({len(member_ids)} members)")

    if not dry_run and (summaries or summaries_created):
        _reserve_summary_titles(store)
    results["cluster_summaries"] = summaries_created
    return results


def _find_clusters(
    store: Store, min_size: int = 4, max_hops: int = 2,
) -> list[list[dict]]:
    """Find dense clusters of related nodes sharing domains."""
    nodes = store.all_nodes(status="active", limit=2000)
    nodes = [
        node
        for node in nodes
        if node.get("type", "concept") not in PROTECTED_TYPES
        and node.get("prov_source") != CLUSTER_SUMMARY_SOURCE
    ]

    # Build adjacency from edges
    adj: dict[str, set[str]] = {}
    for n in nodes:
        nid = n["id"]
        adj.setdefault(nid, set())
        for e in store.edges_from(nid, semantic_only=True):
            adj[nid].add(e["to_id"])
            adj.setdefault(e["to_id"], set()).add(nid)

    node_map = {n["id"]: n for n in nodes}
    visited_clusters: set[frozenset[str]] = set()
    clusters: list[list[dict]] = []

    for seed in nodes:
        sid = seed["id"]
        if sid not in adj:
            continue

        # BFS to max_hops
        seen = {sid}
        frontier = {sid}
        for _hop in range(max_hops):
            next_frontier: set[str] = set()
            for nid in frontier:
                for neighbor in adj.get(nid, set()):
                    if neighbor not in seen and neighbor in node_map:
                        seen.add(neighbor)
                        next_frontier.add(neighbor)
            frontier = next_frontier

        if len(seen) < min_size:
            continue

        # Check domain overlap with seed
        seed_domains = _parse_domains(seed)
        if not seed_domains:
            continue

        # Filter to members sharing at least one domain
        cluster_ids = set()
        for nid in seen:
            n = node_map.get(nid)
            if not n:
                continue
            if _parse_domains(n) & seed_domains:
                cluster_ids.add(nid)

        if len(cluster_ids) < min_size:
            continue

        key = frozenset(cluster_ids)
        if key in visited_clusters:
            continue
        visited_clusters.add(key)

        clusters.append([node_map[nid] for nid in sorted(cluster_ids)])

    return _dedupe_overlapping_clusters(clusters)[:10]


def _dedupe_overlapping_clusters(
    clusters: list[list[dict]],
    threshold: float = DEFAULT_CLUSTER_OVERLAP_THRESHOLD,
) -> list[list[dict]]:
    """Keep deterministic clusters while suppressing subsets and high overlap."""
    ordered = sorted(
        (
            sorted(cluster, key=lambda node: node["id"])
            for cluster in clusters
        ),
        key=lambda cluster: (
            -len(cluster),
            tuple(node["id"] for node in cluster),
        ),
    )
    kept: list[list[dict]] = []
    kept_ids: list[set[str]] = []
    for cluster in ordered:
        ids = {node["id"] for node in cluster}
        if not ids:
            continue
        overlaps = False
        for existing in kept_ids:
            if _clusters_overlap(ids, existing, threshold):
                overlaps = True
                break
        if not overlaps:
            kept.append(cluster)
            kept_ids.append(ids)
    return kept


def _clusters_overlap(
    left: AbstractSet[str],
    right: AbstractSet[str],
    threshold: float = DEFAULT_CLUSTER_OVERLAP_THRESHOLD,
) -> bool:
    """Return whether two non-empty member sets describe the same cluster."""
    if not left or not right:
        return False
    shared = len(left & right)
    return (
        shared == min(len(left), len(right))
        or shared / len(left | right) >= threshold
    )


def _cluster_signature(cluster: list[dict]) -> str:
    """Return a stable identity for an exact set of cluster members."""
    ids = sorted(node["id"] for node in cluster)
    # Keep ordinary signatures stable. JSON escapes embedded newlines, so
    # its one-line encoding cannot equal a legacy multi-ID payload.
    if any("\n" in key for key in ids):
        payload = json.dumps(ids, separators=(",", ":"))
    else:
        payload = "\n".join(ids)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _parse_domains(node: dict) -> set[str]:
    """Extract domain set from a node, handling string or list."""
    domains = node.get("domains") or []
    if isinstance(domains, str):
        try:
            domains = json.loads(domains)
        except (json.JSONDecodeError, TypeError):
            domains = []
    return set(domains)


MAX_SUMMARIES = 5
MAX_SUMMARY_ATTEMPTS = 5
# A cluster prompt names at most this many members, and never exceeds this
# many characters; it is sent on stdin (an argv element this large failed
# with E2BIG and was visible to every local process).
MAX_CLUSTER_MEMBERS = 40
MAX_PROMPT_CHARS = 32_000


def _llm_summarise_cluster(
    cluster: list[dict], timeout: int = 300,
) -> dict | None:
    """Use claude -p to generate a summary node for a cluster."""
    shown = cluster[:MAX_CLUSTER_MEMBERS]
    titles = [redact_text(n.get("title", ""))[:120] for n in shown]
    contents = [redact_text(n.get("content", ""))[:200] for n in shown]

    prompt = (
        "You are summarising a cluster of related knowledge graph nodes.\n"
        "Generate a single summary concept that captures what these nodes "
        "collectively represent.\n\n"
        "Nodes:\n"
    )
    for t, c in zip(titles, contents):
        line = f"- {t}: {c}\n"
        if len(prompt) + len(line) > MAX_PROMPT_CHARS:
            break
        prompt += line
    if len(cluster) > len(shown):
        prompt += f"(and {len(cluster) - len(shown)} more related nodes)\n"
    prompt += (
        "\nRespond with exactly two lines:\n"
        "TITLE: <concise title for the summary concept>\n"
        "CONTENT: <1-2 sentence description>\n"
    )

    try:
        proc = subprocess.run(
            ["claude", "-p"], input=prompt,
            capture_output=True, text=True, timeout=timeout,
        )
        if proc.returncode != 0:
            logger.warning("claude -p failed: %s", proc.stderr[:200])
            return None

        output = redact_text(proc.stdout.strip())
        title = ""
        content = ""
        for line in output.splitlines():
            if line.startswith("TITLE:"):
                title = line[6:].strip()
            elif line.startswith("CONTENT:"):
                content = line[8:].strip()

        if not title:
            return None
        return {"title": title, "content": content}
    except subprocess.TimeoutExpired:
        logger.warning("claude -p timed out after %ds", timeout)
        return None
    except FileNotFoundError:
        logger.warning("claude CLI not found in PATH")
        return None
    except OSError as exc:
        logger.warning("claude -p could not start (%s)", type(exc).__name__)
        return None
