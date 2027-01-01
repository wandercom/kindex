"""One-time repairs for suggestion evidence retained by older writers."""

from __future__ import annotations

import sqlite3
from collections import defaultdict

from .schema import CROSS_COMPONENT_SUGGESTION_SOURCE, SUPERSESSION_MARKERS


def recover_edge_directions(
    conn: sqlite3.Connection, edges: list[dict], *, legacy_directions: bool = False,
) -> None:
    """Classify historical supersedes arcs in a live or archived batch.

    The old manual writer stamped both arcs with the same UTC clock (Z).
    Graph transfer used a local clock without Z and logged only an aggregate
    import count. An imported opposite cannot be the arc that the manual
    writer generated, even if only the manual declaration appears in the log.
    """
    if not edges:
        return
    arcs = {(e["from_id"], e["to_id"]): e for e in edges}
    columns = {r[1] for r in conn.execute("PRAGMA table_info(activity_log)")}
    declared: dict[str, int] = {}
    restored = set()
    prior_upgrade = 0
    if {"id", "action", "target_id", "details"} <= columns:
        declared = dict(conn.execute("""
            SELECT target_id, min(id) FROM activity_log WHERE action = 'add_edge'
              AND CASE WHEN json_valid(details) THEN json_extract(details, '$.type') END
                  = 'supersedes'
            GROUP BY target_id
        """))
        prior_upgrade = conn.execute("""
            SELECT coalesce(max(id), 0) FROM activity_log WHERE action = 'db_snapshot'
              AND CASE WHEN json_valid(details) THEN json_extract(details, '$.reason') END
                  GLOB 'schema-v*-to-v22'
        """).fetchone()[0]
        if prior_upgrade:
            restored = {r[0] for r in conn.execute(
                "SELECT target_id FROM activity_log WHERE action = 'restore_node' AND id > ?",
                (prior_upgrade,),
            )}

    for (a, b), edge in arcs.items():
        other = arcs.get((b, a))
        if not other or "->" in a or "->" in b:
            continue
        manual_clock = (edge.get("updated_at") or "").endswith("Z")
        opposite = declared.get(f"{b}->{a}")
        if edge.get("supersedes_reverse"):
            # Correct only a v22 inference. An explicitly marked import
            # made after the upgrade can be reweighted locally, leaving
            # different clocks on the two arcs without changing direction.
            inferred = (opposite or 0) < prior_upgrade if prior_upgrade else legacy_directions
            if inferred and not manual_clock and (other.get("updated_at") or "").endswith("Z"):
                edge["supersedes_reverse"] = 0
        elif manual_clock and opposite and f"{a}->{b}" not in declared:
            # Pre-v22 archives have no marker. v22 restore filled it with
            # zero on both arcs. Without a unique declaration keep both.
            legacy_restore = opposite < prior_upgrade and (a in restored or b in restored)
            if "supersedes_reverse" not in edge or legacy_restore:
                edge["supersedes_reverse"] = 1


def recover_title_history(conn: sqlite3.Connection) -> None:
    """Supplement existing candidates. Never replace the IDs of an earlier decision."""
    rows = conn.execute("""
        SELECT id, concept_a, concept_b, datetime(created_at) AS proposed
        FROM suggestions WHERE source = ? AND kind = 'bridge' AND identity_kind = 'title'
          AND status IN ('pending', 'rejected')
    """, (CROSS_COMPONENT_SUGGESTION_SOURCE,)).fetchall()
    if not rows:
        return

    replacements: dict[str, set[str]] = defaultdict(set)
    activity = {r[1] for r in conn.execute("PRAGMA table_info(activity_log)")}
    if {"id", "action", "target_id", "target_title", "timestamp", "details"} <= activity:
        _recover_displaced_owners(conn, rows, replacements)

    # Either end of the replacement may have been retitled, imported or
    # moved to an archive. The surviving end can still identify the other.
    for current, old in conn.execute(f"""
        {SUPERSESSION_MARKERS}
        UNION ALL
        SELECT json_extract(extra, '$.superseded_by'), id FROM nodes
        WHERE CASE WHEN json_valid(extra) THEN json_type(extra, '$.superseded_by') = 'text' END
        UNION ALL
        SELECT successor, predecessor FROM archived_supersessions
    """):
        if current and old:
            replacements[current].add(old)

    # A proposal was committed before its activity entry. A supersession
    # could commit in between, so a strictly later creation date outweighs
    # the order of the two log entries. Node clocks are local ISO times;
    # suggestions.created_at is a SQLite UTC timestamp.
    newer = conn.execute("""
        SELECT s.id, n.id, CASE WHEN n.id = p.node_a THEN p.node_b ELSE p.node_a END
        FROM suggestions s JOIN suggestion_pairs p ON p.suggestion_id = s.id
        JOIN nodes n ON n.id IN (p.node_a, p.node_b)
        WHERE s.source = ? AND s.kind = 'bridge' AND s.identity_kind = 'title'
          AND s.status IN ('pending', 'rejected')
          AND CASE WHEN instr(n.created_at, 'T') THEN datetime(n.created_at, 'utc')
                   ELSE datetime(n.created_at) END > datetime(s.created_at)
    """, (CROSS_COMPONENT_SUGGESTION_SOURCE,)).fetchall()
    for sid, current, peer in newer:
        for old in replacements.get(current, ()):
            _record_pair(conn, sid, old, peer)
    # Multiple candidates already force fresh review. If the only recorded
    # pair is demonstrably too new, retire it without inventing a former ID.
    conn.executemany("""
        UPDATE suggestions SET status = 'stale' WHERE id = ? AND status = 'pending'
          AND (SELECT count(*) FROM suggestion_pairs WHERE suggestion_id = suggestions.id) = 1
    """, {(sid,) for sid, _, _ in newer})


def _record_pair(conn: sqlite3.Connection, sid: int, a: str, b: str) -> None:
    if a != b:
        conn.execute(
            "INSERT OR IGNORE INTO suggestion_pairs (suggestion_id, node_a, node_b) "
            "VALUES (?, ?, ?)", (sid, *sorted((a, b))),
        )


def _recover_displaced_owners(
    conn: sqlite3.Connection, rows: list[sqlite3.Row], replacements: dict[str, set[str]],
) -> None:
    """Pair a surviving former owner with a peer older than the retained log.

    v22 replay started with an empty graph. When only the peer's creation
    aged out, it could not identify a pair even if the other node's former
    title and the peer's unchanged title were both known.
    """
    by_label = defaultdict(list)
    names = set()
    for row in rows:
        by_label[f"{row['concept_a']}->{row['concept_b']}"].append(row)
        names.update((row["concept_a"].lower(), row["concept_b"].lower()))
    # Seed only names without a surviving creation, rename or replacement.
    # A newcomer with a later event must not impersonate the missing peer.
    current = {}
    stable = defaultdict(set)
    for node, title, status in conn.execute("SELECT id, title, status FROM nodes"):
        name = title.lower()
        if name in names:
            # An unchanged inactive twin is not a displaced owner. The
            # add_node event alone cannot tell us whether it was active.
            current[node] = name
            if status == "active":
                stable[name].add(node)
    events = conn.execute("""
        SELECT action, target_id, target_title, datetime(timestamp),
               CASE WHEN json_valid(details) THEN json_extract(details, '$.source') END,
               CASE WHEN json_valid(details) THEN json_extract(details, '$.superseded') END,
               CASE WHEN json_valid(details) THEN json_extract(details, '$.diffs.title.old') END
        FROM activity_log
        WHERE action IN ('add_node', 'restore_node', 'delete_node', 'supersede_node', 'add_suggestion')
           OR (action = 'import_node' AND target_title != '')
           OR (action = 'edit_node' AND CASE WHEN json_valid(details)
                   THEN json_type(details, '$.diffs.title') IS NOT NULL END)
           OR (action = 'update_node' AND CASE WHEN json_valid(details)
                   THEN EXISTS (SELECT 1 FROM json_each(details, '$.fields') WHERE value = 'title') END)
        ORDER BY id
    """)
    displaced = defaultdict(set)
    owners = defaultdict(set)
    titles = {}
    seen = set()
    for action, node, title, stamp, source, old, previous in events:
        if action == "add_suggestion":
            if source != CROSS_COMPONENT_SUGGESTION_SOURCE:
                continue
            for sid, a, b, proposed in by_label.get(node, ()):
                if not stamp or not proposed or stamp < proposed:
                    continue
                for name, peer_name in ((a.lower(), b.lower()), (b.lower(), a.lower())):
                    for owner in owners[name]:
                        if current.get(owner) != name:
                            displaced[peer_name].add((sid, owner))
            continue
        if node in current:
            stable[current[node]].discard(node)
        # An edit's old value identifies the peer before its first retained
        # title event. Later edits must not backdate a newcomer's identity.
        if action == "edit_node" and node not in seen and isinstance(previous, str):
            for sid, owner in displaced.get(previous.lower(), ()):
                _record_pair(conn, sid, owner, node)
        seen.add(node)
        if action == "supersede_node" and isinstance(old, str) and old:
            replacements[node].add(old)
            if old in titles:
                owners[titles.pop(old)].discard(old)
        if node in titles:
            owners[titles.pop(node)].discard(node)
        if action not in ("update_node", "delete_node") and title.lower() in names:
            titles[node] = title.lower()
            owners[titles[node]].add(node)

    for name, candidates in displaced.items():
        for sid, owner in candidates:
            for peer in stable[name]:
                _record_pair(conn, sid, owner, peer)
