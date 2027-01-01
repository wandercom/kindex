"""SQLite schema for the Kindex knowledge graph."""

from __future__ import annotations

SCHEMA_VERSION = 23

# Legacy imports can carry the successor marker without a status change.
# Match canonical_status before ranking. SQLite returns false as numeric
# zero and containers as text, so distinguish empty containers from IDs.
SEARCH_FENCE = """{prefix}status NOT IN ('archived', 'superseded')
    AND CASE
        WHEN json_valid({prefix}extra) IS NOT 1 THEN 1
        WHEN json_type({prefix}extra, '$.superseded_by') IN ('array', 'object')
            THEN NOT EXISTS (SELECT 1 FROM json_each({prefix}extra, '$.superseded_by'))
        ELSE coalesce(json_extract({prefix}extra, '$.superseded_by'), '') IN ('', 0)
    END"""

STANDINGS = ("unruled", "present", "prevalent", "exemplary", "enforced", "ratified", "authoritative")

# Audience scopes for tenancy model
AUDIENCES = ("private", "team", "org", "public")

# Knowledge node types
NODE_TYPES = (
    "concept", "document", "session", "person", "project",
    "decision", "question", "artifact", "skill", "task",
)

# Operational node types — what must hold, what to verify, what to watch
OPERATIONAL_TYPES = (
    "constraint",   # invariants that must hold (hard rules)
    "directive",    # behavioral rules, style guides (soft rules with context)
    "checkpoint",   # things to verify before an event (pre-flight lists)
    "watch",        # open questions, known instabilities (decaying attention flags)
)

ALL_NODE_TYPES = NODE_TYPES + OPERATIONAL_TYPES

# Storage also serves dedicated internal producers. Keep this separate from
# public API allowlists: coordination owns collabs, and claude_web owns imported
# conversation history. A storage allowance does not grant generic add access.
STORAGE_NODE_TYPES = ALL_NODE_TYPES + ("coordination", "conversation")


def validate_storage_node_type(node_type: object) -> None:
    """Refuse malformed types without rewriting legacy evidence or echoing it."""
    if not isinstance(node_type, str) or node_type not in STORAGE_NODE_TYPES:
        raise ValueError("node_type is not allowed")


# What a generic add may create. Tasks, sessions and projects have their own
# tools, which own their lifecycle; an unknown type would fall to the
# editable class and bypass the additive edit policy.
ADDABLE_NODE_TYPES = (
    "concept", "document", "decision", "question", "skill", "artifact", "person",
    "constraint", "directive", "checkpoint", "watch",
)

# Session nodes record agent-run lifecycle. They remain queryable history, but
# they are not knowledge-topology vertices and do not need semantic edges.
SEMANTIC_GRAPH_EXCLUDED_NODE_TYPES = ("session",)
SEMANTIC_METRICS_SCHEMA_VERSION = 2

# v0.35 and earlier materialized shared node domains as pairwise edges. Those
# edges are derived from attributes already stored on each endpoint and must not
# participate in semantic traversal or graph-health metrics.
LEGACY_DREAM_DOMAIN_EDGE_PROVENANCE = "dream-cycle domain co-membership"

SESSION_PAUSE_REASON_USER = "user"
SESSION_PAUSE_REASON_DUPLICATE_MIGRATION = (
    "duplicate-active-session-migration-v12"
)

# These producers persist immutable node IDs in suggestions.concept_a/b.
# All other producers persist display titles for legacy/API compatibility.
NODE_ID_SUGGESTION_SOURCES = frozenset({
    "dream-cycle",
    "dream-cycle-domain",
})
SUGGESTION_IDENTITY_KINDS = ("title", "node_id")
# Cross-component link suggestions. Rows written before #127 name the titles
# of two nodes (identity_kind='title'); newer rows name their node ids. The
# source stays out of NODE_ID_SUGGESTION_SOURCES, whose migration would
# relabel the older title rows as ids.
CROSS_COMPONENT_SUGGESTION_SOURCE = "cron-auto-suggest"


def suggestion_endpoint_status(node: dict) -> str:
    """A restored predecessor is marked active but still names its successor."""
    extra = node.get("extra")
    if isinstance(extra, dict) and extra.get("superseded_by"):
        return "superseded"
    return node.get("status", "")


def current_link_status(node: dict, predecessors: set[str]) -> str:
    """Check eligibility now, independently of historical title binding."""
    from .trust import in_force

    if node.get("id") in predecessors:
        return "superseded"
    status = suggestion_endpoint_status(node)
    if status == "active" and not in_force(node):
        return "not current"
    return status


# Edge types — bidirectional by convention
EDGE_TYPES = (
    "relates_to", "answers", "contradicts", "implements", "depends_on",
    "spawned_from", "supersedes", "exemplifies", "context_of", "blocks",
)

# Edit policy — how mutable each node type is via Store.edit_node:
#   editable: free-form edits (title, content, tags, intent, aka, ...)
#   additive: history matters — only append (addendum) and expires allowed;
#             replacement goes through Store.supersede_node
#   managed:  lifecycle owned by dedicated tooling (tasks/sessions/coordination);
#             edit_node always refuses
EDIT_POLICY: dict[str, tuple[str, ...]] = {
    "editable": ("concept", "document", "artifact", "skill", "person",
                 "project", "question"),
    "additive": ("decision", "constraint", "directive", "checkpoint", "watch"),
    "managed": ("task", "session", "coordination"),
}


def edit_class_for(node_type: str, overrides: dict[str, str] | None = None) -> str:
    """Resolve the edit class for a node type.

    Returns 'editable' | 'additive' | 'managed'. Unknown types default to
    'editable'. `overrides` maps node_type -> class (from Config.edit_policy)
    and wins over the built-in policy; an override naming an unknown class
    raises ValueError so config typos surface instead of silently relaxing.
    """
    if overrides and node_type in overrides:
        cls = overrides[node_type]
        if cls not in EDIT_POLICY:
            raise ValueError(
                f"Unknown edit class '{cls}' for node type '{node_type}' "
                f"(valid: {', '.join(EDIT_POLICY)})"
            )
        return cls
    for cls, types in EDIT_POLICY.items():
        if node_type in types:
            return cls
    return "editable"

CREATE_TABLES = """
CREATE TABLE IF NOT EXISTS nodes (
    id TEXT PRIMARY KEY,
    type TEXT NOT NULL DEFAULT 'concept',
    title TEXT NOT NULL DEFAULT '',
    content TEXT NOT NULL DEFAULT '',
    aka TEXT NOT NULL DEFAULT '',           -- JSON array of synonyms
    intent TEXT NOT NULL DEFAULT '',        -- "I was trying to..."
    -- provenance
    prov_who TEXT NOT NULL DEFAULT '',      -- JSON array of person IDs
    prov_when TEXT NOT NULL DEFAULT '',     -- ISO datetime
    prov_activity TEXT NOT NULL DEFAULT '', -- meeting / debug-session / etc.
    prov_why TEXT NOT NULL DEFAULT '',      -- what question prompted capture
    prov_source TEXT NOT NULL DEFAULT '',   -- url / file path / session id
    -- explicit trust assertions (NULL means legacy/unverified)
    verified_at TEXT,
    verified_by TEXT,
    prov_method TEXT,
    valid_at TEXT,
    invalid_at TEXT,
    -- referent binding + two clocks (R0): what external thing the claim
    -- describes (JSON {path|url, content_digest, digest_scope}), when the
    -- claim was asserted, and when the referent was observed in the state
    -- the digest describes. NULL = unbound claim (legacy behavior).
    referent TEXT,
    asserted_at TEXT,
    true_of TEXT,
    -- scoring
    standing TEXT NOT NULL DEFAULT 'unruled',
    weight REAL NOT NULL DEFAULT 0.5,
    domains TEXT NOT NULL DEFAULT '',       -- JSON array
    status TEXT NOT NULL DEFAULT 'active',  -- active / archived / deprecated / open-question
    audience TEXT NOT NULL DEFAULT 'private',  -- private / team / public
    -- timestamps
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now')),
    last_accessed TEXT NOT NULL DEFAULT (datetime('now')),
    -- extra fields as JSON (preserves domain-specific data)
    extra TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS edges (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    from_id TEXT NOT NULL REFERENCES nodes(id),
    to_id TEXT NOT NULL REFERENCES nodes(id),
    type TEXT NOT NULL DEFAULT 'relates_to',
    weight REAL NOT NULL DEFAULT 0.5,
    provenance TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT '',
    supersedes_reverse INTEGER NOT NULL DEFAULT 0,
    UNIQUE(from_id, to_id, type)
);

-- FTS5 full-text search over node content
CREATE VIRTUAL TABLE IF NOT EXISTS nodes_fts USING fts5(
    id UNINDEXED,
    title,
    content,
    aka,
    intent,
    domains,
    content=nodes,
    content_rowid=rowid
);

-- Triggers to keep FTS in sync
CREATE TRIGGER IF NOT EXISTS nodes_ai AFTER INSERT ON nodes BEGIN
    INSERT INTO nodes_fts(rowid, id, title, content, aka, intent, domains)
    VALUES (new.rowid, new.id, new.title, new.content, new.aka, new.intent, new.domains);
END;

CREATE TRIGGER IF NOT EXISTS nodes_ad AFTER DELETE ON nodes BEGIN
    INSERT INTO nodes_fts(nodes_fts, rowid, id, title, content, aka, intent, domains)
    VALUES ('delete', old.rowid, old.id, old.title, old.content, old.aka, old.intent, old.domains);
END;

CREATE TRIGGER IF NOT EXISTS nodes_au AFTER UPDATE OF title, content, aka, intent, domains ON nodes BEGIN
    INSERT INTO nodes_fts(nodes_fts, rowid, id, title, content, aka, intent, domains)
    VALUES ('delete', old.rowid, old.id, old.title, old.content, old.aka, old.intent, old.domains);
    INSERT INTO nodes_fts(rowid, id, title, content, aka, intent, domains)
    VALUES (new.rowid, new.id, new.title, new.content, new.aka, new.intent, new.domains);
END;

-- Indexes
CREATE INDEX IF NOT EXISTS idx_edges_from ON edges(from_id);
CREATE INDEX IF NOT EXISTS idx_edges_to ON edges(to_id);
CREATE INDEX IF NOT EXISTS idx_nodes_type ON nodes(type);
CREATE INDEX IF NOT EXISTS idx_nodes_status ON nodes(status);
CREATE INDEX IF NOT EXISTS idx_nodes_updated ON nodes(updated_at);
CREATE INDEX IF NOT EXISTS idx_nodes_weight ON nodes(weight DESC);
CREATE INDEX IF NOT EXISTS idx_nodes_audience ON nodes(audience);
-- Kinbase sync reads one repository's rows under its write lock. Partial on
-- json_valid so a row with malformed extra cannot fail the index build; a
-- query uses it only when it repeats that guard.
CREATE INDEX IF NOT EXISTS idx_nodes_kinbase_repo
    ON nodes (json_extract(extra, '$.kinbase.repo'))
    WHERE json_valid(extra);
CREATE UNIQUE INDEX IF NOT EXISTS idx_session_active_tag_project
    ON nodes (
        json_extract(extra, '$.tag'),
        COALESCE(json_extract(extra, '$.project_path'), '')
    )
    WHERE type = 'session'
      AND json_valid(extra)
      AND json_extract(extra, '$.session_status') = 'active';

-- Activity log for audit trail
CREATE TABLE IF NOT EXISTS activity_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL DEFAULT (datetime('now')),
    action TEXT NOT NULL,             -- add_node, update_node, delete_node, add_edge, etc.
    target_id TEXT NOT NULL DEFAULT '',  -- node or edge ID
    target_title TEXT NOT NULL DEFAULT '',
    actor TEXT NOT NULL DEFAULT '',    -- who performed the action
    details TEXT NOT NULL DEFAULT ''   -- JSON with additional context
);

CREATE INDEX IF NOT EXISTS idx_activity_timestamp ON activity_log(timestamp);
CREATE INDEX IF NOT EXISTS idx_activity_action ON activity_log(action);

"""

SUGGESTIONS_SCHEMA = """
-- Suggestions table for bridge opportunities
CREATE TABLE IF NOT EXISTS suggestions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    concept_a TEXT NOT NULL,
    concept_b TEXT NOT NULL,
    reason TEXT NOT NULL DEFAULT '',
    source TEXT NOT NULL DEFAULT '',
    identity_kind TEXT NOT NULL DEFAULT 'title'
        CHECK (identity_kind IN ('title', 'node_id')),
    kind TEXT NOT NULL DEFAULT 'bridge',
    status TEXT NOT NULL DEFAULT 'pending',  -- pending/accepted/rejected/stale
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_suggestions_status ON suggestions(status);
CREATE INDEX IF NOT EXISTS idx_suggestions_status_created
    ON suggestions(status, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_suggestions_status_pair
    ON suggestions(status, concept_a, concept_b);
CREATE INDEX IF NOT EXISTS idx_suggestions_pair
    ON suggestions(concept_a, concept_b);

"""
CREATE_TABLES += SUGGESTIONS_SCHEMA
CREATE_TABLES += """
-- Automatic extraction is staged here for explicit review. Candidate rows are
-- deliberately separate from nodes/edges/FTS so no query can accidentally
-- promote or recall unreviewed material.
CREATE TABLE IF NOT EXISTS capture_candidates (
    id TEXT PRIMARY KEY,
    title TEXT,
    content TEXT,
    node_type TEXT,
    domains TEXT,
    connections TEXT,
    source_digest TEXT NOT NULL,
    payload_digest TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    reviewed_at TEXT,
    reviewed_by TEXT,
    review_method TEXT,
    disposition_code TEXT,
    conflict_ids TEXT NOT NULL DEFAULT '[]',
    conflict_codes TEXT NOT NULL DEFAULT '[]',
    created_node_id TEXT,
    CHECK (status IN ('pending','conflicted','accepted','rejected','expired'))
);

CREATE INDEX IF NOT EXISTS idx_capture_candidates_status_created
    ON capture_candidates(status, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_capture_candidates_status_expires
    ON capture_candidates(status, expires_at);
CREATE UNIQUE INDEX IF NOT EXISTS idx_capture_candidates_live_payload
    ON capture_candidates(payload_digest)
    WHERE status IN ('pending', 'conflicted');

-- Schema version tracking
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT
);

-- Reminders
CREATE TABLE IF NOT EXISTS reminders (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    body TEXT DEFAULT '',
    priority TEXT DEFAULT 'normal',
    status TEXT DEFAULT 'active',
    reminder_type TEXT DEFAULT 'once',
    schedule TEXT DEFAULT '',
    next_due TEXT NOT NULL,
    last_fired TEXT,
    snooze_until TEXT,
    snooze_count INTEGER DEFAULT 0,
    channels TEXT DEFAULT '[]',
    related_node_id TEXT,
    tags TEXT DEFAULT '',
    extra TEXT DEFAULT '{}',
    created_at TEXT DEFAULT (datetime('now')),
    updated_at TEXT DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_reminders_status ON reminders(status);
CREATE INDEX IF NOT EXISTS idx_reminders_next_due ON reminders(next_due);
CREATE INDEX IF NOT EXISTS idx_reminders_priority ON reminders(priority);

-- Stigmergic injection pheromone: a retrieval-ranking channel SEPARATE from
-- edge.weight/node.weight (which drive graph topology). Tracks which nodes have
-- proven useful WHEN INJECTED, learned across sessions. Deposited on injection,
-- reinforced when the agent actually used the injection, decayed over time.
-- context='' is the coarse global trail (warm-up); context=<project> are
-- conditioned trails that self-resolve when the work regime changes.
CREATE TABLE IF NOT EXISTS injection_pheromone (
    node_id TEXT NOT NULL REFERENCES nodes(id),
    context TEXT NOT NULL DEFAULT '',
    strength REAL NOT NULL DEFAULT 0.0,
    deposits INTEGER NOT NULL DEFAULT 0,
    reinforcements INTEGER NOT NULL DEFAULT 0,
    missed INTEGER NOT NULL DEFAULT 0,   -- counterfactual deposits: would-have-helped but wasn't injected
    last_deposit TEXT NOT NULL DEFAULT (datetime('now')),
    last_decay TEXT NOT NULL DEFAULT (datetime('now')),
    PRIMARY KEY (node_id, context)
);

CREATE INDEX IF NOT EXISTS idx_pheromone_node ON injection_pheromone(node_id);
CREATE INDEX IF NOT EXISTS idx_pheromone_strength ON injection_pheromone(strength DESC);

-- Learned PAIR co-activation: nodes that proved useful together in the same
-- session. A THIRD channel, separate from both edge.weight and node-level
-- pheromone. It must never be folded into edges.weight: that column is
-- topology ASSERTED by a human or an agent, and merging a learned correction
-- into it destroys the told/inferred distinction — after which the graph can
-- no longer tell you what it was told from what it inferred.
--
-- Deposits are gated on CONFIRMED USE, not co-retrieval. Co-occurrence in a
-- result set is not evidence of usefulness; strengthening on it would teach
-- the graph the retriever's own biases and then call the result evidence.
-- node_a < node_b always, so a pair has exactly one row.
CREATE TABLE IF NOT EXISTS node_coactivation (
    node_a TEXT NOT NULL REFERENCES nodes(id),
    node_b TEXT NOT NULL REFERENCES nodes(id),
    context TEXT NOT NULL DEFAULT '',
    strength REAL NOT NULL DEFAULT 0.0,
    events INTEGER NOT NULL DEFAULT 0,
    last_event TEXT NOT NULL DEFAULT (datetime('now')),
    last_decay TEXT NOT NULL DEFAULT (datetime('now')),
    PRIMARY KEY (node_a, node_b, context)
);

CREATE INDEX IF NOT EXISTS idx_coactivation_a ON node_coactivation(node_a);
CREATE INDEX IF NOT EXISTS idx_coactivation_b ON node_coactivation(node_b);
CREATE INDEX IF NOT EXISTS idx_coactivation_strength
    ON node_coactivation(strength DESC);
"""

# Separate retrieval metadata: it must never enter authoritative node FTS,
# exports, vectors or evidence. No FK cascade: node replacement preserves an
# unchanged sidecar, and every retrieval validates the current source hash.
RECALL_CUES_SCHEMA = """
CREATE TABLE IF NOT EXISTS recall_cue_sets (
    source_id TEXT PRIMARY KEY,
    source_hash TEXT NOT NULL,
    generator_version TEXT NOT NULL,
    generated_at TEXT NOT NULL,
    cues_json TEXT NOT NULL
);
CREATE VIRTUAL TABLE IF NOT EXISTS recall_cues_fts USING fts5(
    source_id UNINDEXED,
    text
);
"""
CREATE_TABLES += RECALL_CUES_SCHEMA

# Capture possible pairs while the old title still identifies the renamed
# endpoint. Keep the original suggestion as the sole record of its status.
SUGGESTION_PAIR_TABLES = """
CREATE TABLE IF NOT EXISTS suggestion_pairs (
    suggestion_id INTEGER NOT NULL REFERENCES suggestions(id) ON DELETE CASCADE,
    node_a TEXT NOT NULL,
    node_b TEXT NOT NULL,
    PRIMARY KEY (node_a, node_b, suggestion_id)
);
CREATE INDEX IF NOT EXISTS idx_suggestion_pairs_id ON suggestion_pairs(suggestion_id);
CREATE INDEX IF NOT EXISTS idx_suggestions_title_pair
    ON suggestions(concept_a COLLATE NOCASE, concept_b COLLATE NOCASE)
    WHERE identity_kind = 'title' AND kind = 'bridge';
"""
SUGGESTION_PAIRS_SCHEMA = SUGGESTION_PAIR_TABLES + f"""
CREATE TRIGGER IF NOT EXISTS preserve_suggestion_pairs BEFORE UPDATE OF title ON nodes
WHEN lower(OLD.title) != lower(NEW.title)
BEGIN
    INSERT OR IGNORE INTO suggestion_pairs (suggestion_id, node_a, node_b)
    SELECT s.id, min(OLD.id, n.id), max(OLD.id, n.id)
    FROM suggestions s CROSS JOIN nodes n
    WHERE s.kind = 'bridge' AND s.identity_kind = 'title'
      AND s.source = '{CROSS_COMPONENT_SUGGESTION_SOURCE}' AND s.status != 'stale'
      AND (lower(s.concept_a) = lower(OLD.title) OR lower(s.concept_b) = lower(OLD.title))
      AND n.id != OLD.id
      AND ((lower(s.concept_a) = lower(OLD.title) AND lower(s.concept_b) = lower(n.title))
        OR (lower(s.concept_b) = lower(OLD.title) AND lower(s.concept_a) = lower(n.title)));
END;
"""
CREATE_TABLES += SUGGESTION_PAIR_TABLES


# Historical v18 trigger, retained for upgrades through that version. From
# v20 onward a rename must never supply missing evidence for an old row.
FREEZE_SUGGESTION_PAIRS = f"""
CREATE TRIGGER IF NOT EXISTS preserve_suggestion_pairs BEFORE UPDATE OF title ON nodes
WHEN lower(OLD.title) != lower(NEW.title)
BEGIN
    INSERT OR IGNORE INTO suggestion_pairs (suggestion_id, node_a, node_b)
    SELECT s.id, min(a.id, b.id), max(a.id, b.id)
    FROM suggestions s
    JOIN nodes a ON a.title = s.concept_a COLLATE NOCASE
    JOIN nodes b ON b.title = s.concept_b COLLATE NOCASE AND b.id != a.id
    WHERE s.kind = 'bridge' AND s.identity_kind = 'title'
      AND s.source = '{CROSS_COMPONENT_SUGGESTION_SOURCE}' AND s.status != 'stale'
      AND (s.concept_a = OLD.title COLLATE NOCASE OR s.concept_b = OLD.title COLLATE NOCASE)
      AND NOT EXISTS (SELECT 1 FROM suggestion_pairs p WHERE p.suggestion_id = s.id);
END;
"""

# Bind legacy cron proposals before either title can change hands. The same
# query seeds older rows at upgrade without expanding v17/v18 evidence.
BIND_SUGGESTION_PAIRS = f"""
INSERT OR IGNORE INTO suggestion_pairs (suggestion_id, node_a, node_b)
SELECT s.id, min(a.id, b.id), max(a.id, b.id)
FROM suggestions s
JOIN nodes a ON a.title = s.concept_a COLLATE NOCASE
JOIN nodes b ON b.title = s.concept_b COLLATE NOCASE AND b.id != a.id
WHERE s.kind = 'bridge' AND s.identity_kind = 'title'
  AND s.source = '{CROSS_COMPONENT_SUGGESTION_SOURCE}' AND s.status != 'stale'
  AND NOT EXISTS (SELECT 1 FROM suggestion_pairs p WHERE p.suggestion_id = s.id)
"""
BIND_SUGGESTION_TRIGGER = f"""
CREATE TRIGGER IF NOT EXISTS bind_suggestion_pairs AFTER INSERT ON suggestions
WHEN NEW.kind = 'bridge' AND NEW.identity_kind = 'title'
  AND NEW.source = '{CROSS_COMPONENT_SUGGESTION_SOURCE}'
BEGIN
    {BIND_SUGGESTION_PAIRS} AND s.id = NEW.id
      AND a.status = 'active' AND b.status = 'active';
END;
"""
CREATE_TABLES += BIND_SUGGESTION_TRIGGER

# A successor may be the only remaining record of a replacement. Keep the
# reverse lookup under the acceptance lock indexed, even on a large graph.
SUPERSEDES_TEXT = "CASE WHEN json_valid(extra) THEN json_type(extra, '$.supersedes') = 'text' END"
SUPERSEDES_INDEX = f"""
CREATE INDEX IF NOT EXISTS idx_nodes_supersedes
    ON nodes(json_extract(extra, '$.supersedes')) WHERE {SUPERSEDES_TEXT};
"""
CREATE_TABLES += SUPERSEDES_INDEX

# v19 could bind a reused title to its new owner while the former owner
# still had that name as an alias. Add competing evidence, never replace
# the recorded IDs. An unbound pending row must not gain permission to
# link from aliases alone. Equal names always resolve to a self-link or
# ambiguity, but their distinct candidates still matter for rejection.
RECOVER_SUGGESTION_ALIASES = f"""
WITH names(id, name, is_alias) AS (
    SELECT id, title, 0 FROM nodes
    UNION ALL
    SELECT n.id, alias.value, 1
    FROM nodes n, json_each(CASE WHEN json_valid(n.aka) THEN n.aka ELSE '[]' END) alias
    WHERE alias.type = 'text'
)
INSERT OR IGNORE INTO suggestion_pairs (suggestion_id, node_a, node_b)
SELECT s.id, min(a.id, b.id), max(a.id, b.id)
FROM suggestions s
JOIN names a ON a.name = s.concept_a COLLATE NOCASE
JOIN names b ON b.name = s.concept_b COLLATE NOCASE AND b.id != a.id
WHERE s.source = '{CROSS_COMPONENT_SUGGESTION_SOURCE}'
  AND s.kind = 'bridge' AND s.identity_kind = 'title' AND s.status IN ('pending', 'rejected')
  AND (a.is_alias OR b.is_alias)
  AND (s.status = 'rejected' OR s.concept_a = s.concept_b COLLATE NOCASE
       OR EXISTS (SELECT 1 FROM suggestion_pairs p WHERE p.suggestion_id = s.id))
"""

# A private active-only transfer can retain the successor's provenance
# without its predecessor, the linking edge or the extra.supersedes marker.
SUPERSESSION_SOURCE_INDEX = """
CREATE INDEX IF NOT EXISTS idx_nodes_supersession_source ON nodes(prov_source)
    WHERE prov_activity = 'supersede' AND prov_source != '';
"""
CREATE_TABLES += SUPERSESSION_SOURCE_INDEX
SUPERSESSION_MARKERS = f"""
SELECT id AS successor, json_extract(extra, '$.supersedes') AS predecessor
FROM nodes WHERE {SUPERSEDES_TEXT}
UNION ALL
SELECT id, prov_source FROM nodes WHERE prov_activity = 'supersede' AND prov_source != ''
"""

# Before v22 the explicit direction of a bidirectional link survived in
# add_edge activity, even when the reverse had a greater weight. Do not
# guess from weights if both directions were declared or evidence is gone.
RECOVER_SUPERSEDES_DIRECTION = """
WITH declared AS (
    SELECT target_id FROM activity_log
    WHERE action = 'add_edge'
      AND CASE WHEN json_valid(details) THEN json_extract(details, '$.type') END = 'supersedes'
)
UPDATE edges AS e SET supersedes_reverse = 1
WHERE e.type = 'supersedes'
  AND instr(e.from_id, '->') = 0 AND instr(e.to_id, '->') = 0
  AND (e.to_id || '->' || e.from_id) IN declared
  AND (e.from_id || '->' || e.to_id) NOT IN declared
  AND EXISTS (SELECT 1 FROM edges r WHERE r.from_id = e.to_id
              AND r.to_id = e.from_id AND r.type = 'supersedes')
"""

# Keep one indexed, unordered pair lookup for both generations of cron
# receipts. A legacy title may still have several possible pairs.
BIND_CRON_IDS = f"""
INSERT OR IGNORE INTO suggestion_pairs (suggestion_id, node_a, node_b)
SELECT id, min(concept_a, concept_b), max(concept_a, concept_b) FROM suggestions
WHERE kind = 'bridge' AND source = '{CROSS_COMPONENT_SUGGESTION_SOURCE}'
  AND identity_kind = 'node_id' AND status IN ('pending', 'rejected')
"""
BIND_CRON_IDS_TRIGGER = f"""
CREATE TRIGGER IF NOT EXISTS bind_cron_ids AFTER INSERT ON suggestions
WHEN NEW.identity_kind = 'node_id' AND NEW.source = '{CROSS_COMPONENT_SUGGESTION_SOURCE}'
BEGIN
    {BIND_CRON_IDS} AND id = NEW.id;
END;
"""

RETIRE_REJECTED_DUPLICATES = f"""
UPDATE suggestions SET status = 'stale'
WHERE status = 'pending' AND kind = 'bridge' AND source = '{CROSS_COMPONENT_SUGGESTION_SOURCE}'
  AND id IN (
    SELECT duplicate.suggestion_id FROM suggestions decision
    JOIN suggestion_pairs rejected ON rejected.suggestion_id = decision.id
    JOIN suggestion_pairs duplicate USING (node_a, node_b)
    WHERE decision.status = 'rejected' {{scope}}
  )
"""
REJECT_CRON_PAIR_TRIGGER = f"""
CREATE TRIGGER IF NOT EXISTS reject_cron_pair AFTER UPDATE OF status ON suggestions
WHEN NEW.status = 'rejected' AND NEW.kind = 'bridge'
  AND NEW.source = '{CROSS_COMPONENT_SUGGESTION_SOURCE}'
BEGIN
    {RETIRE_REJECTED_DUPLICATES.format(scope="AND decision.id = NEW.id")};
END;
"""
CREATE_TABLES += BIND_CRON_IDS_TRIGGER + REJECT_CRON_PAIR_TRIGGER

# Archived identities intentionally outlive their rows in the live graph.
# Keep only the directed IDs here, so checking a pair under the write lock
# never needs a filesystem scan or a cross-database transaction.
ARCHIVED_SUPERSESSIONS_SCHEMA = """
CREATE TABLE IF NOT EXISTS archived_supersessions (
    predecessor TEXT NOT NULL,
    successor TEXT NOT NULL,
    PRIMARY KEY (predecessor, successor)
) WITHOUT ROWID;
"""
CREATE_TABLES += ARCHIVED_SUPERSESSIONS_SCHEMA
