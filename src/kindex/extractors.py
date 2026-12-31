"""Extraction engines and the boundary that keeps them out of the graph.

Kindex has one LLM extractor (`extract.llm_extract`) and one keyword fallback
(`extract.keyword_extract`). Both answer the same question — "what knowledge is
in this text?" — and neither is an *authority* on whether the answer is true.
This module makes that explicit and adds the only safe place for a third,
lower-precision engine to plug in.

**Placement is the whole design.** An extractor is an INPUT. It never writes to
`nodes` or `edges`; its output lands in `capture_candidates`, the quarantine
table whose schema comment already states it is "deliberately separate from
nodes/edges/FTS so no query can accidentally" surface it. That is what makes a
13.8%-precision engine survivable: wrong candidates in a review queue cost a
rejection click, wrong nodes cost the graph its trustworthiness — which is the
only thing it has.

The deterministic engine itself (Hillock's TALON shape: coreference resolution,
bi-encoder predicate routing, zero-shot relation extraction) lives behind the
optional `kindex[talon]` extra. It is NEVER a core dependency: the stack is
~2.5 GB against a core that is presently pure Python plus optional sqlite-vec,
and Kindex's whole premise is that it stays nimble. When the extra is absent,
selecting it degrades to the keyword engine with a warning — never a crash.

Nothing here is derived from Hillock's implementation, which is AGPL-3.0 and
incompatible with this project's licence. The ideas are not copyrightable;
the code is, and none of it was copied.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

from pydantic import BaseModel, ValidationError

if TYPE_CHECKING:
    from .budget import BudgetLedger
    from .config import Config
    from .store import Store

from .privacy import protect_logger, redact_serialized

log = protect_logger(logging.getLogger(__name__))

LLM = "llm"
KEYWORD = "keyword"
DETERMINISTIC = "deterministic"
ENGINES = (LLM, KEYWORD, DETERMINISTIC)


@dataclass
class ExtractionResult:
    """What every engine returns. The anti-corruption layer's shared shape.

    `engine` and `engine_version` are carried so a candidate promoted to a node
    can record WHICH extractor proposed it. Without that, an accepted candidate
    becomes indistinguishable from a human assertion at the promotion boundary,
    and the told/inferred separation defended elsewhere is quietly lost.
    """

    concepts: list[dict] = field(default_factory=list)
    decisions: list[dict] = field(default_factory=list)
    questions: list[dict] = field(default_factory=list)
    connections: list[dict] = field(default_factory=list)
    bridge_opportunities: list[dict] = field(default_factory=list)
    engine: str = KEYWORD
    engine_version: str = ""

    @classmethod
    def from_legacy(cls, data: dict, *, engine: str,
                    engine_version: str = "") -> "ExtractionResult":
        """Adapt the dict shape `extract.py` has always returned."""
        data = data or {}
        return cls(
            concepts=list(data.get("concepts") or []),
            decisions=list(data.get("decisions") or []),
            questions=list(data.get("questions") or []),
            connections=list(data.get("connections") or []),
            bridge_opportunities=list(data.get("bridge_opportunities") or []),
            engine=engine,
            engine_version=engine_version,
        )

    def to_legacy(self) -> dict:
        return {
            "concepts": self.concepts,
            "decisions": self.decisions,
            "questions": self.questions,
            "connections": self.connections,
            "bridge_opportunities": self.bridge_opportunities,
        }

    @property
    def item_count(self) -> int:
        return (len(self.concepts) + len(self.decisions)
                + len(self.questions))


class Extractor(Protocol):
    """One extraction engine. Implementations MUST NOT write nodes or edges."""

    name: str

    def extract(self, text: str, existing_titles: list[str]) -> ExtractionResult:
        ...


# ── Built-in engines ──────────────────────────────────────────────────


class KeywordExtractor:
    """Pure-Python regex/heuristic extraction. The floor every engine must beat."""

    name = KEYWORD

    def extract(self, text: str, existing_titles: list[str]) -> ExtractionResult:
        from .extract import keyword_extract
        return ExtractionResult.from_legacy(
            keyword_extract(text, existing_titles=existing_titles),
            engine=KEYWORD)


class LLMExtractor:
    """Anthropic extraction. Returns the keyword result when unavailable."""

    name = LLM

    def __init__(self, config: "Config", ledger: "BudgetLedger") -> None:
        self.config = config
        self.ledger = ledger

    def extract(self, text: str, existing_titles: list[str]) -> ExtractionResult:
        from .extract import llm_extract
        result = llm_extract(text, existing_titles, self.config, self.ledger)
        if result is None:
            return KeywordExtractor().extract(text, existing_titles)
        return ExtractionResult.from_legacy(
            result, engine=LLM, engine_version=self.config.llm.model)


class DeterministicExtractor:
    """LLM-free extraction via the optional `kindex[talon]` stack.

    Degrades to the keyword engine — loudly, never silently — when the extra is
    not installed, so selecting it can never crash a hook or an ingest run.
    """

    name = DETERMINISTIC

    def __init__(self, config: "Config" | None = None) -> None:
        self.config = config

    @staticmethod
    def available() -> bool:
        try:
            import glirel  # noqa: F401
            import spacy  # noqa: F401
            return True
        except Exception:
            return False

    def extract(self, text: str, existing_titles: list[str]) -> ExtractionResult:
        if not self.available():
            log.warning(
                "extract.engine=deterministic selected but the talon extra is "
                "not installed (pip install 'kindex[talon]'); falling back to "
                "keyword extraction. Deterministic extraction is optional by "
                "design — the stack is ~2.5 GB and is never a core dependency.")
            result = KeywordExtractor().extract(text, existing_titles)
            result.engine_version = "talon-unavailable"
            return result
        from .talon import talon_extract
        return talon_extract(text, existing_titles)


def get_extractor(engine: str, config: "Config" | None = None,
                  ledger: "BudgetLedger" | None = None) -> Extractor:
    """Resolve an engine name to an extractor. Unknown names fall back loudly."""
    if engine == DETERMINISTIC:
        return DeterministicExtractor(config)
    if engine == LLM:
        if config is None or ledger is None:
            raise ValueError("the llm engine needs a config and a ledger")
        return LLMExtractor(config, ledger)
    if engine != KEYWORD:
        log.warning("unknown extraction engine %r; using keyword", engine)
    return KeywordExtractor()


# ── The quarantine boundary ───────────────────────────────────────────


class ExtractorOrigin(BaseModel):
    """The engine and optional version that proposed a capture."""

    engine: str
    engine_version: str

    def source_digest(self, title: str, content: str) -> str:
        # Unversioned engines already have stable source references in graphs.
        source = [self.engine]
        if self.engine_version:
            source.append(self.engine_version)
        source.extend((title, content))
        return hashlib.sha256(json.dumps(source).encode("utf-8")).hexdigest()


_ORIGIN_PREFIX = "candidate_extractor_origin:"
_LEGACY_ORIGIN_PREFIX = "extractor_origin:"
_ORIGIN_LABEL = "Extractor: "
_ORIGIN_SCHEMA = "extractor_origin_schema_version"
_COLUMN_ORIGIN_VERSION = "2"
_ORIGIN_VERSION = "3"
_ORIGIN_MIGRATION_REQUIRED = "Extractor origin storage needs migration"


def _read_origin(value: str | None) -> ExtractorOrigin | None:
    """Only a structured record can identify a proposer."""
    if not isinstance(value, str) or not value:
        return None
    try:
        return ExtractorOrigin.model_validate_json(value)
    except ValidationError:
        return None  # Imported provenance can contain arbitrary text.


def get_extractor_origin(
    store: "Store", source_digest: str, *, candidate_id: str | None = None,
) -> ExtractorOrigin | None:
    """Resolve a candidate's source_digest or an accepted node's prov_source.

    Several proposals can cite the same source. Supply candidate_id to look
    up a specific proposal. After erasure the accepted node retains its ID
    and origin in extra. Private graph transfers keep the proposing agent
    in prov_who even when the reviewer replaces the reason.
    """
    if store.get_meta(_ORIGIN_SCHEMA) == _COLUMN_ORIGIN_VERSION:
        # The earlier two-column layout is readable without rewriting any
        # of its outstanding proposals or invalidating their replay receipts.
        row = store.conn.execute(
            """SELECT engine, engine_version FROM capture_candidates
                WHERE source_digest = ? AND (? IS NULL OR id = ?)
                  AND engine IS NOT NULL LIMIT 1""",
            (source_digest, candidate_id, candidate_id),
        ).fetchone()
        if row is not None:
            return ExtractorOrigin(engine=row[0], engine_version=row[1])
    else:
        # Only the pending disposition is set by staging. A rejection code
        # is reviewer input, even when it happens to look like an origin.
        # The registry also covers proposals staged by the first layout.
        row = store.conn.execute(
            """SELECT coalesce(CASE WHEN c.status = 'pending' THEN c.disposition_code END,
                               m.value)
                 FROM capture_candidates AS c
                 LEFT JOIN meta AS m ON m.key = ? || c.id
                WHERE c.source_digest = ? AND (? IS NULL OR c.id = ?)
                  AND (m.value IS NOT NULL OR
                       (c.status = 'pending' AND c.disposition_code IS NOT NULL))
                LIMIT 1""",
            (_ORIGIN_PREFIX, source_digest, candidate_id, candidate_id),
        ).fetchone()
        if row is not None:
            return _read_origin(row[0])
    if candidate_id is None:
        # Early snapshots keyed an origin only by source. Keep it available
        # for source lookups without assigning it to any particular receipt.
        legacy = _read_origin(store.get_meta(_LEGACY_ORIGIN_PREFIX + source_digest))
        if legacy is not None:
            return legacy
    for stored, proposer, accepted_id in store.conn.execute(
        """SELECT CASE WHEN json_valid(extra)
                       THEN json_extract(extra, '$.extractor_origin') END,
                  CASE WHEN json_valid(prov_who)
                       THEN json_extract(prov_who, '$[1]') END,
                  CASE WHEN json_valid(extra)
                       THEN json_extract(extra, '$.capture_candidate_id') END
             FROM nodes WHERE prov_source = ? AND prov_activity = 'capture-review'""",
        (source_digest,),
    ):
        if candidate_id is not None and accepted_id != candidate_id:
            continue
        # Private transfers omit capture-specific extra fields. Only then
        # consult the second actor. The first is the reviewer and prov_why
        # can quote an entirely different proposal.
        origin = _read_origin(stored)
        if (origin is None and accepted_id is None and isinstance(proposer, str)
                and proposer.startswith(_ORIGIN_LABEL)):
            origin = _read_origin(proposer.removeprefix(_ORIGIN_LABEL))
        if origin is not None:
            return origin
    return None


def _install_origin_registry(conn: sqlite3.Connection) -> None:
    """Keep origin records for the lifetime of their exact candidate IDs."""
    # Review and erasure can run in a process that never imports this module.
    for name in ("promote_extractor_origin", "erase_extractor_origin",
                 "promote_candidate_extractor_origin", "erase_candidate_extractor_origin"):
        conn.execute(f"DROP TRIGGER IF EXISTS main.{name}")
    # Review replaces the pending disposition. Move the original record
    # into the receipt registry in that same transaction, including when
    # the first review is a conflict and acceptance happens later.
    conn.execute(f"""
        CREATE TRIGGER promote_candidate_extractor_origin
        AFTER UPDATE OF status ON capture_candidates
        WHEN OLD.status IN ('pending', 'conflicted') AND NEW.status != OLD.status
        BEGIN
            INSERT INTO meta(key, value)
            SELECT '{_ORIGIN_PREFIX}' || OLD.id, OLD.disposition_code
             WHERE OLD.status = 'pending' AND json_valid(OLD.disposition_code);

            UPDATE nodes
               SET extra = json_set(extra, '$.extractor_origin', json(meta.value)),
                   prov_who = json_insert(prov_who, '$[#]', '{_ORIGIN_LABEL}' || meta.value)
              FROM meta
             WHERE NEW.status = 'accepted'
               AND meta.key = '{_ORIGIN_PREFIX}' || NEW.id
               AND nodes.id = NEW.created_node_id
               AND json_extract(nodes.extra, '$.capture_candidate_id') = NEW.id
               AND nodes.prov_source = NEW.source_digest
               AND nodes.prov_activity = 'capture-review';
        END
    """)
    conn.execute(f"""
        CREATE TRIGGER erase_candidate_extractor_origin
        AFTER DELETE ON capture_candidates
        BEGIN
            DELETE FROM meta WHERE key = '{_ORIGIN_PREFIX}' || OLD.id;
            DELETE FROM meta
             WHERE key = '{_LEGACY_ORIGIN_PREFIX}' || OLD.source_digest
               AND NOT EXISTS (
                   SELECT 1 FROM capture_candidates WHERE source_digest = OLD.source_digest
               );
        END
    """)
    # Replay hashes SELECT * from the capture table, including nulls. Only
    # initialize the display aliases on an empty queue. No stored columns
    # are added and no existing proposal changes shape on another connection.
    if conn.execute("SELECT 1 FROM capture_candidates LIMIT 1").fetchone() is None:
        for field in ExtractorOrigin.model_fields:
            conn.execute(f"""
                ALTER TABLE capture_candidates ADD COLUMN {field} TEXT
                GENERATED ALWAYS AS (
                    CASE WHEN status = 'pending' AND json_valid(disposition_code)
                         THEN json_extract(disposition_code, '$.{field}') END
                ) VIRTUAL
            """)
    conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
                 (_ORIGIN_SCHEMA, _ORIGIN_VERSION))


class _OriginRow(sqlite3.Row):
    """Expose a pending origin on a staging connection with an older queue."""

    def __init__(self, cursor, values):
        self.origin = None
        fields = super().keys()
        if ({"payload_digest", "content", "disposition_code", "status"} <= set(fields)
                and "engine" not in fields and self["status"] == "pending"):
            self.origin = _read_origin(self["disposition_code"])

    def keys(self) -> list[str]:
        fields = super().keys()
        if self.origin is not None:
            fields.extend(ExtractorOrigin.model_fields)
        return fields

    def __getitem__(self, key):
        if self.origin is not None and isinstance(key, str) and key in ExtractorOrigin.model_fields:
            return getattr(self.origin, key)
        return super().__getitem__(key)


def _migrate_origin_schema(store: "Store") -> None:
    """Upgrade optional capture attribution only on the first new proposal."""
    from .schema import SCHEMA_VERSION
    from .store import SchemaMigrationPending, UnsupportedSchemaVersionError

    if store.read_only or not store._migrate:
        raise SchemaMigrationPending(_ORIGIN_MIGRATION_REQUIRED)
    with store._schema_migration_lock():
        version = store.get_meta(_ORIGIN_SCHEMA)
        if version in (_COLUMN_ORIGIN_VERSION, _ORIGIN_VERSION):
            return  # A concurrent first writer already migrated.
        if version not in (None, "1"):
            raise UnsupportedSchemaVersionError("Unsupported extractor origin schema")

        snapshot, reason = store._snapshot_schema_migration(SCHEMA_VERSION)
        reason += f" (extractor origin v{version or '0'} to v{_ORIGIN_VERSION})"
        store._record_schema_recovery_metadata(snapshot, reason)
        with store.conn as conn:
            conn.execute("BEGIN IMMEDIATE")
            _install_origin_registry(conn)
        store._record_schema_migration_snapshot(snapshot, reason)


@contextmanager
def _on_candidate_insert(conn: sqlite3.Connection, digest: str, statement: str):
    """Run only for this call's INSERT, inside Store's staging transaction."""
    # Trigger definitions cannot bind parameters. SQLite quotes the literals.
    quoted = conn.execute("SELECT quote(?)", (digest,)).fetchone()[0]
    conn.execute(f"""
        CREATE TEMP TRIGGER stage_extractor_origin
        AFTER INSERT ON main.capture_candidates
        WHEN NEW.source_digest = {quoted}
        BEGIN
            {statement};
        END
    """)
    try:
        yield
    finally:
        conn.execute("DROP TRIGGER temp.stage_extractor_origin")


def _stage_candidate(store: "Store", origin: ExtractorOrigin, **payload) -> str:
    """Bind an origin only on a new insert, in Store's own transaction."""
    from .store import Store

    if not isinstance(store, Store):
        # Lightweight candidate sinks only implement add_capture_candidate.
        return store.add_capture_candidate(**payload)

    conn = store.conn
    digest = payload["source_digest"]
    version = store.get_meta(_ORIGIN_SCHEMA)
    if version not in (_COLUMN_ORIGIN_VERSION, _ORIGIN_VERSION):
        # Let Store validate and resolve duplicates before taking a snapshot.
        # Roll back only a real insert, then retry it after the migration.
        abort = f"SELECT RAISE(ABORT, '{_ORIGIN_MIGRATION_REQUIRED}')"
        try:
            with _on_candidate_insert(conn, digest, abort):
                return store.add_capture_candidate(**payload)
        except sqlite3.IntegrityError as exc:
            if str(exc) != _ORIGIN_MIGRATION_REQUIRED:
                raise
        _migrate_origin_schema(store)
        version = store.get_meta(_ORIGIN_SCHEMA)
    value = conn.execute(
        "SELECT quote(?)", (redact_serialized(origin.model_dump_json()),)
    ).fetchone()[0]
    # The native replay byte budget includes the pending disposition.
    # A duplicate never fires this trigger or changes the original record.
    statement = f"UPDATE capture_candidates SET disposition_code = {value} WHERE id = NEW.id"
    if version == _COLUMN_ORIGIN_VERSION:
        statement += """;
            UPDATE capture_candidates
               SET engine = json_extract(disposition_code, '$.engine'),
                   engine_version = json_extract(disposition_code, '$.engine_version')
             WHERE id = NEW.id"""
    elif not store.read_only and conn.row_factory is sqlite3.Row and not conn.execute(
        "SELECT 1 FROM pragma_table_xinfo('capture_candidates') WHERE name = 'engine'"
    ).fetchone():
        conn.row_factory = _OriginRow
    with _on_candidate_insert(conn, digest, statement):
        return store.add_capture_candidate(**payload)


def stage_candidates(store: "Store", result: ExtractionResult, *,
                     source: str = "", ttl_days: int | None = 30) -> list[str]:
    """Write an ExtractionResult into `capture_candidates`. Returns their ids.

    This library helper is separate from automatic Compact Hook capture. It
    deliberately cannot reach `nodes` or `edges`. Every candidate carries the
    engine and version that proposed it, so promotion can stamp provenance and
    an accepted candidate never passes for a human assertion.

    Live duplicates return the existing id and retain the first proposal's
    source digest. Use get_extractor_origin with the digest and candidate_id
    to resolve the proposer before or after review. While pending, the
    origin is also JSON in disposition_code. New queues expose its engine
    and engine_version directly in the full candidate (CLI JSON and MCP
    show). Existing queues keep their row shape for outstanding replays.

    The first new proposal takes a recovery snapshot before initializing
    the registry. If that migration cannot run, it remains unstaged.
    """
    staged: list[str] = []
    origin = ExtractorOrigin(engine=result.engine, engine_version=result.engine_version)
    typed = (
        [(c, c.get("type") or "concept") for c in result.concepts]
        + [(d, "decision") for d in result.decisions]
        + [(q, "question") for q in result.questions]
    )
    for item, node_type in typed:
        title = str(item.get("title") or item.get("question") or "").strip()
        content = str(
            item.get("content") or item.get("rationale")
            or item.get("context") or "").strip()
        if not title:
            continue
        try:
            cid = _stage_candidate(
                store, origin,
                title=title,
                content=content,
                node_type=node_type,
                domains=list(item.get("domains") or []),
                source_digest=origin.source_digest(title, content),
                ttl_days=ttl_days,
            )
            staged.append(cid)
        except Exception as exc:
            # A rejected candidate (duplicate digest, bad type, oversize) must
            # not abort the batch — the queue is advisory by construction.
            log.debug("candidate not staged (%s): %s", type(exc).__name__, exc)
    if staged:
        log.info("staged %d candidate(s) from the %s engine for review "
                 "(source=%s)", len(staged), result.engine, source or "unknown")
    return staged
