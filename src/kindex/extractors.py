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
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

from pydantic import BaseModel, ConfigDict, ValidationError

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

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    engine: str
    engine_version: str

    @classmethod
    def from_candidate(cls, candidate: Mapping[str, object]) -> ExtractorOrigin | None:
        """Read a pending Store, CLI or MCP record, including on an older queue.

        Only staging sets the pending disposition. After review it is a
        reviewer-supplied code, not evidence of the proposing engine.
        """
        if candidate.get("status") != "pending":
            return None
        if candidate.get("disposition_code") is not None:
            return _read_origin(candidate["disposition_code"])
        # Earlier captures stored the two fields directly.
        engine, version = candidate.get("engine"), candidate.get("engine_version")
        if isinstance(engine, str) and isinstance(version, str):
            return cls(engine=engine, engine_version=version)
        return None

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
# v4 used one stamp for several different SELECT * shapes. Each v5 writer
# must agree with both the Store version and the actual candidate layout.
_INLINE_ORIGIN = "5-inline"
_STORED_ORIGIN = "5-stored"
_VIRTUAL_ORIGIN = "5-virtual"
_PROMOTE_TRIGGER = "promote_candidate_extractor_origin"
_ERASE_TRIGGER = "erase_candidate_extractor_origin"
_ORIGIN_TRIGGERS = {_PROMOTE_TRIGGER, _ERASE_TRIGGER}
_LEGACY_TRIGGERS = {"promote_extractor_origin", "erase_extractor_origin"}
_ORIGIN_MIGRATION_REQUIRED = "Extractor origin storage needs migration"


def _read_origin(value: object) -> ExtractorOrigin | None:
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
    # Only staging can set the pending disposition. Never interpret a
    # reviewer's rejection code as evidence. Older stores are readable
    # without migrating them or changing any outstanding replay receipts.
    inline = "CASE WHEN c.status = 'pending' THEN c.disposition_code END"
    if store.get_meta(_ORIGIN_SCHEMA) == _COLUMN_ORIGIN_VERSION:
        inline = """CASE WHEN c.engine IS NOT NULL AND c.engine_version IS NOT NULL
                         THEN json_object('engine', c.engine, 'engine_version', c.engine_version)
                    END"""
    match = "c.source_digest = ?"
    params = [_ORIGIN_PREFIX, source_digest]
    if candidate_id is not None:
        match += " AND c.id = ?"
        params.append(candidate_id)
    for recorded, proposed in store.conn.execute(
        f"""SELECT m.value, {inline} FROM capture_candidates AS c
             LEFT JOIN meta AS m ON m.key = ? || c.id WHERE {match}""", params,
    ):
        origin = _read_origin(recorded) or _read_origin(proposed)
        if origin is not None:
            return origin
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


def _migrate_column_origins(conn: sqlite3.Connection) -> None:
    """Retain v2 evidence by ID without invalidating legitimate replay receipts."""
    from .proposal_replay import _PAYLOAD_COLUMNS

    conn.execute(
        """INSERT OR IGNORE INTO meta(key, value)
           SELECT ? || id, json_object('engine', engine, 'engine_version', engine_version)
             FROM capture_candidates
            WHERE engine IS NOT NULL AND engine_version IS NOT NULL""",
        (_ORIGIN_PREFIX,),
    )

    # v2 put the origin outside replay's pre-read byte check. Only proposals
    # already over that limit need a counted copy. Touching any other pending
    # row would invalidate its previously issued receipt.
    columns = _PAYLOAD_COLUMNS["capture_candidates"].split() + list(ExtractorOrigin.model_fields)
    size = " + ".join(f"coalesce(length(CAST({name} AS BLOB)), 0)" for name in columns)
    conn.execute(
        f"""UPDATE capture_candidates
               SET disposition_code = json_object('engine', engine, 'engine_version', engine_version)
             WHERE status = 'pending' AND disposition_code IS NULL
               AND engine IS NOT NULL AND engine_version IS NOT NULL
               AND ({size}) > ?""",
        (256 * 1024,),
    )


def _create_origin_triggers(conn: sqlite3.Connection) -> None:
    """Review and erasure can run in a process that never imports this module."""
    # Review replaces the pending disposition. Move the original record
    # into the receipt registry in that same transaction, including when
    # the first review is a conflict and acceptance happens later.
    conn.execute(f"""
        CREATE TRIGGER {_PROMOTE_TRIGGER}
        AFTER UPDATE OF status ON capture_candidates
        WHEN OLD.status IN ('pending', 'conflicted') AND NEW.status != OLD.status
        BEGIN
            INSERT OR IGNORE INTO meta(key, value)
            SELECT '{_ORIGIN_PREFIX}' || OLD.id, OLD.disposition_code
             WHERE OLD.status = 'pending' AND CASE WHEN json_valid(OLD.disposition_code)
                 THEN json_type(OLD.disposition_code, '$.engine') = 'text'
                  AND json_type(OLD.disposition_code, '$.engine_version') = 'text' END;

            UPDATE nodes
               SET extra = json_set(extra, '$.extractor_origin', json(meta.value)),
                   prov_who = json_insert(prov_who, '$[#]', '{_ORIGIN_LABEL}' || meta.value)
              FROM meta
             WHERE NEW.status = 'accepted'
               AND meta.key = '{_ORIGIN_PREFIX}' || NEW.id
               AND nodes.id = NEW.created_node_id
               AND json_extract(nodes.extra, '$.capture_candidate_id') = NEW.id
               AND json_extract(nodes.extra, '$.payload_digest') = NEW.payload_digest
               AND nodes.prov_source = NEW.source_digest
               AND nodes.prov_activity = 'capture-review';
        END
    """)
    conn.execute(f"""
        CREATE TRIGGER {_ERASE_TRIGGER}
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


def _registered_origin_triggers(conn: sqlite3.Connection) -> set[str]:
    """Include source-keyed triggers from before the registry was versioned."""
    names = {row[0] for row in conn.execute(
        """SELECT name FROM sqlite_master
            WHERE type = 'trigger' AND tbl_name = 'capture_candidates'"""
    )}
    return names & (_ORIGIN_TRIGGERS | _LEGACY_TRIGGERS)


def _upgrade_origin_registry(conn: sqlite3.Connection, previous: str | None) -> None:
    """Apply changes to existing definitions and data only after a snapshot."""
    if previous == _COLUMN_ORIGIN_VERSION:
        _migrate_column_origins(conn)
    for name in _registered_origin_triggers(conn):
        conn.execute(f"DROP TRIGGER main.{name}")
    _create_origin_triggers(conn)

    # Replay hashes SELECT * including nulls. Even virtual fields would
    # invalidate outstanding receipts on a populated queue.
    if previous in (None, "1") and conn.execute(
        "SELECT 1 FROM capture_candidates LIMIT 1"
    ).fetchone() is None:
        for field in ExtractorOrigin.model_fields:
            conn.execute(f"""
                ALTER TABLE capture_candidates ADD COLUMN {field} TEXT
                GENERATED ALWAYS AS (
                    CASE WHEN status = 'pending' AND json_valid(disposition_code)
                         THEN json_extract(disposition_code, '$.{field}') END
                ) VIRTUAL
            """)


def _origin_layout(conn: sqlite3.Connection) -> str:
    """Identify both display fields before choosing how to write a proposal."""
    from .store import SchemaMigrationError

    columns = [row[0] for row in conn.execute(
        """SELECT hidden FROM pragma_table_xinfo('capture_candidates')
            WHERE name IN ('engine', 'engine_version')"""
    )]
    if not columns:
        return _INLINE_ORIGIN
    if columns == [0, 0]:  # Writable columns retained from v2.
        return _STORED_ORIGIN
    if columns == [2, 2]:  # Both computed on read.
        return _VIRTUAL_ORIGIN
    raise SchemaMigrationError("Inconsistent extractor origin columns")


def _writable_versions(layout: str, *, migrate: bool) -> tuple[str, ...]:
    """Registry versions that can handle an insert without any schema writes."""
    # v4 already has both current handlers. Changing just the version
    # would prevent another v4 writer from staging in the same queue.
    versions = (layout, "4")
    if not migrate:
        # v2 promotes from its writable columns, v3 from the pending record.
        # Both can still receive new proposals in their existing format.
        versions += (_COLUMN_ORIGIN_VERSION if layout == _STORED_ORIGIN else "3",)
    return versions


def _ensure_origin_registry(store: "Store") -> None:
    """Initialize a new registry or upgrade an older one on the first insert."""
    from .schema import SCHEMA_VERSION
    from .store import SchemaMigrationError, SchemaMigrationPending, UnsupportedSchemaVersionError

    if store.read_only:
        raise SchemaMigrationPending(_ORIGIN_MIGRATION_REQUIRED)
    with store._schema_migration_lock():
        if store.get_meta("schema_version") != str(SCHEMA_VERSION):
            raise SchemaMigrationPending("Store schema changed during extractor initialization")
        layout = _origin_layout(store.conn)
        version = store.get_meta(_ORIGIN_SCHEMA)
        if version in _writable_versions(layout, migrate=store._migrate):
            if _registered_origin_triggers(store.conn) != _ORIGIN_TRIGGERS:
                raise SchemaMigrationError("Incomplete extractor origin registry")
            return  # A concurrent first writer already initialized the registry.
        if version not in (None, "1", _COLUMN_ORIGIN_VERSION, "3"):
            raise UnsupportedSchemaVersionError("Unsupported extractor origin schema")

        snapshot = None
        if store._migrate:
            snapshot, reason = store._snapshot_schema_migration(SCHEMA_VERSION)
            reason += f" (extractor origin v{version or '0'} to v5)"
            store._record_schema_recovery_metadata(snapshot, reason)

        with store.conn as conn:
            conn.execute("BEGIN IMMEDIATE")
            if (store.get_meta("schema_version") != str(SCHEMA_VERSION)
                    or store.get_meta(_ORIGIN_SCHEMA) != version
                    or _origin_layout(conn) != layout):
                raise SchemaMigrationPending("Schema changed during extractor initialization")
            if snapshot is not None:
                _upgrade_origin_registry(conn, version)
            else:
                # A migration-disabled writer can initialize inline storage
                # on a current Store, but must never upgrade existing handlers.
                if (version is not None or layout != _INLINE_ORIGIN
                        or _registered_origin_triggers(conn)):
                    raise SchemaMigrationPending(_ORIGIN_MIGRATION_REQUIRED)
                _create_origin_triggers(conn)
            conn.execute(
                """INSERT INTO meta(key, value) VALUES (?, ?)
                   ON CONFLICT(key) DO UPDATE SET value = excluded.value""",
                (_ORIGIN_SCHEMA, _origin_layout(conn)),
            )
        if snapshot is not None:
            store._record_schema_migration_snapshot(snapshot, reason)


@contextmanager
def _on_candidate_insert(store: "Store", digest: str, origin: ExtractorOrigin):
    """Bind origin and check writer compatibility in the actual INSERT transaction."""
    from .schema import SCHEMA_VERSION

    # SQLite trigger definitions cannot bind parameters. Quote both literals
    # with SQLite, and keep this trigger local to the one staging call.
    conn = store.conn
    source, value = conn.execute(
        "SELECT quote(?), quote(?)", (digest, redact_serialized(origin.model_dump_json()))
    ).fetchone()
    layout = _origin_layout(conn)
    versions = ", ".join(
        f"'{v}'" for v in _writable_versions(layout, migrate=store._migrate)
    )
    # Only v2 queues already have writable projections. Do not add any.
    legacy_projection = ""
    if layout == _STORED_ORIGIN:
        legacy_projection = """
            UPDATE capture_candidates
               SET engine = json_extract(disposition_code, '$.engine'),
                   engine_version = json_extract(disposition_code, '$.engine_version')
             WHERE id = NEW.id;"""
    # Check both handlers under Store's write lock. A version stamp alone
    # cannot ensure that another process will record the origin at review.
    # Replay counts the pending disposition. A duplicate never fires this
    # trigger or replaces the first proposer.
    conn.execute(f"""
        CREATE TEMP TRIGGER stage_extractor_origin
        AFTER INSERT ON main.capture_candidates
        WHEN NEW.source_digest = {source}
        BEGIN
            SELECT RAISE(ABORT, '{_ORIGIN_MIGRATION_REQUIRED}')
             WHERE NOT EXISTS (
                 SELECT 1 FROM meta WHERE key = '{_ORIGIN_SCHEMA}' AND value IN ({versions})
             ) OR NOT EXISTS (
                 SELECT 1 FROM meta WHERE key = 'schema_version' AND value = '{SCHEMA_VERSION}'
             ) OR (
                 SELECT count(*) FROM main.sqlite_master
                  WHERE type = 'trigger' AND tbl_name = 'capture_candidates'
                    AND name IN ('{_PROMOTE_TRIGGER}', '{_ERASE_TRIGGER}')
             ) <> 2;
            UPDATE capture_candidates SET disposition_code = {value} WHERE id = NEW.id;
            {legacy_projection}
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

    def insert() -> tuple[str, bool]:
        conn = store.conn
        with _on_candidate_insert(store, payload["source_digest"], origin):
            changes = conn.total_changes
            candidate_id = store.add_capture_candidate(**payload)
            return candidate_id, conn.total_changes != changes

    try:
        candidate_id, inserted = insert()
    except sqlite3.IntegrityError as exc:
        if str(exc) != _ORIGIN_MIGRATION_REQUIRED:
            raise
        # Store rolled back a genuine insert. Invalid submissions and live
        # duplicates never need a snapshot. Retry using the committed layout,
        # which another writer may have initialized while we waited.
        _ensure_origin_registry(store)
        candidate_id, inserted = insert()

    if not inserted:
        # Pre-attribution writers submit the same shape as manual captures.
        # There is no evidence that this caller was the first proposer.
        existing = store.get_capture_candidate(candidate_id)
        if (existing and ExtractorOrigin.from_candidate(existing) is None
                and not store.get_meta(_ORIGIN_PREFIX + candidate_id)):
            log.warning("Reused live capture %s without a recorded extractor origin",
                        candidate_id)
    return candidate_id


def stage_candidates(store: "Store", result: ExtractionResult, *,
                     source: str = "", ttl_days: int | None = 30) -> list[str]:
    """Write an ExtractionResult into `capture_candidates`. Returns their ids.

    This library helper is separate from automatic Compact Hook capture. It
    deliberately cannot reach `nodes` or `edges`. Every candidate carries the
    engine and version that proposed it, so promotion can stamp provenance and
    an accepted candidate never passes for a human assertion.

    Live duplicates return the existing id and retain the first proposal's
    source digest. A duplicate with no recorded proposer logs a warning.
    Use get_extractor_origin with the digest and candidate_id to resolve
    the proposer before or after review. While pending, the origin is JSON
    in disposition_code. ExtractorOrigin.from_candidate reads this from
    any connection, including CLI JSON and MCP show.
    Empty queues initialized with migrations enabled also expose engine
    and engine_version as computed fields. Populated queues keep their
    row shape for outstanding replay receipts.

    The first migration takes a recovery snapshot or leaves the proposal
    unstaged. On a current Store with migrate=False, a new registry uses
    the existing candidate fields and only installs review/erase triggers.
    Compatible registries keep their version when migrations are disabled.
    """
    from .store import SchemaMigrationError, UnsupportedSchemaVersionError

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
        except (SchemaMigrationError, UnsupportedSchemaVersionError) as exc:
            log.warning("Cannot initialize capture attribution: %s", exc)
        except (ValueError, TypeError, OverflowError, OSError, sqlite3.Error) as exc:
            # One invalid item must not abort the rest of the batch.
            log.debug("candidate not staged (%s): %s", type(exc).__name__, exc)
    if staged:
        log.info("staged %d candidate(s) from the %s engine for review "
                 "(source=%s)", len(staged), result.engine, source or "unknown")
    return staged
