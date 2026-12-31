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
_ORIGIN_MIGRATION_REQUIRED = "Extractor origin storage needs migration"


def get_extractor_origin(
    store: "Store", source_digest: str, *, candidate_id: str | None = None,
) -> ExtractorOrigin | None:
    """Resolve a candidate's source_digest or an accepted node's prov_source.

    Several proposals can cite the same source. Supply candidate_id to look
    up a specific proposal. After erasure the accepted node retains its ID
    and origin in extra. Private graph transfers filter custom extra fields
    but preserve the provenance line for lookup by digest.
    """
    row = store.conn.execute(
        """SELECT m.value FROM capture_candidates AS c
             JOIN meta AS m ON m.key = ? || c.id
            WHERE c.source_digest = ? AND (? IS NULL OR c.id = ?) LIMIT 1""",
        (_ORIGIN_PREFIX, source_digest, candidate_id, candidate_id),
    ).fetchone()
    if row is not None:
        return ExtractorOrigin.model_validate_json(row[0])
    if candidate_id is None:
        # Early snapshots keyed an origin only by source. Keep it available
        # for source lookups without assigning it to any particular receipt.
        legacy = store.get_meta(_LEGACY_ORIGIN_PREFIX + source_digest)
        if legacy is not None:
            return ExtractorOrigin.model_validate_json(legacy)
    for stored, reason, accepted_id in store.conn.execute(
        """SELECT CASE WHEN json_valid(extra)
                       THEN json_extract(extra, '$.extractor_origin') END, prov_why,
                  CASE WHEN json_valid(extra)
                       THEN json_extract(extra, '$.capture_candidate_id') END
             FROM nodes WHERE prov_source = ? AND prov_activity = 'capture-review'""",
        (source_digest,),
    ):
        if candidate_id is not None and accepted_id != candidate_id:
            continue
        # A reviewer can edit the reason or append notes after the JSON line.
        transferred = (reason or "").partition("\n" + _ORIGIN_LABEL)[2]
        for payload in (stored, transferred.partition("\n")[0]):
            if not payload:
                continue
            try:
                return ExtractorOrigin.model_validate_json(payload)
            except ValidationError:
                continue  # Imported provenance can contain arbitrary text.
    return None


def _migrate_origin_v1(conn: sqlite3.Connection) -> None:
    """Review and erasure can run in a process that never imports this module."""
    # Replace both unversioned drafts atomically. A legacy source record can
    # still be read and erased, but cannot identify a particular proposal.
    for name in ("promote_extractor_origin", "erase_extractor_origin",
                 "promote_candidate_extractor_origin", "erase_candidate_extractor_origin"):
        conn.execute(f"DROP TRIGGER IF EXISTS main.{name}")
    conn.execute(f"""
        CREATE TRIGGER promote_candidate_extractor_origin
        AFTER UPDATE OF status ON capture_candidates
        WHEN NEW.status = 'accepted' AND OLD.status IN ('pending', 'conflicted')
        BEGIN
            UPDATE nodes
               SET extra = json_set(extra, '$.extractor_origin', json(meta.value)),
                   prov_why = prov_why || char(10) || '{_ORIGIN_LABEL}' || meta.value
              FROM meta
             WHERE meta.key = '{_ORIGIN_PREFIX}' || NEW.id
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
    conn.execute("INSERT INTO meta(key, value) VALUES (?, '1')", (_ORIGIN_SCHEMA,))


def _migrate_origin_schema(store: "Store") -> None:
    """Version the optional origin registry separately from the unchanged core tables."""
    from .schema import SCHEMA_VERSION
    from .store import SchemaMigrationPending, UnsupportedSchemaVersionError

    if store.read_only or not store._migrate:
        raise SchemaMigrationPending(_ORIGIN_MIGRATION_REQUIRED)
    with store._schema_migration_lock():
        version = store.get_meta(_ORIGIN_SCHEMA)
        if version == "1":
            return  # A concurrent first writer already migrated.
        if version is not None:
            raise UnsupportedSchemaVersionError("Unsupported extractor origin schema")

        snapshot, reason = store._snapshot_schema_migration(SCHEMA_VERSION)
        reason += " (extractor origin v0 to v1)"
        store._record_schema_recovery_metadata(snapshot, reason)
        with store.conn as conn:
            conn.execute("BEGIN IMMEDIATE")
            _migrate_origin_v1(conn)
        store._record_schema_migration_snapshot(snapshot, reason)


def _stage_candidate(store: "Store", origin: ExtractorOrigin, **payload) -> str:
    """Bind an origin only on a new insert, in Store's own transaction."""
    from .store import Store

    if not isinstance(store, Store):
        # Lightweight candidate sinks only implement add_capture_candidate.
        return store.add_capture_candidate(**payload)

    conn = store.conn
    # SQLite trigger definitions cannot bind parameters. Let SQLite quote both
    # values and keep them local to this one call, even with an open read cursor.
    digest, value = conn.execute(
        "SELECT quote(?), quote(?)",
        (payload["source_digest"], redact_serialized(origin.model_dump_json())),
    ).fetchone()
    conn.execute(f"""
        CREATE TEMP TRIGGER stage_extractor_origin
        AFTER INSERT ON main.capture_candidates
        WHEN NEW.source_digest = {digest}
        BEGIN
            SELECT RAISE(ABORT, '{_ORIGIN_MIGRATION_REQUIRED}')
             WHERE NOT EXISTS (
                 SELECT 1 FROM meta WHERE key = '{_ORIGIN_SCHEMA}' AND value = '1'
             );
            INSERT INTO meta(key, value) VALUES ('{_ORIGIN_PREFIX}' || NEW.id, {value});
        END
    """)
    try:
        try:
            return store.add_capture_candidate(**payload)
        except sqlite3.IntegrityError as exc:
            if str(exc) != _ORIGIN_MIGRATION_REQUIRED:
                raise
        # Only an actual insert needs the registry. Store has rolled back that
        # first attempt, so migrate under its normal lock and retry once.
        # Validation failures and live duplicates never request a migration.
        _migrate_origin_schema(store)
        return store.add_capture_candidate(**payload)
    finally:
        conn.execute("DROP TRIGGER temp.stage_extractor_origin")


def stage_candidates(store: "Store", result: ExtractionResult, *,
                     source: str = "", ttl_days: int | None = 30) -> list[str]:
    """Write an ExtractionResult into `capture_candidates`. Returns their ids.

    This library helper is separate from automatic Compact Hook capture. It
    deliberately cannot reach `nodes` or `edges`. Every candidate carries the
    engine and version that proposed it, so promotion can stamp provenance and
    an accepted candidate never passes for a human assertion.

    Live duplicates return the existing id and retain the first proposal's
    source digest. Use get_extractor_origin with the digest and candidate_id
    to resolve the proposing engine before or after review.

    The first new proposal initializes the origin registry with a recovery
    snapshot. If that migration cannot run, the proposal is left unstaged.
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
