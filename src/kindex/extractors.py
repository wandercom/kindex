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
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

from pydantic import BaseModel, ConfigDict, ValidationError

if TYPE_CHECKING:
    from .budget import BudgetLedger
    from .config import Config
    from .store import Store

from .privacy import protect_logger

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
        """Read a Store, CLI or MCP proposal without trusting a review code."""
        engine, version = candidate.get("engine"), candidate.get("engine_version")
        if isinstance(engine, str) and isinstance(version, str):
            return cls(engine=engine, engine_version=version)
        # Only staging can write a pending disposition. A reviewer's reason
        # (even a verbatim copy of an origin) is never proposer evidence.
        if candidate.get("status") == "pending" and candidate.get("disposition_code") is not None:
            return cls.decode(candidate["disposition_code"])
        return cls.decode(candidate.get("recorded_origin"))

    @classmethod
    def decode(cls, value: object) -> ExtractorOrigin | None:
        """Imported provenance can contain arbitrary text."""
        if not isinstance(value, str) or not value:
            return None
        try:
            return cls.model_validate_json(value)
        except ValidationError:
            return None

    def actor(self) -> str:
        """An additional proposing agent, separate from the verifier."""
        return _ORIGIN_LABEL + self.model_dump_json()

    def source_digest(self, title: str, content: str) -> str:
        # Unversioned engines already have stable source references in graphs.
        source = [self.engine]
        if self.engine_version:
            source.append(self.engine_version)
        source.extend((title, content))
        return hashlib.sha256(json.dumps(source).encode("utf-8")).hexdigest()


CANDIDATE_ORIGIN_PREFIX = "candidate_extractor_origin:"
_LEGACY_ORIGIN_PREFIX = "extractor_origin:"
_ORIGIN_LABEL = "Extractor: "


def get_extractor_origin(
    store: "Store", source_digest: str, *, candidate_id: str | None = None,
) -> ExtractorOrigin | None:
    """Resolve a candidate's source_digest or an accepted node's prov_source.

    Several proposals can cite the same source. Supply candidate_id to look
    up a specific proposal. After erasure the accepted node retains its ID
    and origin in extra. Private graph transfers keep the proposing agent
    in prov_who even when the reviewer replaces the reason.
    """
    match = "c.source_digest = ?"
    params = [CANDIDATE_ORIGIN_PREFIX, source_digest]
    if candidate_id is not None:
        match += " AND c.id = ?"
        params.append(candidate_id)
    for row in store.conn.execute(
        f"""SELECT c.*, m.value AS recorded_origin FROM capture_candidates AS c
             LEFT JOIN meta AS m ON m.key = ? || c.id WHERE {match}""", params,
    ):
        origin = ExtractorOrigin.from_candidate(dict(row))
        if origin is not None:
            return origin
    if candidate_id is None:
        # Early snapshots keyed an origin only by source. Keep it available
        # for source lookups without assigning it to any particular receipt.
        legacy = ExtractorOrigin.decode(store.get_meta(_LEGACY_ORIGIN_PREFIX + source_digest))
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
        origin = ExtractorOrigin.decode(stored)
        if (origin is None and accepted_id is None and isinstance(proposer, str)
                and proposer.startswith(_ORIGIN_LABEL)):
            origin = ExtractorOrigin.decode(proposer.removeprefix(_ORIGIN_LABEL))
        if origin is not None:
            return origin
    return None


def stage_candidates(store: "Store", result: ExtractionResult, *,
                     source: str = "", ttl_days: int | None = 30) -> list[str]:
    """Write an ExtractionResult into `capture_candidates`. Returns their ids.

    This library helper is separate from automatic Compact Hook capture. It
    deliberately cannot reach `nodes` or `edges`. Every candidate carries the
    engine and version that proposed it, so promotion can stamp provenance and
    an accepted candidate never passes for a human assertion.

    Live duplicates return the existing id and retain the first proposal's
    source digest. A duplicate with no recorded proposer logs a warning.
    Store, CLI JSON and MCP show expose engine and engine_version on the
    proposal. Use get_extractor_origin with the digest and candidate_id
    to resolve the same proposer after review.
    """
    from .store import SchemaMigrationError, Store, UnsupportedSchemaVersionError

    staged: list[str] = []
    origin = ExtractorOrigin(engine=result.engine, engine_version=result.engine_version)
    # Write-only sinks support the original add_capture_candidate signature.
    origin_args = {"extractor_origin": origin} if isinstance(store, Store) else {}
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
            changes = store.conn.total_changes if origin_args else None
            cid = store.add_capture_candidate(
                title=title,
                content=content,
                node_type=node_type,
                domains=list(item.get("domains") or []),
                source_digest=origin.source_digest(title, content),
                ttl_days=ttl_days,
                **origin_args,
            )
            staged.append(cid)
            # Only a no-op needs a read back. A duplicate can predate
            # attribution or come from manual capture.
            if changes is not None and store.conn.total_changes == changes:
                candidate = store.get_capture_candidate(cid)
                if (candidate and candidate["status"] in ("pending", "conflicted")
                        and candidate.get("engine") is None):
                    log.warning("Reused live capture %s without a recorded extractor origin", cid)
        except (SchemaMigrationError, UnsupportedSchemaVersionError) as exc:
            log.warning("Cannot initialize capture attribution: %s", exc)
        except (ValueError, TypeError, OverflowError, OSError, sqlite3.Error) as exc:
            # One invalid item must not abort the rest of the batch.
            log.debug("candidate not staged (%s): %s", type(exc).__name__, exc)
    if staged:
        log.info("staged %d candidate(s) from the %s engine for review "
                 "(source=%s)", len(staged), result.engine, source or "unknown")
    return staged
