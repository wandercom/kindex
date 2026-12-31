"""Offline, source-supported retrieval metadata; never answer evidence.

The extractive generator selects entry points already present in a source. It
does not infer synonyms, anticipate questions, or claim human memory benefits.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import sqlite3
import unicodedata
from datetime import datetime, timezone
from typing import Callable, Literal

from pydantic import BaseModel, Field, model_validator

from .privacy import protect_logger

_log = protect_logger(logging.getLogger(__name__))
GENERATOR_VERSION = "extractive-v1"
_SOURCE_DEFAULTS = {
    "id": "", "type": "concept", "title": "", "content": "", "aka": "",
    "intent": "", "prov_who": "", "prov_when": "", "prov_activity": "",
    "prov_why": "", "prov_source": "", "verified_at": None,
    "verified_by": None, "prov_method": None, "valid_at": None,
    "invalid_at": None, "referent": None, "asserted_at": None,
    "true_of": None, "standing": "unruled", "domains": "", "status": "active",
    "audience": "private", "created_at": "", "extra": {},
}
_JSON_FIELDS = {"aka", "domains", "prov_who", "extra", "referent"}
_RETIRED = {"archived", "superseded"}
# FTS5 unicode61 includes private-use characters (Co) in words.
_WORD_CHAR = r"\w\ue000-\uf8ff\U000f0000-\U000ffffd\U00100000-\U0010fffd"
# Only these combining marks are ignored within a unicode61 token.
# Others (e.g. U+0338) separate independent OR terms.
_DIACRITICS = (r"\u0300-\u0304\u0306-\u030c\u030f\u0311\u031b"
               r"\u0323-\u0328\u032d\u032e\u0330\u0331")
_LIGATURE = re.compile(r"[\u0587\ufb00-\ufb06\ufb13-\ufb17]")
_SHARP_S = re.compile("[ßẞ]")
_LIGATURE_WORD = re.compile(rf"[{_WORD_CHAR}][{_WORD_CHAR}{_DIACRITICS}]*")
_MARKED_WORD = re.compile(rf"\w[\w{_DIACRITICS}]*")
# Within a span containing both a ligature and sharp s, retain private-use
# characters between the first and last letters, but allow outer bullets to drop.
_LIGATURE_CORE = re.compile(rf"\w.*\w[{_DIACRITICS}]*")
_PLAIN_WORD = re.compile(r"\w+")
_MAX_QUERY_TERMS = 32
_MAX_QUERY_SPAN = 240  # Maximum length of a cue.


class RecallCue(BaseModel):
    """Framing plus an exact, separately located supporting source span."""

    kind: Literal["alias", "problem", "context"]
    origin: Literal["source_alias", "generated"]
    text: str = Field(min_length=1, max_length=240)
    support_field: Literal["title", "content", "aka"]
    support_start: int = Field(ge=0, strict=True)
    support_end: int = Field(gt=0, strict=True)

    @model_validator(mode="after")
    def nonempty_span(self):
        if self.support_end <= self.support_start:
            raise ValueError("Cue support must be a nonempty source span")
        return self


def source_fingerprint(node: dict) -> str:
    """Hash the persisted source view, excluding usage and retrieval fields."""
    view = {}
    for field, default in _SOURCE_DEFAULTS.items():
        value = node.get(field, default)
        if field in _JSON_FIELDS and isinstance(value, str):
            try:
                value = json.loads(value)
            except ValueError:
                pass  # Store.peek_node preserves a legacy non-JSON string too.
        view[field] = value
    if "scope" in node:
        view["scope"] = node["scope"]
    canonical = json.dumps(view, sort_keys=True, ensure_ascii=False,
                           separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _source_text(node: dict, field: str) -> str:
    value = node.get(field) or ""
    if field == "aka" and isinstance(value, list):
        return "\n".join(value) if all(isinstance(v, str) for v in value) else ""
    return value if isinstance(value, str) else ""


def generate_cues(node: dict) -> list[RecallCue]:
    """Select at most three distinct, intact source spans, without a provider."""
    cues: list[RecallCue] = []
    seen: set[str] = set()
    has_problem = False

    def add(field: str, start: int, end: int, kind: str, origin: str) -> None:
        nonlocal has_problem
        span = _source_text(node, field)[start:end]
        key = " ".join(span.casefold().split()).rstrip(".!?")
        prefix = "" if origin == "source_alias" else f"{kind.title()}: "
        if not key or key in seen or len(prefix) + len(span) > 240:
            return
        # An alias can display the framed span, but the span still counts
        # for deduplication and determines how later passages are framed.
        seen.add(key)
        if kind == "problem":
            has_problem = True
        text = prefix + span
        if any(cue.text == text for cue in cues):
            return
        cues.append(RecallCue(kind=kind, origin=origin, text=text,
                              support_field=field, support_start=start,
                              support_end=end))

    aliases = _source_text(node, "aka")
    for match in re.finditer(r"[^\n]+", aliases):
        raw = match.group()
        start = match.start() + len(raw) - len(raw.lstrip())
        add("aka", start, match.end() - (len(raw) - len(raw.rstrip())),
            "alias", "source_alias")
        if cues:
            break

    title = _source_text(node, "title")
    add("title", len(title) - len(title.lstrip()), len(title.rstrip()),
        "problem", "generated")
    content = _source_text(node, "content")
    inspected = content[:12000]
    for match in re.finditer(r"[^\n]+", inspected):
        if len(cues) >= 3:
            break
        # Keep passages intact, including decimals, addresses and abbreviations.
        # A content cutoff must not turn a partial passage into a cue. Long
        # passages are omitted by add's text bound rather than summarized.
        if (match.end() == 12000 and len(content) > 12000
                and content[12000] != "\n"):
            continue
        raw = match.group()
        start = match.start() + len(raw) - len(raw.lstrip())
        end = match.end() - (len(raw) - len(raw.rstrip()))
        kind = "context" if has_problem else "problem"
        add("content", start, end, kind, "generated")
    return cues


def _limit(value: int, maximum: int) -> int:
    if type(value) is not int or not 1 <= value <= maximum:
        raise ValueError(f"limit must be an integer from 1 to {maximum}")
    return value


def _supported_text(node: dict, cues: list[RecallCue]) -> str:
    # Index source wording only. Shared generated labels carry no recall signal.
    return "\n".join(_source_text(node, c.support_field)[c.support_start:c.support_end]
                     for c in cues)


def build_cues(store, *, node_ids: list[str] | None = None, limit: int = 100) -> dict:
    """Explicit bounded build, publishing each source with a fingerprint CAS."""
    _limit(limit, 1000)
    if node_ids is not None:
        if (not isinstance(node_ids, list) or len(node_ids) > 1000
                or any(not isinstance(n, str) or not n.strip() for n in node_ids)):
            raise ValueError("node_ids must be at most 1000 nonempty strings")
        selected = list(dict.fromkeys(node_ids))[:limit]
    else:
        selected = [row[0] for row in store.conn.execute(
            "SELECT id FROM nodes WHERE status NOT IN ('archived', 'superseded') "
            "ORDER BY id LIMIT ?", (limit,))]
    counts = dict.fromkeys(("selected", "built", "unchanged", "missing", "stale", "skipped"), 0)
    counts["selected"] = len(selected)
    for source_id in selected:
        source = store.peek_node(source_id)
        if source is None:
            counts["missing"] += 1
            continue
        if source.get("status") in _RETIRED:
            counts["skipped"] += 1
            continue
        digest = source_fingerprint(source)
        cues = generate_cues(source)
        encoded = json.dumps([c.model_dump() for c in cues], ensure_ascii=False,
                             sort_keys=True, separators=(",", ":"))
        indexed = _supported_text(source, cues)
        conn = store.conn
        conn.execute("BEGIN IMMEDIATE")
        try:
            current = store.peek_node(source_id)
            if current is None or source_fingerprint(current) != digest:
                counts["stale"] += 1
                conn.rollback()
                continue
            previous = conn.execute(
                "SELECT source_hash, generator_version, cues_json FROM recall_cue_sets "
                "WHERE source_id = ?", (source_id,)).fetchone()
            fts = conn.execute(
                "SELECT text FROM recall_cues_fts WHERE source_id = ?", (source_id,)).fetchall()
            if (previous and previous["source_hash"] == digest
                    and previous["generator_version"] == GENERATOR_VERSION
                    and previous["cues_json"] == encoded
                    and len(fts) == 1 and fts[0]["text"] == indexed):
                counts["unchanged"] += 1
                conn.rollback()
                continue
            conn.execute(
                "INSERT INTO recall_cue_sets "
                "(source_id, source_hash, generator_version, generated_at, cues_json) "
                "VALUES (?, ?, ?, ?, ?) ON CONFLICT(source_id) DO UPDATE SET "
                "source_hash=excluded.source_hash, generator_version=excluded.generator_version, "
                "generated_at=excluded.generated_at, cues_json=excluded.cues_json",
                (source_id, digest, GENERATOR_VERSION,
                 datetime.now(timezone.utc).isoformat(), encoded))
            conn.execute("DELETE FROM recall_cues_fts WHERE source_id = ?", (source_id,))
            conn.execute("INSERT INTO recall_cues_fts(source_id, text) VALUES (?, ?)",
                         (source_id, indexed))
            conn.commit()
            counts["built"] += 1
        except BaseException:
            conn.rollback()
            raise
    return counts


def _term_key(word: str) -> str:
    """Merge simple case equivalents (µ and μ) without expanding ﬁ or ß."""
    return "".join(folded if len(folded := char.casefold()) == 1 else char.lower()
                   for char in word)


def _intact_word(match: re.Match[str], *, include_words: bool) -> str:
    """Extend across possible indexed symbols without crossing punctuation."""
    def adjoining(char: str) -> bool:
        category = unicodedata.category(char)
        if char.isalnum() or category == "Co":
            return include_words
        # unicode61 can index Weiß🤍Blau as one word, but a dash ends it.
        return not (char.isascii() or char.isspace() or category.startswith("P"))

    text = match.string
    start, end = match.span()
    while end - start <= _MAX_QUERY_SPAN:
        if start and adjoining(text[start - 1]):
            start -= 1
        elif end < len(text) and adjoining(text[end]):
            end += 1
        else:
            return text[start:end]
    return match[0]


def _mixed_words(query: str):
    """Pair budgeted OR terms with the sharp-s spellings they support."""
    for match in _LIGATURE_WORD.finditer(query):
        span = match[0]
        if not _SHARP_S.search(span):
            if _LIGATURE.search(span):
                yield span, ()
            else:
                for part in _PLAIN_WORD.finditer(span):
                    yield part[0], ()
            continue

        # Keep a symbol between letters, symbols at the word boundary and
        # the original span (including any private-use bullet) independently.
        run = _intact_word(match, include_words=True)
        attached = _intact_word(match, include_words=False)
        if _LIGATURE.search(span):
            for core in _LIGATURE_CORE.finditer(span):
                yield core[0], (run, attached, span, core[0])
            continue

        # Combining marks split the same plain OR terms in either spelling.
        # Associate the joined spelling with the first term only.
        for core in _MARKED_WORD.finditer(span):
            word = core[0]
            spellings = (run, attached, span, word) if _SHARP_S.search(word) else ()
            for part in _PLAIN_WORD.finditer(word):
                yield part[0], spellings
                spellings = ()


def _folded_key(word: str) -> str:
    # Case folding İ adds a combining dot that unicode61 ignores. It must
    # not make the same word consume a second slot in the folded search.
    return word.casefold().replace("i\u0307", "i")


def _sharp_s_groups(query: str) -> list[list[str]]:
    """Reserve priority for sharp-s hits, counting Weiß and Weiss as one word."""
    folded: dict[str, str] = {}
    runs: dict[str, str] = {}
    attached: dict[str, str] = {}
    intact: dict[str, str] = {}
    exact: dict[str, str] = {}
    expanded_context: dict[str, str] = {}

    def remember(group: dict[str, str], spelling: str) -> None:
        if len(group) < _MAX_QUERY_TERMS:
            group.setdefault(_term_key(spelling), spelling)

    for word, spellings in _mixed_words(query):
        key = _folded_key(word)
        if len(folded) == _MAX_QUERY_TERMS and key not in folded:
            break
        folded.setdefault(key, word)
        if spellings:
            run, adjacent, span, original = spellings
            if run != adjacent:
                remember(runs, run)
            if adjacent != span:
                remember(attached, adjacent)
            if span != original and len(span) <= _MAX_QUERY_SPAN:
                remember(intact, span)
            remember(exact, original)
        elif len(key) != len(word) and not _SHARP_S.search(word):
            # Preserve ligatures and Greek ΐ. A sharp-s fragment after a
            # combining mark already has its original spelling above.
            spelling = _term_key(word)
            if spelling != key and len(expanded_context) < _MAX_QUERY_TERMS:
                expanded_context.setdefault(spelling, word)

    # Keep the original ligature search with its surrounding words for BM25.
    # A context-only hit must not compete with an exact sharp-s hit.
    context = list(expanded_context.values())
    if any(_LIGATURE.search(word) for word in context):
        expanded = {_folded_key(word) for word in (*exact.values(), *context)}
        context.extend(word for key, word in folded.items() if key not in expanded)
    originals = [list(group.values()) for group in (runs, attached, intact, exact)]
    fallbacks = []
    seen = set(folded)
    for group in originals:
        keys = dict.fromkeys(_folded_key(term) for term in group)
        fallbacks.append([key for key in keys if key not in seen])
        seen.update(keys)
    return [*originals, context[:_MAX_QUERY_TERMS], list(folded), *fallbacks]


def _cue_searches(query: str) -> list[str]:
    """Prepare disjoint FTS5 expressions in descending spelling priority."""
    has_sharp_s = _SHARP_S.search(query)
    has_ligature = _LIGATURE.search(query)
    if has_sharp_s:
        groups = _sharp_s_groups(query)
    else:
        words = ((word for word, _ in _mixed_words(query)) if has_ligature else
                 (match[0] for match in _PLAIN_WORD.finditer(query.casefold())))
        # Send the first spelling to FTS5 unchanged.
        distinct: dict[str, str] = {}
        for word in words:
            key = _term_key(word) if has_ligature else word
            distinct.setdefault(key, word)
            if len(distinct) == _MAX_QUERY_TERMS:
                break
        tokens = list(distinct.values())
        groups = [tokens]
        if has_ligature:
            normalized = _LIGATURE_WORD.findall(" ".join(tokens).casefold())
            groups.append([term for term in dict.fromkeys(normalized)
                           if _term_key(term) not in distinct][:_MAX_QUERY_TERMS])

    # Prefer the complete phrase over a BM25 hit on a shared word. The
    # regex can omit indexed symbols even when it finds just one word.
    if (has_sharp_s or has_ligature) and len(query) <= _MAX_QUERY_SPAN:
        # NUL separates indexed words but terminates the FTS5 MATCH expression.
        phrase = [query.replace("\x00", " ")]
        if phrase not in groups:
            groups.insert(0, phrase)

    searches = []
    previous = []
    for terms in groups:
        if not terms:
            continue
        match = " OR ".join('"' + term.replace('"', '""') + '"' for term in terms)
        # Each earlier search is exhausted before the next one starts. Exclude
        # its matches so rejected rows cannot use the refill budget twice.
        searches.append(f"({match}) NOT ({' OR '.join(previous)})" if previous else match)
        previous.append(match)
    return searches


def cue_candidates(store, query: str, *, limit: int = 20,
                   node_filter: Callable[[dict], bool] | None = None) -> list[tuple[str, float]]:
    """Rank unique current sources, with bounded refill after source admission."""
    _limit(limit, 100)
    searches = _cue_searches(query)

    def matching_rows(expression: str, budget: int):
        return store.conn.execute(
            "SELECT f.source_id, s.source_hash, s.generator_version, bm25(recall_cues_fts) AS score "
            "FROM recall_cues_fts AS f JOIN recall_cue_sets AS s ON s.source_id=f.source_id "
            "WHERE recall_cues_fts MATCH ? ORDER BY score, f.source_id LIMIT ?",
            (expression, budget))

    try:
        found: list[tuple[str, float]] = []
        seen: set[str] = set()
        budget = 4096
        for expression in searches:
            if not budget:
                break
            for row in matching_rows(expression, budget):
                budget -= 1
                source_id = row["source_id"]
                if source_id in seen:
                    continue
                seen.add(source_id)
                source = store.peek_node(source_id)
                if (source is None or source.get("status") in _RETIRED
                        or row["generator_version"] != GENERATOR_VERSION
                        or source_fingerprint(source) != row["source_hash"]
                        or (node_filter is not None and not node_filter(source))):
                    continue
                # BM25 is used for order; reciprocal accepted rank is finite and positive.
                found.append((source_id, 1.0 / (len(found) + 1)))
                if len(found) >= limit:
                    return found
        return found
    except (sqlite3.Error, ValueError, TypeError, KeyError):
        _log.warning("Recall cue retrieval unavailable; ordinary retrieval retained")
        return []


def cue_status(store) -> dict:
    """Stored set/cue counts; validity is checked against the source on recall."""
    row = store.conn.execute(
        "SELECT COUNT(*) AS sets, COALESCE(SUM(json_array_length(cues_json)), 0) AS cues "
        "FROM recall_cue_sets").fetchone()
    return {"sets": int(row["sets"]), "cues": int(row["cues"])}
