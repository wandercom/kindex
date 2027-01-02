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
from functools import lru_cache
from itertools import groupby
from typing import Callable, Iterable, Literal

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
_PRIVATE_USE = r"\ue000-\uf8ff\U000f0000-\U000ffffd\U00100000-\U0010fffd"
_WORD_CHAR = rf"\w{_PRIVATE_USE}"
_OUTER_MARKERS = re.compile(rf"^[{_PRIVATE_USE}]+|[{_PRIVATE_USE}]+$")
# Only these combining marks are ignored within a unicode61 token.
# Others (e.g. U+0338) separate independent OR terms.
_DIACRITICS = (r"\u0300-\u0304\u0306-\u030c\u030f\u0311\u031b"
               r"\u0323-\u0328\u032d\u032e\u0330\u0331")
_LIGATURE = re.compile(r"[\u0587\ufb00-\ufb06\ufb13-\ufb17]")
_SHARP_S = re.compile("[ßẞ]")
_LIGATURE_WORD = re.compile(rf"[{_WORD_CHAR}][{_WORD_CHAR}{_DIACRITICS}]*")
# A combining Greek iota becomes a letter on folding. Keep it in the span
# until we can determine the plain OR terms from the folded spelling.
_FOLDABLE = r"\w\u0345"
_FOLDABLE_WORD = re.compile(rf"[{_FOLDABLE}]+")
_MARKED_WORD = re.compile(rf"[{_FOLDABLE}][{_FOLDABLE}{_DIACRITICS}]*")
_SHARP_SPAN = re.compile(rf"[{_FOLDABLE}{_PRIVATE_USE}][{_FOLDABLE}{_PRIVATE_USE}{_DIACRITICS}]*")
# Within a span containing both a ligature and sharp s, retain private-use
# characters between the first and last letters, but allow outer bullets to drop.
_LIGATURE_CORE = re.compile(rf"\w.*\w[{_DIACRITICS}]*")
_PLAIN_WORD = re.compile(r"\w+")
_MAX_QUERY_TERMS = 32
_MAX_QUERY_SPAN = 240  # Maximum length of a cue.
# Bound extra literal spellings separately from the distinct query terms.
_MAX_SHARP_VARIANTS = _MAX_QUERY_TERMS * _MAX_QUERY_TERMS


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


def _intact_word(match: re.Match[str], adjoining: Callable[[str], bool]) -> str:
    """Extend across adjoining characters within the cue length limit."""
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
    """Keep unicode61 spans intact only where a ligature needs them."""
    for match in _LIGATURE_WORD.finditer(query):
        if _LIGATURE.search(match[0]):
            yield match
        else:
            # Pasted bullets and combining marks still separate ordinary OR terms.
            yield from _PLAIN_WORD.finditer(query, *match.span())


def _spelling_key(word: str, has_ligature: bool) -> str:
    """Share a slot for Weiß and Weiss, but keep ﬁlm and film distinct."""
    return _term_key(word).replace("ß", "ss") if has_ligature else word.casefold()


def _sharp_s_terms(query: str, has_ligature: bool):
    """Yield each OR term's source offset, original spelling and budget key."""
    if has_ligature:
        # Mixed queries split the original text. Folding first would charge
        # two slots for a single context word such as İstanbul.
        for match in _mixed_words(query):
            word = match[0]
            if _SHARP_S.search(word) and _LIGATURE.search(word):
                word = _LIGATURE_CORE.search(word)[0]
            yield match.start(), word, _spelling_key(word, has_ligature)
        return

    for match in _FOLDABLE_WORD.finditer(query):
        word = match[0]
        folded = word.casefold()
        if _PLAIN_WORD.fullmatch(folded):
            yield match.start(), word, folded
            continue
        # A folded offset isn't a source offset when ß becomes ss or İ
        # introduces a combining dot.
        offsets = [i for i, char in enumerate(word) for _ in char.casefold()]
        sharp = _SHARP_S.search(word)
        for part in _PLAIN_WORD.finditer(folded):
            start = offsets[part.start()]
            # Only the last part can offer the whole context word to BM25.
            # Sharp-s parts each retain their own exact spelling.
            original = word
            if sharp or _PLAIN_WORD.search(folded, part.end()):
                original = word[start:offsets[part.end() - 1] + 1]
            yield match.start() + start, original, part[0]


class _SearchGroup(BaseModel):
    """Require a spelling, score its context and optionally prefer literal neighbors."""

    terms: list[str]
    context: tuple[str, ...] = ()
    preferred_context: tuple[str, ...] = ()


def _sharp_s_groups(query: str, has_ligature: bool) -> list[_SearchGroup]:
    """Use the cue index's tokenizer for symbol boundaries and case variants."""
    probe = None

    @lru_cache(maxsize=_MAX_QUERY_SPAN)
    def indexed_char(char: str) -> str | None:
        """Return the spelling inside a unicode61 word, or None for a separator."""
        nonlocal probe
        if char.isascii() or _SHARP_S.fullmatch(char):
            return char.lower() if char.isalnum() else None
        if char.isspace():
            return None
        if probe is None:
            probe = sqlite3.connect(":memory:")
            probe.execute("CREATE VIRTUAL TABLE words USING fts5(text)")
            probe.execute("CREATE VIRTUAL TABLE tokens USING fts5vocab(words, 'row')")
        # The surrounding letters distinguish a separator (two tokens) from
        # an ignored combining mark (one token, "ab"). Never write to the store.
        probe.execute("INSERT OR REPLACE INTO words(rowid, text) VALUES (1, ?)", (f"a{char}b",))
        terms = [row[0] for row in probe.execute("SELECT term FROM tokens")]
        return terms[0][1:-1] if len(terms) == 1 else None

    try:
        return _group_spellings(query, has_ligature, indexed_char)
    finally:
        if probe is not None:
            probe.close()


def _word_parts(query: str, indexed_char: Callable[[str], str | None]):
    """Yield each sharp-s identifier's indexed words and source spellings."""
    def joins_word(char: str) -> bool:
        return indexed_char(char) is not None

    def in_run(char: str) -> bool:
        # A separator in the literal index can become a letter on folding
        # (U+0345 becomes ι), even across an indexed symbol.
        return _FOLDABLE_WORD.fullmatch(char) is not None or joins_word(char)

    def attached_symbol(char: str) -> bool:
        return not char.isalnum() and unicodedata.category(char) != "Co" and joins_word(char)

    def tokens(run: str) -> Iterable[tuple[bool, str]]:
        # A long identifier can still contain a complete cue. Apply the
        # length bound separately to the identifier and each unicode61 word.
        fits = len(run) <= _MAX_QUERY_SPAN
        if fits:
            yield True, run
        for keep, chars in groupby(run, joins_word):
            if keep:
                word = "".join(chars)
                if word != run and len(word) <= _MAX_QUERY_SPAN and _SHARP_S.search(word):
                    # A word has priority when the whole identifier cannot fit.
                    yield not fits, word

    def spellings(run: str) -> Iterable[tuple[str, str, str]]:
        # Also keep the original spans on either side of an indexed symbol,
        # with and without attached symbols and pasted private-use bullets.
        for match in _SHARP_SPAN.finditer(run):
            span = match[0]
            if not _SHARP_S.search(span):
                continue
            attached = _intact_word(match, attached_symbol)
            cores = _LIGATURE_CORE if _LIGATURE.search(span) else _MARKED_WORD
            for core in cores.finditer(span):
                if _SHARP_S.search(core[0]):
                    yield attached, span, core[0]

    # An identifier can continue past an indexed symbol (Weiß🤍Blau_Grau).
    # Find its boundaries once, before deciding which spans fit in a cue.
    for keep, chars in groupby(query, in_run):
        if keep:
            run = "".join(chars)
            if _SHARP_S.search(run):
                yield tokens(run), spellings(run)


def _folded_words(words: Iterable[str], has_ligature: bool) -> list[str]:
    """Keep independent fallback terms in order, including marked spellings."""
    normalized = []
    for word in words:
        folded = word.casefold()
        if has_ligature and _LIGATURE_WORD.fullmatch(word):
            # Folding ᾷ inserts a separator between α and ι. Split again
            # just as for a ligature query without sharp s.
            normalized.extend(_LIGATURE_WORD.findall(folded))
        else:
            # Preserve intact symbols that the regex would drop. The dot
            # produced by folding İ is ignored by unicode61.
            normalized.append(folded.replace("i\u0307", "i"))
    return list(dict.fromkeys(normalized))


def _ordinary_groups(distinct: dict[str, str], has_ligature: bool) -> list[_SearchGroup]:
    """Plain OR searches use the folded keys. Ligature searches start with the originals."""
    if not has_ligature:
        return [_SearchGroup(terms=list(distinct))]
    tokens = list(distinct.values())
    normalized = _folded_words(tokens, has_ligature)
    fallback = [term for term in normalized if _term_key(term) not in distinct]
    return [_SearchGroup(terms=tokens), _SearchGroup(terms=fallback[:_MAX_QUERY_TERMS])]


def _term_batches(words: list[str]) -> Iterable[list[str]]:
    for start in range(0, len(words), _MAX_QUERY_TERMS):
        yield words[start:start + _MAX_QUERY_TERMS]


class _Spellings(BaseModel):
    """Search one spelling per term, then its variants before the next group."""

    first: dict[str, str] = Field(default_factory=dict)
    variants: dict[str, str] = Field(default_factory=dict)

    def batches(self) -> Iterable[list[str]]:
        if self.first:
            yield list(self.first.values())
        yield from _term_batches(list(self.variants.values()))


def _group_spellings(query: str, has_ligature: bool,
                     indexed_char: Callable[[str], str | None]) -> list[_SearchGroup]:
    """Reserve priority for sharp-s hits, counting Weiß and Weiss as one word."""
    admitted: dict[str, str] = {}
    ligature_keys: dict[str, str] = {}
    runs = _Spellings()
    unmarked = _Spellings()
    attached = _Spellings()
    intact = _Spellings()
    marked = _Spellings()
    exact = _Spellings()
    parts = _Spellings()
    unmarked_parts = _Spellings()
    context = _Spellings()
    sharp_variants: dict[str, str] = {}
    context_variants: dict[str, str] = {}

    def literal_key(word: str) -> str:
        return "".join(" " if part is None else part for part in map(indexed_char, word))

    def remember(group: _Spellings, spelling: str, key: str | None = None) -> None:
        if key is None:
            # A pasted bullet or a combining mark can change the indexed
            # spelling without adding a new sharp-s term to the query.
            key = next(k for _, word, k in _sharp_s_terms(spelling, has_ligature)
                       if _SHARP_S.search(word))
        first = group.first.get(key)
        if first is None and len(group.first) < _MAX_QUERY_TERMS:
            group.first[key] = spelling
            return

        if spelling == first:
            return
        literal = literal_key(spelling)
        if first is not None and literal == literal_key(first):
            return
        # A spelling can belong to multiple groups. Count it once and
        # let _cue_searches select its highest-priority occurrence.
        variants = context_variants if group is context else sharp_variants
        bound = _MAX_QUERY_TERMS if group is context else _MAX_SHARP_VARIANTS
        if literal in variants or len(variants) < bound:
            group.variants[literal] = variants.setdefault(literal, spelling)

    for start, word, key in _sharp_s_terms(query, has_ligature):
        if has_ligature and _LIGATURE.search(word):
            # Only the sharp-s form loses its outer bullets in _sharp_s_terms.
            # Reuse the first slot for a marked Weissﬁsch / Weißﬁsch pair
            # in either order, leaving unrelated ligature terms distinct.
            core = _OUTER_MARKERS.sub("", key)
            first_key = ligature_keys.setdefault(core, key)
            if _SHARP_S.search(word) or first_key in exact.first:
                key = first_key
        if len(admitted) == _MAX_QUERY_TERMS and key not in admitted:
            # A single marked span can include both the last accepted term
            # and the first rejected one. Never expand the rejected suffix.
            query = query[:start]
            break
        admitted.setdefault(key, word)
        # Keep the exact counterpart of every folded sharp-s term, even
        # when a combining mark also joins it to a neighboring term.
        if _SHARP_S.search(word):
            remember(exact, word, key)
        elif has_ligature or (len(key) != len(word) and _term_key(word) != key):
            # A ligature anywhere in the query preserves all literal context.
            # Python and unicode61 can disagree even on single-letter folds.
            remember(context, word, _spelling_key(word, has_ligature))

    if not exact.first:
        # A sharp s beyond the cutoff must not promote literal context
        # (e.g. İstanbul) ahead of the ordinary folded OR search.
        return _ordinary_groups(admitted, has_ligature)

    for tokens, spellings in _word_parts(query, indexed_char):
        adjacent_words = set()
        core_words = set()
        for adjacent, span, original in spellings:
            adjacent_words.add(adjacent)
            core_words.add(original)
            if adjacent != span:
                remember(attached, adjacent)
            if span != original and len(span) <= _MAX_QUERY_SPAN:
                remember(intact, span)
            key = _spelling_key(original, has_ligature)
            if key in exact.first:
                remember(exact, original, key)
            else:
                remember(marked, original)
        for primary, token in tokens:
            # A pasted marker can prefix a complete indexed compound.
            # Keep internal symbols and prefer the source with its marker.
            bare = _OUTER_MARKERS.sub("", token)
            if token not in adjacent_words or bare != token:
                remember(runs if primary else parts, token)
            if bare != token and bare not in core_words:
                remember(unmarked if primary else unmarked_parts, bare)

    if has_ligature:
        # Reserve slots for new words before variants of context that has
        # its own literal search. Even those variants may differ in unicode61.
        normalized = _folded_words(admitted.values(), has_ligature)
        folded = sorted(normalized, key=lambda term: term in context.first)[:_MAX_QUERY_TERMS]
        # Don't reintroduce terms beyond the cap through another spelling.
        seen = set(normalized).difference(folded)
    else:
        # Plain terms were already split after case folding.
        folded = list(admitted)
        seen = set()

    # Score each spelling with its neighbors. Keep the literal and folded
    # vocabularies separate so both fit even at the 32-term cutoff.
    neighbors = tuple(dict.fromkeys(
        word for key, word in admitted.items() if key not in exact.first
    ))
    groups = []
    fallbacks = []

    def new_folds(terms: Iterable[str]) -> list[str]:
        batch = [term for term in terms if term not in seen][:_MAX_QUERY_TERMS]
        seen.update(batch)
        return batch

    for group in (runs, unmarked, attached, intact, marked, exact, parts, unmarked_parts):
        # Mirror literal priority when folding. In particular, keep the
        # complete marked spelling ahead of the stripped OR term.
        if group is exact and not has_ligature:
            # These keys preserve word boundaries introduced by case folding.
            fallbacks.append(new_folds(exact.first))
        for batch in group.batches():
            groups.append(_SearchGroup(terms=batch, context=neighbors))
            fallbacks.append(new_folds(_folded_words(batch, has_ligature)))

    other_folds = new_folds(folded)
    context_batches = list(context.batches())
    if has_ligature:
        # A marked Weissﬁsch can share a slot with Weißﬁsch but fold to
        # a different indexed word. Score these alternatives with the other
        # folded context, reserving room for every admitted word first.
        first_words = set(admitted.values())
        for batch in context_batches:
            variants = (word for word in batch if word not in first_words)
            other_folds.extend(new_folds(_folded_words(variants, has_ligature)))

    # Literal context (e.g. İstanbul) used to get a search before folding.
    # Prefer its matches within the folded results, never ahead of them.
    preferred = neighbors if context.first else ()
    groups.extend(_SearchGroup(terms=group, context=tuple(other_folds), preferred_context=preferred)
                  for group in fallbacks if group)
    # Context-only hits can fill spare slots after both spellings.
    for group in (*context_batches, *_term_batches(other_folds)):
        groups.append(_SearchGroup(terms=group))
    return groups


def _or_expression(terms: Iterable[str]) -> str:
    return " OR ".join('"' + term.replace('"', '""') + '"' for term in terms)


def _cue_searches(query: str) -> list[str]:
    """Prepare disjoint FTS5 expressions in descending spelling priority."""
    has_sharp_s = _SHARP_S.search(query)
    has_ligature = _LIGATURE.search(query) is not None
    if has_sharp_s:
        groups = _sharp_s_groups(query, has_ligature)
    else:
        words = (_mixed_words(query) if has_ligature else
                 _PLAIN_WORD.finditer(query.casefold()))
        # Send the first spelling to FTS5 unchanged.
        distinct: dict[str, str] = {}
        for match in words:
            word = match[0]
            key = _term_key(word) if has_ligature else word
            distinct.setdefault(key, word)
            if len(distinct) == _MAX_QUERY_TERMS:
                break
        groups = _ordinary_groups(distinct, has_ligature)

    # Prefer the complete phrase over a BM25 hit on a shared word. The
    # regex can omit indexed symbols even when it finds just one word.
    if (has_sharp_s or has_ligature) and len(query) <= _MAX_QUERY_SPAN:
        # NUL separates indexed words but terminates the FTS5 MATCH expression.
        groups.insert(0, _SearchGroup(terms=[query.replace("\x00", " ")]))

    searches = []
    previous = []
    sent: set[str] = set()

    def add(match: str) -> None:
        searches.append(f"({match}) NOT ({' OR '.join(previous)})" if previous else match)

    for group in groups:
        # An intact token can also be the phrase or an attached spelling.
        terms = [term for term in group.terms if term not in sent]
        if not terms:
            continue
        sent.update(terms)
        required = _or_expression(terms)
        room = _MAX_QUERY_TERMS - len(terms)
        preferred = _or_expression(group.preferred_context[:room])
        optional = _or_expression(group.context[:room])
        if preferred:
            add(f"({required}) AND ({preferred})")
        match = required
        if optional:
            # Score the ordinary OR query, then subtract context-only hits.
            # An AND with the required terms would score them twice.
            match = f"({required} OR {optional}) NOT (({optional}) NOT ({required}))"
        # Exclude only earlier required matches. Rejected rows must not use
        # the refill budget twice, and context alone can still match later.
        add(f"({match}) NOT ({preferred})" if preferred else match)
        previous.append(required)
    return searches


def cue_candidates(store, query: str, *, limit: int = 20,
                   node_filter: Callable[[dict], bool] | None = None) -> list[tuple[str, float]]:
    """Rank unique current sources, with bounded refill after source admission."""
    _limit(limit, 100)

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
        for expression in _cue_searches(query):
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
