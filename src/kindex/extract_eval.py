"""Extraction eval harness — the gate a new engine must clear.

Kindex had no way to answer "is this extractor any good?", which is exactly how
you end up adopting a 2.5 GB dependency on the strength of somebody's README.
Hillock reports 13.8% extraction precision on its own 32-query benchmark and
its author calls the numbers "directional, not final". Those figures say
nothing about performance on *this* corpus, so this harness measures engines
against the local graph instead of trusting a published number.

The method: take existing active nodes as ground truth, feed each node's
content back to an engine, and ask whether the engine recovers a title close to
the node's own. That is a proxy — it measures "would this engine have proposed
the knowledge a human already curated", not truth in the abstract — and it is
stated as a proxy rather than dressed up as precision.

The gate is comparative, not absolute. A candidate engine must BEAT
`keyword_extract` on the same sample. An engine that cannot beat regexes has
not earned 2.5 GB of dependencies, whatever its own benchmark says.
"""

from __future__ import annotations

import difflib
import logging
import unicodedata
from dataclasses import dataclass, field
from fractions import Fraction
from itertools import groupby
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .config import Config
    from .store import Store

from .privacy import protect_logger

log = protect_logger(logging.getLogger(__name__))

# Two titles count as the same knowledge above this similarity. Deliberately
# loose: an extractor that says "SQLite FTS5 sync trigger" for a node titled
# "FTS5 sync triggers" found the right thing.
MATCH_THRESHOLD = 0.62

# How far below the baseline's grounding precision a candidate may sit and
# still clear the hallucination floor. Non-zero on purpose: a paraphrasing
# engine is not hallucinating just because it did not copy verbatim, and the
# containment test cannot tell those apart. Set from the observed gap between
# a purely-extractive engine (100% by construction) and a paraphrasing one.
GROUNDING_TOLERANCE = 0.30


@dataclass
class EngineScore:
    engine: str
    documents: int = 0
    items_proposed: int = 0
    documents_recalled: int = 0
    items_grounded: int = 0
    per_doc_best: list[float] = field(default_factory=list)
    errors: int = 0

    @property
    def recall(self) -> float:
        """Fraction of documents where the engine recovered the known title."""
        if not self.documents:
            return 0.0
        return self.documents_recalled / self.documents

    @property
    def noise(self) -> float:
        """Items proposed per document. High noise means a costly review queue."""
        if not self.documents:
            return 0.0
        return self.items_proposed / self.documents

    @property
    def grounding_precision(self) -> float:
        """Fraction of proposed items whose text actually occurs in the source.

        This is the metric that speaks to the W2 decision, because it is what
        an extraction-precision claim like Hillock's 13.8% is about: did the
        engine report something that is really in the document, or invent it?
        Title recall below is a different and much harsher question — whether
        the engine guessed the curator's own title — and on a corpus whose
        titles carry dates and file paths no engine can win it.
        """
        return float(self._grounding_ratio)

    @property
    def _grounding_ratio(self) -> Fraction:
        if not self.items_proposed:
            return Fraction(0)
        return Fraction(self.items_grounded, self.items_proposed)

    @property
    def mean_best_similarity(self) -> float:
        if not self.per_doc_best:
            return 0.0
        return sum(self.per_doc_best) / len(self.per_doc_best)

    def to_dict(self) -> dict:
        return {
            "engine": self.engine,
            "documents": self.documents,
            "items_proposed": self.items_proposed,
            "documents_recalled": self.documents_recalled,
            "recall": round(self.recall, 4),
            "items_grounded": self.items_grounded,
            "grounding_precision": round(self.grounding_precision, 4),
            "noise_items_per_doc": round(self.noise, 2),
            "mean_best_similarity": round(self.mean_best_similarity, 4),
            "errors": self.errors,
        }


# Unicode 16.0 added these canonical pairs (the reverse of UnicodeData.txt's
# decomposition field). Python 3.10–3.13 otherwise compose only the older
# parts of a mixed title, which can lower similarity for equivalent text.
_TITLE_COMPOSITIONS = {
    # Todhri
    "\U000105d2\u0307": "\U000105c9",
    "\U000105da\u0307": "\U000105e4",
    # Tulu-Tigalari
    "\U00011382\U000113c9": "\U00011383",
    "\U00011384\U000113bb": "\U00011385",
    "\U0001138b\U000113c2": "\U0001138e",
    "\U00011390\U000113c9": "\U00011391",
    "\U000113c2\U000113c2": "\U000113c5",
    "\U000113c2\U000113b8": "\U000113c7",
    "\U000113c2\U000113c9": "\U000113c8",
    # Gurung Khema
    "\U0001611e\U0001611e": "\U00016121",
    "\U0001611e\U00016129": "\U00016122",
    "\U0001611e\U0001611f": "\U00016123",
    "\U00016129\U0001611f": "\U00016124",
    "\U0001611e\U00016120": "\U00016125",
    "\U00016121\U0001611f": "\U00016126",
    "\U00016122\U0001611f": "\U00016127",
    "\U00016121\U00016120": "\U00016128",
    # Kirat Rai
    "\U00016d67\U00016d67": "\U00016d68",
    "\U00016d63\U00016d67": "\U00016d69",
    "\U00016d69\U00016d67": "\U00016d6a",
}
# Nonzero canonical combining classes added after Unicode 13 (Python 3.10)
# through Unicode 18, from UnicodeData.txt. Keep only marks the runtime
# would otherwise mistake for starters, even in titles with no new pairs.
_TITLE_MARKS = {
    char: combining
    for combining, chars in (
        # Unicode 14–16
        (7, "\u0c3c"),
        (9, "\u1715\U00011070\U000113ce\U000113cf\U000113d0\U00011f41\U00011f42\U0001612f"),
        (218, "\u1dfa"),
        (220, "\u0899\u089a\u089b\u08cf\u08d0\u08d1\u08d2\u1ac3\u1ac4\u1aca"
              "\U00010efd\U00010efe\U00010eff\U00010f83\U00010f85\U0001e4ee\U0001e5ef"),
        (230, "\u0897\u0898\u089c\u089d\u089e\u089f\u08ca\u08cb\u08cc\u08cd\u08ce"
              "\u1ac1\u1ac2\u1ac5\u1ac6\u1ac7\u1ac8\u1ac9\u1acb\u1acc\u1acd\u1ace"
              "\U00010d69\U00010d6a\U00010d6b\U00010d6c\U00010d6d\U00010f82\U00010f84"
              "\U0001e08f\U0001e2ae\U0001e4ef\U0001e5ee"),
        (232, "\U0001e4ec\U0001e4ed"),
        # Unicode 17
        (220, "\u1add\u1ae6\U00010efa\U00010efb"),
        (230, "\u1acf\u1ad0\u1ad1\u1ad2\u1ad3\u1ad4\u1ad5\u1ad6\u1ad7\u1ad8\u1ad9"
              "\u1ada\u1adb\u1adc\u1ae0\u1ae1\u1ae2\u1ae3\u1ae4\u1ae5\u1ae7\u1ae8\u1ae9\u1aea"
              "\U0001e6e3\U0001e6e6\U0001e6ee\U0001e6ef\U0001e6f5"),
        (234, "\u1aeb"),
        # Unicode 18
        (1, "\U0001d25b\U0001d25c"),
        (10, "\u05c8"),
        (21, "\u05c9"),
        (216, "\U0001d250\U0001d251\U0001d252\U0001d25f\U0001d280\U0001d281"),
        (220, "\u1aee\u1aef\U00010ecc\U00010ecd\U00010ef0\U00010ef1\U00010ef2"
              "\U00010ef4\U00010ef6\U0001d127\U0001d128"),
        (230, "\u1ade\u1adf\u1aec\u1aed\u1af0\U00010ecb\U00010ece\U00010ecf"
              "\U00010ef3\U00010ef5\U00010ef7\U00010ef8\U00010ef9"),
    )
    for char in chars
    if not unicodedata.combining(char)
}
_TITLE_DECOMPOSITIONS: dict[int, str] = {}
_TITLE_FALLBACK = set(_TITLE_MARKS)
for _pair, _composite in _TITLE_COMPOSITIONS.items():
    if not unicodedata.decomposition(_composite):
        # Three-part vowels use earlier pairs as their first component.
        _TITLE_DECOMPOSITIONS[ord(_composite)] = _pair.translate(_TITLE_DECOMPOSITIONS)
        _TITLE_FALLBACK.add(_pair[0])


def _title_combining(char: str) -> int:
    return _TITLE_MARKS.get(char, unicodedata.combining(char))


def _title_key(title: str | bytes) -> str | bytes:
    text = title.lower().strip()
    # SQLite can return a YAML !!binary title as bytes. Keep the original
    # bytewise comparison without guessing an encoding.
    if isinstance(text, bytes):
        return text
    if not _TITLE_FALLBACK or text.isascii() or _TITLE_FALLBACK.isdisjoint(text):
        return unicodedata.normalize("NFC", text)

    # Decompose before ordering. A newly recognized mark can let a lower
    # class move ahead of an accent that Python would compose too early.
    text = unicodedata.normalize("NFD", text.translate(_TITLE_DECOMPOSITIONS))
    ordered: list[str] = []
    for marks, run in groupby(text, key=lambda c: bool(_title_combining(c))):
        ordered.extend(sorted(run, key=_title_combining) if marks else run)

    result: list[str] = []
    starter = -1
    last_class = 0
    for char in ordered:
        combining = _title_combining(char)
        # Both native and new pairs can compose across lower-class marks.
        if starter >= 0 and (last_class == 0 or last_class < combining):
            pair = result[starter] + char
            composite = _TITLE_COMPOSITIONS.get(pair) or unicodedata.normalize("NFC", pair)
            if len(composite) == 1:
                result[starter] = composite
                continue
        if not combining:
            starter = len(result)
        last_class = combining
        result.append(char)
    return "".join(result)


def _similar(a: str | bytes, b: str | bytes) -> float:
    return difflib.SequenceMatcher(None, _title_key(a), _title_key(b)).ratio()


def _word_char(char: str) -> bool:
    # Combining marks continue a word even when they have no composed form.
    return char.isalnum() or char == "_" or unicodedata.category(char).startswith("M")


def _ends_in_word(text: str, end: int) -> bool:
    # Marks inherit their base character's role. A variation selector after
    # an emoji still leaves a separator, while an accent continues a letter.
    while end and unicodedata.category(text[end - 1]).startswith("M"):
        end -= 1
    return end > 0 and _word_char(text[end - 1])


def _contains_whole_words(text: str, haystack: str) -> bool:
    """Accept a literal occurrence unless either edge splits a word."""
    check_left = _word_char(text[0])
    check_right = _ends_in_word(text, len(text))
    start = haystack.find(text)
    while start != -1:
        end = start + len(text)
        splits_left = check_left and _ends_in_word(haystack, start)
        splits_right = check_right and end < len(haystack) and _word_char(haystack[end])
        if not splits_left and not splits_right:
            return True
        start = haystack.find(text, start + 1)
    return False


def _fold_for_grounding(text: str) -> str:
    # Order combining marks before folding turns Greek ypogegrammeni into a letter.
    return unicodedata.normalize("NFC", unicodedata.normalize("NFC", text).casefold())


def _is_grounded(item: str, haystack: str) -> bool:
    """Does this proposed item actually occur in the source text?

    Exact containment first (the common case), then a token-overlap fallback so
    a lightly-reworded phrase still counts — an extractor that says "FTS5 sync
    triggers" for text containing "the triggers for FTS5 sync" found a real thing.
    Requiring verbatim-only would understate every engine equally, which is a
    different way of being wrong.

    >>> source = "amber ➡️none. " + "details follow. " * 20
    >>> _is_grounded("none", source)
    True
    >>> _is_grounded("Amber\\nnone", source)
    True
    >>> _is_grounded("[none]", "status[none]recorded")
    True
    >>> _is_grounded("[none]", "status[nonetheless]recorded")
    False
    """
    needle = _fold_for_grounding(item.strip())
    haystack = _fold_for_grounding(haystack)
    if not needle:
        return False
    if _contains_whole_words(needle, haystack):
        return True
    # Keep the original length cutoff even when folding expands a token (Fuß → fuss).
    tokens = [
        _fold_for_grounding(token)
        for token in item.split()
        if len(unicodedata.normalize("NFC", token.lower())) > 3
    ]
    if not tokens:
        return False
    hits = sum(1 for t in tokens if _contains_whole_words(t, haystack))
    return hits / len(tokens) >= 0.8


def build_sample(store: "Store", *, limit: int = 200,
                 min_content_chars: int = 200,
                 max_content_chars: int = 8000) -> list[dict]:
    """Pick evaluable nodes: curated, substantive, and not machine-generated.

    Excludes the generated-code node families (`code-sym-*`, `code-mod-*`,
    `file-*`) — an extractor's job here is prose knowledge, and scoring it on
    minified bundles would measure the wrong thing. Ordered by id so the sample
    is stable across runs; an eval whose sample moves cannot detect regressions.
    """
    # SQLite LENGTH stops at NUL. Count those strings in Python inside the
    # predicate so LIMIT can still bound the sort of full descriptions.
    conn = store.conn
    # Re-registering a function can fail while another cursor is active.
    functions = conn.execute("PRAGMA function_list")
    functions.row_factory = None  # Read metadata as tuples even if the caller uses dicts.
    if not any(row[0] == "kindex_eval_length" for row in functions):
        conn.create_function("kindex_eval_length", 1, len, deterministic=True)
    rows = conn.execute(
        """SELECT id, title, content FROM nodes
           WHERE status = 'active'
             AND type IN ('concept', 'decision', 'question', 'document')
             AND id NOT LIKE 'code-sym-%'
             AND id NOT LIKE 'code-mod-%'
             AND id NOT LIKE 'file-%'
             AND CASE WHEN INSTR(content, CHAR(0)) > 0 THEN kindex_eval_length(content)
                      ELSE LENGTH(content) END BETWEEN ? AND ?
           ORDER BY id
           LIMIT ?""",
        (min_content_chars, max_content_chars, limit),
    )
    return [dict(row) for row in rows]


def score_engine(engine_name: str, sample: list[dict], *,
                 config: "Config" | None = None,
                 ledger=None) -> EngineScore:
    """Run one engine over the sample and score it."""
    from .extractors import get_extractor

    extractor = get_extractor(engine_name, config=config, ledger=ledger)
    score = EngineScore(engine=engine_name)

    for row in sample:
        score.documents += 1
        try:
            result = extractor.extract(row["content"], [])
        except Exception as exc:
            score.errors += 1
            log.debug("engine %s failed on %s: %s", engine_name, row["id"], exc)
            score.per_doc_best.append(0.0)
            continue

        proposed = [
            str(item.get("title") or item.get("question") or "")
            for item in (result.concepts + result.decisions + result.questions)
        ]
        proposed = [p for p in proposed if p.strip()]
        score.items_proposed += len(proposed)

        for item in proposed:
            if _is_grounded(item, row["content"]):
                score.items_grounded += 1

        best = max((_similar(row["title"], p) for p in proposed), default=0.0)
        score.per_doc_best.append(best)
        if best >= MATCH_THRESHOLD:
            score.documents_recalled += 1

    return score


def run_eval(store: "Store", config: "Config", *, engines: tuple[str, ...],
             limit: int = 200, ledger=None) -> dict:
    """Score each engine against the local corpus and apply the gate.

    Returns a verdict dict. `passes_gate` is True only when a candidate engine
    beats the keyword baseline on recall — the comparison is the whole point,
    because an absolute number from someone else's corpus predicts nothing
    about this one.

    Four complete tokens out of five ground a truncated keyword decision.
    The same partial word alone cannot ground the trial proposal.

    >>> from unittest.mock import Mock, patch
    >>> from kindex.extractors import ExtractionResult, KeywordExtractor
    >>> decision = "plan work with care " + "use " * 9 + "nonetheless."
    >>> text = "We decided to " + decision + " details. " * 20
    >>> sample = [{"id": "a", "title": "none", "content": text}]
    >>> trial = Mock()
    >>> trial.extract.return_value = ExtractionResult(concepts=[{"title": "none"}])
    >>> with patch(__name__ + ".build_sample", return_value=sample), patch(
    ...     "kindex.extractors.get_extractor", side_effect=[KeywordExtractor(), trial]
    ... ):
    ...     report = run_eval(None, None, engines=("keyword", "trial"))
    >>> report["baseline_grounding"], report["gate"]["trial"]["beats_title_recall"]
    (1.0, True)
    >>> report["passes_gate"]
    False
    """
    sample = build_sample(store, limit=limit)
    if not sample:
        return {"status": "no_sample",
                "detail": "no evaluable nodes matched the sample criteria"}

    scores = {name: score_engine(name, sample, config=config, ledger=ledger)
              for name in engines}
    baseline = scores.get("keyword")

    verdict = {
        "status": "ok",
        "sample_size": len(sample),
        "match_threshold": MATCH_THRESHOLD,
        "scores": {name: s.to_dict() for name, s in scores.items()},
    }

    if baseline is not None:
        verdict["baseline_recall"] = round(baseline.recall, 4)
        verdict["baseline_grounding"] = round(baseline.grounding_precision, 4)
        gates = {}
        # Keep decimal tolerance exact so 7/10 clears a 1.0 baseline at 0.30.
        floor = baseline._grounding_ratio - Fraction(str(GROUNDING_TOLERANCE))
        for name, s in scores.items():
            if name == "keyword":
                continue
            # TWO-PART GATE, because either metric alone is gameable.
            #
            # Grounding precision alone rewards a degenerate strategy: an
            # engine that only ever copies verbatim spans scores 100% by
            # construction. Even a high score can come from finding
            # very few useful items.
            #
            # Title recall alone rewards the opposite failure — an engine that
            # invents plausible titles unconstrained by the source.
            #
            # So: grounding is a FLOOR (do not hallucinate materially more than
            # the baseline), and title recall is the DISCRIMINATOR (actually
            # find what a curator would have recorded). A candidate must clear
            # both.
            grounding_delta = s.grounding_precision - baseline.grounding_precision
            recall_delta = s.recall - baseline.recall
            clears_floor = s._grounding_ratio >= floor
            beats_recall = recall_delta > 0
            gates[name] = {
                "beats_baseline": clears_floor and beats_recall,
                "clears_grounding_floor": clears_floor,
                "beats_title_recall": beats_recall,
                "grounding_delta": round(grounding_delta, 4),
                "recall_delta": round(recall_delta, 4),
                "noise_delta": round(s.noise - baseline.noise, 2),
            }
        verdict["gate"] = gates
        verdict["passes_gate"] = any(g["beats_baseline"] for g in gates.values())
    return verdict
