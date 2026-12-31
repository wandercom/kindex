"""Whether a note still holds, and trust admission for Kindex recall.

``holds`` and ``state_of`` are the one rule every read uses to say whether a
note is current, has ended, has not begun, or is contested. They are computed
on each read and never stored.

Trust admission is stricter and separate: ordinary search does not use it
unless the caller opts in. Resume context always does. Verification identity is
asserted local audit text; none of these predicates authenticate a caller.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, replace
from datetime import date, datetime, timezone
from typing import TYPE_CHECKING, Callable, Iterable

if TYPE_CHECKING:
    from .store import Store


_RFC3339_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:(?!60(?:[.,]|Z|[+-]))\d{2}"
    r"(?:\.\d{1,6})?(?:Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])$"
)

TRUST_REASONS = (
    "trusted",
    "inactive",
    "unverified",
    "not_yet_valid",
    "invalidated",
    "stale_referent",
    "mutual_contradiction",
)


@dataclass(frozen=True)
class TrustDecision:
    eligible: bool
    reason: str
    conflict_ids: tuple[str, ...] = ()


def parse_rfc3339(value: str, *, field: str) -> datetime:
    """Parse one timezone-aware RFC 3339 instant.

    Kindex accepts ``Z`` or an explicit numeric offset, rejects leap-second
    notation and naive timestamps, and returns an aware UTC datetime.
    """
    from .store import InvalidIntervalError

    if not isinstance(value, str) or not _RFC3339_RE.fullmatch(value):
        raise InvalidIntervalError(
            f"{field} must be timezone-aware RFC 3339 (Z or numeric offset)"
        )
    try:
        parsed = datetime.fromisoformat(value[:-1] + "+00:00" if value.endswith("Z") else value)
        if parsed.utcoffset() is None:
            raise InvalidIntervalError(f"{field} must include a timezone offset")
        # An offset can carry a date near year 1 or 9999 out of range.
        return parsed.astimezone(timezone.utc)
    except InvalidIntervalError:
        raise
    except (TypeError, ValueError, OverflowError) as exc:
        raise InvalidIntervalError(f"{field} is not a valid RFC 3339 instant") from exc


def normalize_rfc3339(value: str | datetime, *, field: str) -> str:
    """Normalize an aware instant to canonical UTC RFC 3339."""
    from .store import InvalidIntervalError

    if isinstance(value, datetime):
        if value.tzinfo is None or value.utcoffset() is None:
            raise InvalidIntervalError(f"{field} must include a timezone offset")
        parsed = value.astimezone(timezone.utc)
    else:
        parsed = parse_rfc3339(value, field=field)
    if parsed.microsecond:
        return parsed.isoformat(timespec="microseconds").replace("+00:00", "Z")
    return parsed.isoformat(timespec="seconds").replace("+00:00", "Z")


def validate_interval(
    valid_at: str | None,
    invalid_at: str | None,
) -> tuple[str | None, str | None]:
    """Normalize and validate a half-open ``[valid_at, invalid_at)`` interval."""
    from .store import InvalidIntervalError

    normalized_valid = (
        normalize_rfc3339(valid_at, field="valid_at") if valid_at is not None else None
    )
    normalized_invalid = (
        normalize_rfc3339(invalid_at, field="invalid_at")
        if invalid_at is not None
        else None
    )
    if normalized_valid is not None and normalized_invalid is not None:
        if parse_rfc3339(normalized_invalid, field="invalid_at") <= parse_rfc3339(
            normalized_valid, field="valid_at"
        ):
            raise InvalidIntervalError("invalid_at must be later than valid_at")
    return normalized_valid, normalized_invalid


def _operation_time(at: datetime | str | None) -> datetime:
    if at is None:
        return datetime.now(timezone.utc)
    if isinstance(at, datetime):
        # Normalize through the public function so naive values fail identically.
        value = normalize_rfc3339(at, field="evaluation_time")
        return parse_rfc3339(value, field="evaluation_time")
    return parse_rfc3339(at, field="evaluation_time")


def _base_trust_decision(node: dict, *, at: datetime) -> TrustDecision:
    """Trust decision excluding graph contradictions.

    This is intentionally a two-stage predicate: a contradiction endpoint must
    independently pass this stage before it can suppress another node.
    """
    if (node.get("status") or "active") != "active":
        return TrustDecision(False, "inactive")

    external_extra = node.get("extra")
    imported = external_extra.get("kinbase") if isinstance(external_extra, dict) else None
    if isinstance(imported, dict):
        # A source signature authenticates bytes, not the signer authority.
        # Reduced snapshots also need a freshness/admission policy before
        # they can enter Kindex trusted recall; manual verification cannot
        # silently promote this external evidence cache.
        return TrustDecision(False, "unverified")

    verified_at = node.get("verified_at")
    verified_by = node.get("verified_by")
    method = node.get("prov_method")
    if not all(isinstance(v, str) and v.strip() for v in (verified_at, verified_by, method)):
        return TrustDecision(False, "unverified")
    try:
        parse_rfc3339(verified_at, field="verified_at")
    except ValueError:
        return TrustDecision(False, "unverified")

    valid_at = node.get("valid_at")
    if valid_at:
        try:
            if at < parse_rfc3339(valid_at, field="valid_at"):
                return TrustDecision(False, "not_yet_valid")
        except ValueError:
            return TrustDecision(False, "not_yet_valid")

    invalid_at = node.get("invalid_at")
    if invalid_at:
        try:
            if parse_rfc3339(invalid_at, field="invalid_at") <= at:
                return TrustDecision(False, "invalidated")
        except ValueError:
            # Corrupt end-time metadata fails closed.
            return TrustDecision(False, "invalidated")

    # R0 demotion: a recorded stale-referent marker (written by the referent
    # sweep when re-hashing found the referent moved or missing) removes the
    # node from trusted recall until it is re-verified/rebound. This also
    # strips its power to contradict — only admitted nodes may suppress.
    extra = node.get("extra")
    if isinstance(extra, str):
        try:
            extra = json.loads(extra)
        except (ValueError, TypeError):
            extra = {}
    if isinstance(extra, dict) and extra.get("referent_stale"):
        return TrustDecision(False, "stale_referent")

    return TrustDecision(True, "trusted")


def node_trust_decision(
    store: Store,
    node: dict,
    *,
    at: datetime | str | None = None,
) -> TrustDecision:
    """Return the admission result for one durable node."""
    evaluation_time = _operation_time(at)
    base = _base_trust_decision(node, at=evaluation_time)
    if not base.eligible:
        return base

    node_id = node.get("id")
    if not node_id:
        return TrustDecision(False, "unverified")
    rows = store.conn.execute(
        """SELECT CASE WHEN from_id = ? THEN to_id ELSE from_id END AS other_id
             FROM edges
            WHERE type = 'contradicts' AND (from_id = ? OR to_id = ?)
            ORDER BY other_id""",
        (node_id, node_id, node_id),
    ).fetchall()
    conflict_ids: list[str] = []
    for row in rows:
        other_id = row["other_id"]
        if not other_id or other_id == node_id or other_id in conflict_ids:
            continue
        other_row = store.conn.execute(
            "SELECT * FROM nodes WHERE id = ?", (other_id,)
        ).fetchone()
        if other_row is None:
            continue
        other = store._row_to_dict(other_row)
        if _base_trust_decision(other, at=evaluation_time).eligible:
            conflict_ids.append(other_id)
    if conflict_ids:
        return TrustDecision(False, "mutual_contradiction", tuple(sorted(conflict_ids)))
    return base


def filter_trusted_nodes(
    store: Store,
    nodes: Iterable[dict],
    *,
    at: datetime | str | None = None,
) -> tuple[list[dict], dict[str, int]]:
    """Filter nodes with one operation-scoped evaluation instant.

    Survivor order is preserved. The returned reason map contains every denial
    category, including zeroes, so callers can disclose omissions without
    inventing or renaming machine reasons.
    """
    evaluation_time = _operation_time(at)
    omissions: Counter[str] = Counter()
    trusted: list[dict] = []
    for node in nodes:
        decision = node_trust_decision(store, node, at=evaluation_time)
        if decision.eligible:
            trusted.append(node)
        else:
            omissions[decision.reason] += 1
    counts = {reason: omissions.get(reason, 0) for reason in TRUST_REASONS if reason != "trusted"}
    return trusted, counts


# ── Does this note hold? ──────────────────────────────────────────────

CURRENT = "current"
ENDED = "ended"
NOT_YET = "not yet"
DISPUTED = "disputed"
CHECK = "check"

#: Statuses that retire a note. Any other (a completed task, a paused session)
#: says something about work, not about whether the note is still true.
RETIRED_STATUSES = frozenset({"archived", "superseded", "deprecated"})


#: How a state speaks of a note that the read itself would not return.
WITHHELD = "another note, not shown here"


@dataclass(frozen=True)
class NodeRef:
    """Another note a state points at."""

    id: str
    title: str

    def text(self, show_id: Callable[[str], str] = str) -> str:
        title = " ".join(self.title.split())
        if len(title) > 100:
            title = title[:97].rstrip() + "..."
        return f'"{title}" (id={show_id(self.id)})'


@dataclass(frozen=True)
class NoteState:
    """Whether a note holds, and the facts a reader needs to believe it."""

    name: str
    detail: str = ""
    date: str = ""
    reason: str = ""
    refs: tuple[NodeRef, ...] = ()
    after: str = ""
    until: str = ""

    @property
    def holds(self) -> bool:
        """Whether the note still applies. A disputed note does until settled."""
        return self.name not in (ENDED, NOT_YET)

    def text(self, show_id: Callable[[str], str] = str) -> str:
        """One line, for example ``ended 2026-07-01: withdrawn, reason: pump sold``."""
        head = f"{self.name} {self.date}".rstrip()
        detail = "; ".join(filter(None, (f"until {self.until}" if self.until else "", self.detail)))
        if self.refs:
            detail = f"{detail} {' and '.join(ref.text(show_id) for ref in self.refs)}".strip()
        if self.reason:
            detail += f"{', ' if detail else ''}reason: {self.reason}"
        detail += self.after
        return f"{head}: {detail}" if detail else head

    def mark(self, show_id: Callable[[str], str] = str, *, brief: bool = False,
             end_date: bool = True) -> str:
        """The state in brackets for the end of a line, or "" when there is
        nothing a reader needs to be told. ``brief`` keeps only the state's
        name; ``end_date=False`` is for a line that prints the date itself."""
        shown = self if end_date else replace(self, until="")
        if shown == NoteState(CURRENT) or (brief and self.name == CURRENT):
            return ""
        return f" [{self.name if brief else shown.text(show_id)}]"


def _extra_of(node: dict) -> dict:
    extra = node.get("extra")
    if isinstance(extra, str):
        try:
            extra = json.loads(extra)
        except ValueError:
            return {}
    return extra if isinstance(extra, dict) else {}


def _day(moment: datetime) -> str:
    """The date of ``moment`` on the reader's own calendar."""
    try:
        return moment.astimezone().date().isoformat()
    except (OverflowError, ValueError, OSError):  # the first or last day a date can name
        return moment.date().isoformat()


def _last_day(extra: dict) -> str:
    """The ``expires`` day, or "" when there is none or it can't be read."""
    value = extra.get("expires")
    if not isinstance(value, str) or not re.match(r"\d{4}-\d{2}-\d{2}(?!\d)", value):
        return ""
    try:
        return date.fromisoformat(value[:10]).isoformat()
    except ValueError:
        return ""


def _successor_id(extra: dict) -> str:
    value = extra.get("superseded_by")
    return value if isinstance(value, str) else ""


def _bounds(node: dict, extra: dict, now: datetime) -> tuple[str, str]:
    """``(name, date)`` from the note's own dates: ended, not yet, or current
    with the day it will end. Never raises on a stored date: a withdrawal date
    that can't be read counts as ended, and a start date that can't as not yet."""
    starts, ends = [node.get("valid_at")], [node.get("invalid_at")]
    imported = extra.get("kinbase")
    if isinstance(imported, dict):
        starts.append(imported.get("effective_from"))
        ends.append(imported.get("effective_until"))
    passed, until, waiting = [], [], []
    for value in filter(None, ends):
        try:
            end = parse_rfc3339(value, field="invalid_at")
        except ValueError:
            return ENDED, ""
        (passed if end <= now else until).append(_day(end))
    expires = extra.get("expires")
    if isinstance(expires, str) and expires:
        # The day itself still counts, by the local calendar the user wrote it in.
        (passed if expires < _day(now) else until).append(_last_day(extra))
    if passed:  # the first of its ends is when it stopped holding
        return ENDED, min(filter(None, passed), default="")
    for value in filter(None, starts):
        try:
            start = parse_rfc3339(value, field="valid_at")
        except ValueError:
            return NOT_YET, ""
        if now < start:
            waiting.append(_day(start))
    if waiting:
        return NOT_YET, max(waiting)
    return CURRENT, min(filter(None, until), default="")


def in_force(node: dict, now: datetime | str | None = None) -> bool:
    """Whether the note's own dates cover ``now``, whatever its status."""
    return _bounds(node, _extra_of(node), _operation_time(now))[0] == CURRENT


def holds(node: dict, now: datetime | str | None = None) -> bool:
    """Whether a note still applies, from the note alone.

    False once it is archived, replaced, withdrawn or past its end date, and
    until its start date. Every read filters through this one predicate, so a
    rule that has been lifted cannot look live in one place and not another.
    """
    return not _retired(node, _extra_of(node)) and in_force(node, now)


def _retired(node: dict, extra: dict) -> bool:
    return bool(extra.get("superseded_by")) or (node.get("status") or "").strip() in RETIRED_STATUSES


def replacement(store: Store, node: dict) -> dict | None:
    """The end of this note's chain of replacements, or the last one that can
    still be read; it may itself have ended. None for a note that was not
    replaced. Only a note already retired is followed: a `supersedes` link
    alone retires nothing."""
    extra = _extra_of(node)
    if not extra.get("superseded_by") and node.get("status") != "superseded":
        return None
    seen = {node.get("id")}
    current, found = _successor_id(extra), None
    if not current:
        row = store.conn.execute(
            # `link` writes a weaker edge back the other way; that one is not a replacement.
            """SELECT e.from_id FROM edges e WHERE e.type = 'supersedes' AND e.to_id = ?
                  AND NOT EXISTS (SELECT 1 FROM edges r WHERE r.type = 'supersedes'
                       AND r.from_id = e.to_id AND r.to_id = e.from_id AND r.weight > e.weight)
                ORDER BY e.created_at DESC, e.id DESC LIMIT 1""", (node.get("id"),)).fetchone()
        current = row["from_id"] if row else None
    while current and current not in seen:
        seen.add(current)
        following = store.peek_node(current)
        if following is None:
            break
        found = following
        current = _successor_id(_extra_of(following))
    return found


def _recorded_reason(store: Store, node: dict, extra: dict) -> str:
    """Why a note was withdrawn. Notes withdrawn before the reason was kept on
    the note itself still have it in the activity log."""
    if isinstance(extra.get("end_reason"), str):
        return extra["end_reason"]
    row = store.conn.execute(
        "SELECT details FROM activity_log WHERE action = 'invalidate_node' AND target_id = ? "
        "ORDER BY id DESC LIMIT 1", (node.get("id"),)).fetchone()
    try:
        logged = json.loads(row["details"]) if row else {}
        code = logged.get("disposition_code") if logged.get("invalid_at") == node.get("invalid_at") else ""
    except (ValueError, TypeError, AttributeError):
        code = ""
    return code if isinstance(code, str) else ""


def _one_line(value: object) -> str:
    text = " ".join(str(value or "").split())
    return text if len(text) <= 240 else text[:237].rstrip() + "..."


def _ended_state(store: Store, node: dict, extra: dict, dated: tuple[str, str], at: datetime,
                 admits: Callable[[dict], bool] | None) -> NoteState:
    name, ended_on = dated
    status = (node.get("status") or "").strip()
    if extra.get("superseded_by") or status == "superseded":
        successor = replacement(store, node)
        if successor is None:
            return NoteState(ENDED, "replaced, but there is no current replacement: "
                                    "the note that replaced it can't be read")
        first = store.peek_node(_successor_id(extra)) or successor
        when = str(first.get("created_at") or "")[:10]
        reason = "" if admits and not admits(first) else _one_line(_extra_of(first).get("supersede_reason"))
        current = holds(successor, at)
        if admits and not admits(successor):
            return NoteState(ENDED, f"replaced by {WITHHELD}" if current else
                             "replaced, but there is no current replacement", when, reason)
        return NoteState(
            ENDED, "replaced by", when, reason,
            (NodeRef(successor["id"], successor.get("title") or successor["id"]),),
            "" if current else "; that note does not hold now, so there is no current replacement")
    if name == ENDED:
        detail = ("its end date can't be read" if not ended_on else
                  "that was its last day" if ended_on == _last_day(extra) else "withdrawn")
        return NoteState(ENDED, detail, ended_on,
                         _one_line(_recorded_reason(store, node, extra)) if node.get("invalid_at") else "")
    return NoteState(ENDED, status)


def state_of(store: Store, node: dict, now: datetime | str | None = None, *,
             admits: Callable[[dict], bool] | None = None) -> NoteState:
    """What a reader must know about whether ``node`` holds; the first that
    applies: ended, not yet, disputed, its file changed, current.

    ``admits`` is the filter the read puts on its own results. A note it keeps
    out is never named here, and does not make this one disputed: the state
    says only that such a note exists."""
    at = _operation_time(now)
    extra = _extra_of(node)
    dated = _bounds(node, extra, at)
    if _retired(node, extra) or dated[0] == ENDED:
        return _ended_state(store, node, extra, dated, at, admits)
    if dated[0] == NOT_YET:
        return NoteState(NOT_YET, f"starts {dated[1]}" if dated[1] else "its start date can't be read")

    node_id = node.get("id")
    rivals: list[NodeRef] = []
    withheld = False
    for row in store.conn.execute(
            """SELECT DISTINCT CASE WHEN from_id = ? THEN to_id ELSE from_id END AS other_id
                 FROM edges WHERE type = 'contradicts' AND (from_id = ? OR to_id = ?)
                ORDER BY other_id""", (node_id, node_id, node_id)).fetchall():
        other = store.peek_node(row["other_id"]) if row["other_id"] != node_id else None
        if other is None or not holds(other, at):
            continue
        if admits and not admits(other):
            withheld = True
        else:
            rivals.append(NodeRef(other["id"], other.get("title") or other["id"]))
    if rivals:
        return NoteState(DISPUTED, "contradicts", refs=tuple(rivals[:3]), after="; neither is settled")
    marker = extra.get("referent_stale")
    if marker:
        missing = isinstance(marker, dict) and marker.get("reason") == "referent-missing"
        return NoteState(CHECK, "the file it describes can't be read from here" if missing
                         else "the file it describes has changed since")
    if extra.get("expires") and not _last_day(extra):
        return NoteState(CHECK, "its end date can't be read")
    return NoteState(CURRENT, f"{WITHHELD}, contradicts it" if withheld else "", until=dated[1])


def with_state(store: Store, nodes: Iterable[dict],
               show_id: Callable[[str], str] = str) -> list[dict]:
    """The nodes, each with its state's text under ``state``, for a formatter
    that has no store to ask."""
    return [{**node, "state": state_of(store, node).text(show_id)} for node in nodes]


def state_mark(node: dict) -> str:
    """The state ``with_state`` recorded, in brackets, or "" for a current note."""
    text = node.get("state") or CURRENT
    return "" if text == CURRENT else f" [{text}]"
