"""Durable single-worker review claims and exact completion acknowledgments."""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field, field_serializer, field_validator

from .privacy import REDACTED, redact, redact_text

CLAIM_META = "sim.claim"
QUEUE_META = "sim.queue"
PENDING_META = "sim.pending"
HEALTH_RETRY_PREFIX = "sim.health_retry."
_RETRY_PREFIXES = (HEALTH_RETRY_PREFIX, "sim.r.", "sim.$")
HEALTH_BATCH_SIZE = 8  # Maximum failed health writes per flush.


def _masked(value: str) -> bool:
    return "$" in value or REDACTED in value


class SavedSim(BaseModel):
    rating: float
    note: str
    basis: str
    dimension: str = ""
    stakes: str = "low"
    escalate: bool = False
    escalate_reason: str = ""
    cost: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0


class TerminalOutcome(BaseModel):
    state: str
    reason: str
    health_state: str
    health_reason: str
    outcome: Literal["neutral", "quiet", "advisory", "failure"] = "neutral"


class ReviewPersistenceError(RuntimeError):
    """A durable transition failed; retain its claim instead of reclassifying it."""


class ReviewClaim(BaseModel):
    attempt_id: str = Field(default_factory=lambda: uuid4().hex)
    # The admitted job format predates claims; preserve its pinned config/scope.
    job: dict[str, Any]
    phase: Literal["claimed", "sim_started", "sim_saved", "advocate_started", "ready"] = "claimed"
    result: SavedSim | None = None
    pending: dict[str, Any] | None = None
    terminal: TerminalOutcome | None = None


class DiscardedReview(BaseModel):
    review_id: str
    scope: dict[str, Any] | None = None


class ReviewReceipt(BaseModel):
    attempt_id: str
    conversation_id: str
    review_id: str | None = None
    scope: dict[str, Any] | None = None
    state: str
    reason: str
    health_state: str
    health_reason: str
    completed_at: str
    result: SavedSim | None = None
    discarded: list[DiscardedReview] = Field(default_factory=list)
    health_pending: bool = True
    # Keep the instant in Unix seconds since masking can rewrite the ISO date.
    health_at: float | None = None
    health_failed_at: float | None = None
    # Older workers saved review or event IDs. A scan can give several of
    # those the same label. New receipts track positions in the immutable
    # sequence of discards followed by the result.
    pending_health_ids: list[str] | None = None
    pending_health_slots: list[int] | None = None
    health_nonce: str | None = None

    @field_serializer("health_at", "health_failed_at", when_used="unless-none")
    def _serialize_health_time(self, value: float) -> str:
        # A mask scan replaces matching digits with $NAME in the raw JSON.
        # Quote Unix times so even a partial replacement leaves valid JSON.
        return str(value)

    @field_validator("health_at", "health_failed_at", "health_nonce", mode="before")
    @classmethod
    def _read_health_value(cls, value: Any) -> Any:
        # A masked timestamp is unusable and a masked nonce is no longer unique.
        return None if isinstance(value, str) and _masked(value) else value

    def health_retry_order(self) -> list[int]:
        """Resolve legacy retry lists once, preserving partial settlement."""
        if self.pending_health_slots is not None:
            return self.pending_health_slots
        slots = list(range(len(self.discarded) + 1))
        if self.pending_health_ids is None:
            return slots
        identities = [item.review_id for item in self.discarded] + [self.review_id or self.attempt_id]
        pending = []
        for saved in self.pending_health_ids:
            # A surviving suffix can distinguish a discard from the result
            # even when both review IDs have been replaced by the same label.
            if saved.endswith(":result"):
                pending.append(len(self.discarded))
                continue
            if ":discarded:" in saved and len(self.discarded) == 1:
                pending.append(0)
                continue
            # A scan can also replace the suffix, including its leading colon.
            matches = [i for i, key in enumerate(identities)
                       if saved == key or saved.startswith((key + ":", key + "$"))]
            if len(matches) != 1:
                # No unique surviving prefix. Rely on health's event deduplication.
                return slots
            pending.append(matches[0])
        return pending

    def ensure_health_timestamp(self) -> str:
        """Pin the event time across retries, including for older receipts."""
        if self.health_at is None:
            try:
                completed = datetime.fromisoformat(self.completed_at)
            except ValueError:  # Masking may have replaced part of the date.
                completed = None
            # Legacy local whole seconds can predate a subsecond admission.
            # Fall back to a known attempt or this first observation, then
            # keep it so later retries cannot reorder outcomes.
            if completed is not None and completed.tzinfo is not None:
                self.health_at = completed.timestamp()
            elif self.health_failed_at is not None:
                self.health_at = self.health_failed_at
            else:
                self.health_at = time.time()
        instant = datetime.fromtimestamp(self.health_at, timezone.utc)
        return instant.isoformat(timespec="microseconds")


def _put(store, key: str, value) -> None:
    store.conn.execute("INSERT INTO meta(key,value) VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                       (key, json.dumps(redact(value))))


def _list(store, key: str) -> list[dict]:
    value = json.loads(store.get_meta(key) or "[]")
    if not isinstance(value, list) or any(not isinstance(item, dict) for item in value):
        raise ValueError("Invalid durable review queue")
    return value


def claim_next(store, *, exclude_review_ids=()) -> tuple[ReviewClaim | None, bool]:
    """Caller holds the worker lock; move only one waiting job atomically."""
    from .supervisor import store_lock
    with store_lock(store, "queue"):
        existing = store.get_meta(CLAIM_META)
        if existing:
            return ReviewClaim.model_validate_json(existing), True
        queue = _list(store, QUEUE_META)
        selected = next((i for i, job in enumerate(queue) if job.get("review_id") not in exclude_review_ids), None)
        if selected is None:
            return None, False
        claim = ReviewClaim(job=queue[selected])
        store.conn.execute("BEGIN IMMEDIATE")
        try:
            _put(store, CLAIM_META, claim.model_dump())
            _put(store, QUEUE_META, queue[:selected] + queue[selected + 1:])
            store.conn.commit()
        except BaseException:
            store.conn.rollback()
            raise
        return claim, False


def save_claim(store, claim: ReviewClaim) -> None:
    from .supervisor import store_lock
    with store_lock(store, "queue"):
        current = ReviewClaim.model_validate_json(store.get_meta(CLAIM_META) or "{}")
        if current.attempt_id != claim.attempt_id or current.job.get("review_id") != claim.job.get("review_id"):
            raise ValueError("Review claim changed before checkpoint")
        store.set_meta(CLAIM_META, claim.model_dump_json())


def park_claim(store, claim, config):
    """Yield an undispatched claim without releasing its admitted subject.

    A newer waiting window for the same conversation supersedes the parked
    snapshot. Otherwise retain its exact review identity at the queue tail.
    """
    from . import adaptive_sim as adaptive
    from .supervisor import store_lock
    if claim.phase != "claimed" or claim.result is not None or claim.terminal is not None:
        raise ValueError("Only undispatched claims may be parked")
    with store_lock(store, "queue"):
        current = ReviewClaim.model_validate_json(store.get_meta(CLAIM_META) or "{}")
        if current.attempt_id != claim.attempt_id or current.job.get("review_id") != claim.job.get("review_id"):
            raise ValueError("Review claim changed before parking")
        queue = _list(store, QUEUE_META)
        conv = claim.job.get("conversation_id")
        newer = any(job.get("conversation_id") == conv for job in queue)
        if not newer:
            queue.append(claim.job)
        cap = max(1, config.sim.max_queue)
        evicted = ([claim.job] if newer else []) + queue[:-cap]
        queue = queue[-cap:]
        control = adaptive.read_control(store)
        for job in evicted:
            adaptive.record_advice(control, config.sim.adaptive, job, status="discarded",
                                   reason="superseded" if job is claim.job and newer else "saturation")
        retained = {job.get("conversation_id") for job in queue}
        store.conn.execute("BEGIN IMMEDIATE")
        try:
            _put(store, QUEUE_META, queue)
            adaptive.put_control(store, control, config.sim.adaptive)
            for job in evicted:
                conversation = job.get("conversation_id")
                if conversation and conversation not in retained:
                    store.conn.execute("DELETE FROM meta WHERE key=?", ("sim.admission." + conversation,))
            store.conn.execute("DELETE FROM meta WHERE key=?", (CLAIM_META,))
            store.conn.commit()
        except BaseException:
            store.conn.rollback()
            raise


def _retry_key() -> str:
    """Metadata keys cannot be rewritten by a mask scan. Check every candidate."""
    for prefix in _RETRY_PREFIXES:
        key = prefix + uuid4().hex
        if redact_text(key) == key:
            return key
    raise ValueError("No unmasked metadata key for a pending health receipt")


def _put_receipt(store, receipt: ReviewReceipt) -> None:
    """Keep unsettled health work when replacing the latest receipt in this transaction."""
    key = "sim.receipt." + receipt.conversation_id
    prior = store.get_meta(key)
    if prior:
        old = ReviewReceipt.model_validate_json(prior)
        if old.health_pending:
            # Separate scans can replace distinct attempt IDs with the same
            # $NAME. Allocate a fresh key and never overwrite another retry.
            payload = json.dumps(redact(old.model_dump(exclude={"result"})))
            store.conn.execute("INSERT INTO meta(key,value) VALUES (?,?)", (_retry_key(), payload))
    _put(store, key, receipt.model_dump())


def acknowledge(store, claim: ReviewClaim, *, state: str, reason: str,
                health_state: str, health_reason: str, config=None, outcome: str = "neutral") -> list[dict]:
    """Commit the exact claim's result, advisory and removal in one transaction."""
    from .supervisor import store_lock
    from . import adaptive_sim as adaptive
    config = config or store.config
    settings = config.sim.adaptive
    job = claim.job
    conv = str(job.get("conversation_id") or "")
    completed = datetime.now(timezone.utc)
    receipt = ReviewReceipt(attempt_id=claim.attempt_id, conversation_id=conv,
                            review_id=job.get("review_id"), scope=job.get("scope"),
                            state=state, reason=reason, health_state=health_state,
                            health_reason=health_reason, completed_at=completed.isoformat(timespec="microseconds"),
                            health_at=completed.timestamp(), result=claim.result)
    with store_lock(store, "queue"):
        current = ReviewClaim.model_validate_json(store.get_meta(CLAIM_META) or "{}")
        if (current.attempt_id != claim.attempt_id or current.job.get("conversation_id") != conv
                or current.job.get("review_id") != job.get("review_id")):
            raise ValueError("Review claim changed before acknowledgment")
        pending = _list(store, PENDING_META)
        superseded = []
        if claim.pending is not None:
            # A new admission gets a fresh review ID. Matching mask labels
            # cannot establish that the pending advice belongs to this claim.
            masked_id = _masked(receipt.review_id or "")
            superseded = [p for p in pending if p.get("conversation_id") == conv
                          and (masked_id or p.get("review_id") != receipt.review_id)]
            pending = [p for p in pending if p.get("conversation_id") != conv] + [claim.pending]
            receipt.discarded = [DiscardedReview(review_id=p["review_id"], scope=p.get("scope"))
                                 for p in superseded if isinstance(p.get("review_id"), str) and p["review_id"]]
        # All adaptive facts share the exact terminal commit and claim identity.
        control = adaptive.read_control(store)
        clock = adaptive.now()
        adaptive.apply_outcome(control, settings, str(store.db_path), conv,
                               str(job.get("review_id") or claim.attempt_id), outcome, clock)
        evicted = pending[:-max(1, config.sim.max_queue)]
        pending = pending[-max(1, config.sim.max_queue):]
        for previous in superseded + evicted:
            adaptive.record_advice(control, settings, previous, status="discarded",
                                   reason="superseded" if previous in superseded else "saturation", clock=clock)
        if claim.pending is not None:
            adaptive.record_advice(control, settings, claim.pending, clock=clock)
        store.conn.execute("BEGIN IMMEDIATE")
        try:
            adaptive.put_control(store, control, settings)
            if claim.pending is not None:
                _put(store, PENDING_META, pending)
            if conv:
                state_key = "supervisor.state." + conv
                previous = json.loads(store.get_meta(state_key) or "{}")
                updated = {**previous, "state": state, "reason": reason, "updated_at": receipt.completed_at}
                if health_state in {"completed", "reviewed_quiet"}:
                    updated["reviewed_at"] = receipt.completed_at
                _put(store, state_key, updated)
            _put_receipt(store, receipt)
            store.conn.execute("DELETE FROM meta WHERE key=?", (CLAIM_META,))
            store.conn.commit()
        except BaseException:
            store.conn.rollback()
            raise
    return superseded


def _invalid_health_scope(scope: dict[str, Any] | None) -> bool:
    """Use health's own validation to distinguish rejection from a busy writer."""
    from .supervisor_health import _scope

    if scope is None:
        return False  # Unscoped events are settled by record_health.
    try:
        _scope(scope)
    except (ValueError, TypeError, OSError, RuntimeError):
        # Includes malformed fields and paths that cannot be resolved.
        return True
    return False


def _save_health_progress(store, key: str, receipt: ReviewReceipt) -> None:
    # A newly configured mask can match an existing metadata key.
    # Update only the redacted value, never reinsert the identifier.
    store.conn.execute("UPDATE meta SET value=? WHERE key=?",
                       (json.dumps(redact(receipt.model_dump())), key))
    store.conn.commit()


def flush_receipts(store) -> None:
    """Replay terminal health output after an interrupted post-commit handoff."""
    from .supervisor import record_health
    # Snapshot the keys before updating or deleting receipts. Try new work
    # first, then the oldest failures, at most once per flush.
    retry_filter = " OR ".join("key GLOB ?" for _ in _RETRY_PREFIXES)
    rows = store.conn.execute(
        f"""SELECT key, displaced FROM (
               SELECT key, value, 0 AS displaced FROM meta
               WHERE key GLOB 'sim.receipt.*' AND COALESCE(json_extract(value, '$.health_pending'), 1)
               UNION ALL
               SELECT key, value, 1 FROM meta WHERE {retry_filter}
           ) ORDER BY CAST(json_extract(value, '$.health_failed_at') AS REAL)""",
        tuple(prefix + "*" for prefix in _RETRY_PREFIXES),
    ).fetchall()
    # Invalid scopes fail before the health database is opened. After one
    # rejection, defer all such scopes together, even across projects. Only
    # a failure with a valid scope can signal contention at the writer.
    invalid_rejected = False
    failed_scopes = []
    retry_deadline = time.monotonic() + 1

    def retries_exhausted() -> bool:
        return len(failed_scopes) + int(invalid_rejected) >= HEALTH_BATCH_SIZE or (
            bool(failed_scopes) and time.monotonic() >= retry_deadline
        )

    for receipt_key, displaced in rows:
        if retries_exhausted():
            return
        receipt = ReviewReceipt.model_validate_json(store.get_meta(receipt_key))
        needs_timestamp = receipt.health_at is None
        timestamp = receipt.ensure_health_timestamp()
        events = [
            (item.scope, item.review_id, "discarded", "superseded", ":discarded:superseded")
            for item in receipt.discarded
        ]
        events.append((receipt.scope, receipt.review_id, receipt.health_state, receipt.health_reason, ":result"))
        # A discard and its replacement can belong to different scopes. Keep
        # only unfinished slots, with untried events ahead of slow failures.
        pending = receipt.health_retry_order()
        receipt.pending_health_ids = None
        receipt.pending_health_slots = pending
        deferred, failed = [], []
        for slot in pending:
            scope, review_id, state, reason, suffix = events[slot]
            if (scope in failed_scopes or retries_exhausted()
                    or (invalid_rejected and _invalid_health_scope(scope))):
                deferred.append(slot)
                continue
            key = review_id or receipt.attempt_id
            if _masked(key):
                # A mask label is not a unique event ID. Pin an opaque ID
                # before sending so a crash or displacement cannot change it.
                if receipt.health_nonce is None:
                    receipt.health_nonce = uuid4().hex
                    _save_health_progress(store, receipt_key, receipt)
                key = f"{receipt.health_nonce}:{slot}"
            if record_health(
                scope, "review", source="worker", state=state, reason=reason,
                review_id=review_id, timestamp=timestamp, event_id=key + suffix,
            ) is False:
                if _invalid_health_scope(scope):
                    invalid_rejected = True
                else:
                    failed_scopes.append(scope)
                failed.append(slot)
        # A deferred legacy receipt still needs its first observation pinned.
        if deferred and deferred == pending and not needs_timestamp:
            continue
        receipt.pending_health_slots = deferred + failed
        receipt.health_pending = bool(receipt.pending_health_slots)
        if failed:
            receipt.health_failed_at = time.time()
        if displaced and not receipt.health_pending:
            store.conn.execute("DELETE FROM meta WHERE key=?", (receipt_key,))
            store.conn.commit()
        else:
            _save_health_progress(store, receipt_key, receipt)
