"""Durable single-worker review claims and exact completion acknowledgments."""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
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
_RESULT = ":result"
_SUPERSEDED = ":discarded:superseded"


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


def _health_scope_id(scope: dict[str, Any] | None) -> str | None:
    from .supervisor_health import _scope

    if not isinstance(scope, dict):
        return None
    try:
        normalized = _scope(scope)
    except (ValueError, TypeError, OSError, RuntimeError):
        # Invalid scopes must not block the queue's terminal commit.
        return None
    return hashlib.sha256(json.dumps(normalized, sort_keys=True).encode()).hexdigest()


def _event_key(scope_id: str, event_id: str) -> str:
    """The scoped deduplication key used by supervisor_health.record."""
    return hashlib.sha256(json.dumps([scope_id, "review", event_id]).encode()).hexdigest()


class HealthIdentity(BaseModel):
    """Only the registry's one-way identifiers survive a masked review ID."""
    scope_id: str | None = None
    review_hash: str | None = None
    completion_key: str | None = None
    discard_key: str | None = None

    @field_validator("*", mode="before")
    @classmethod
    def _digest(cls, value: Any) -> str | None:
        # Scans can replace field names or values. Never bind a label or
        # arbitrary job text into the registry's closed identifier fields.
        return value if isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) else None

    @classmethod
    def for_job(cls, job: dict) -> HealthIdentity | None:
        if job.get("health_identity"):
            return cls.model_validate(job["health_identity"])
        return cls.capture(job.get("review_id"), job.get("scope"))

    @classmethod
    def capture(cls, review_id: str | None, scope: dict | None) -> HealthIdentity | None:
        from .supervisor_health import _details

        if not isinstance(review_id, str) or not review_id or _masked(review_id):
            return None
        scope_id = _health_scope_id(scope)
        if scope_id is None:
            return None
        return cls(scope_id=scope_id, review_hash=_details("review", {"review_id": review_id})["review_id"],
                   completion_key=_event_key(scope_id, review_id + _RESULT),
                   discard_key=_event_key(scope_id, review_id + _SUPERSEDED))


class DiscardedReview(BaseModel):
    review_id: str
    scope: dict[str, Any] | None = None
    health_identity: HealthIdentity | None = None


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
    health_identity: HealthIdentity | None = None

    @classmethod
    def from_meta(cls, raw: str) -> ReviewReceipt:
        # An older numeric slot list can already have been replaced in full
        # by an unquoted $NAME. Treat just that marker as unknown progress
        # and let the original event keys deduplicate the replay.
        raw = re.sub(r'("pending_health_slots"\s*:\s*)\$[A-Za-z_][A-Za-z0-9_]*(?=\s*[,}])',
                     r'\1null', raw)
        return cls.model_validate_json(raw)

    def pin_legacy_identities(self) -> bool:
        """Bind still-readable IDs before moving or replaying older receipts."""
        changed = False
        for item in [*self.discarded, self]:
            if item.health_identity is None:
                identity = HealthIdentity.capture(item.review_id, item.scope)
                if identity is not None:
                    item.health_identity = identity
                    changed = True
        return changed

    @field_serializer("pending_health_slots", when_used="unless-none")
    def _serialize_health_slots(self, slots: list[int]) -> list[str]:
        # A literal mask such as [0] would replace the entire JSON array
        # with an unquoted $NAME. Both old and quoted indices load as ints.
        return [str(slot) for slot in slots]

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
            if saved.endswith(_RESULT):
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
    if key == QUEUE_META:
        # Capture the hook's identity before a maintenance scan can mask a
        # waiting job, including when the worker starts in another process.
        value = [dict(job, health_identity=identity.model_dump())
                 if (identity := HealthIdentity.for_job(job)) else job for job in value]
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
        old = ReviewReceipt.from_meta(prior)
        if old.health_pending:
            old.pin_legacy_identities()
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
                            health_identity=HealthIdentity.for_job(job),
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
            advice = claim.pending
            if receipt.health_identity is not None:
                advice = dict(advice, health_identity=receipt.health_identity.model_dump())
            pending = [p for p in pending if p.get("conversation_id") != conv] + [advice]
            receipt.discarded = [DiscardedReview(review_id=p["review_id"], scope=p.get("scope"),
                                                  health_identity=HealthIdentity.for_job(p))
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
    return scope is not None and _health_scope_id(scope) is None


def _save_health_progress(store, key: str, previous: str, receipt: ReviewReceipt) -> str | None:
    # A scan can rewrite the value while health is recording. Never put
    # unmasked data back or acknowledge a replacement from a stale snapshot.
    value = json.dumps(redact(receipt.model_dump()))
    with store.conn:
        changed = store.conn.execute("UPDATE meta SET value=? WHERE key=? AND value=?",
                                     (value, key, previous))
    return value if changed.rowcount else None


def _record_masked(identity: HealthIdentity, scope: dict, suffix: str, **details) -> bool:
    """Settle a masked event against its original admission, without unmasking it."""
    from . import supervisor_health as health
    from .config import record_degraded
    from .supervisor import record_health

    original = identity.completion_key if suffix == _RESULT else identity.discard_key
    if (not original or not identity.review_hash or not identity.scope_id
            or identity.scope_id != _health_scope_id(scope)):
        return record_health(scope, "review", **details)
    # Use a stable event ID even if a second scan masks the receipt nonce
    # between committing the opaque event and binding it to the admission.
    details["event_id"] = "masked:" + original + suffix
    try:
        # Follow record_automatic's opt-in boundary. Never create a default
        # registry for a disabled monitor.
        if not os.environ.get("KIN_HEALTH_DIR") and not health.settings()["enabled"]:
            return record_health(scope, "review", **details)
        with health._db() as conn:
            # A previous unmasked send may have committed just before the
            # worker stopped. In that case even the first alias would duplicate it.
            if conn.execute("SELECT 1 FROM events WHERE scope_id=? AND event_key=?",
                            (identity.scope_id, original)).fetchone():
                return True
            if record_health(scope, "review", **details) is False:
                return False
            # record_health hashes both inputs. Rebind only this worker's
            # opaque event to the hashes the registry would have computed
            # before masking. Until this commits, the pinned alias deduplicates
            # another attempt. Afterwards the original key above does.
            alias = _event_key(identity.scope_id, details["event_id"])
            changed = conn.execute(
                """UPDATE events SET event_key=?, details=json_set(details, '$.review_id', ?)
                   WHERE scope_id=? AND kind='review' AND event_key=?
                     AND json_extract(details, '$.source')='worker'""",
                (original, identity.review_hash, identity.scope_id, alias),
            )
            if changed.rowcount != 1:
                raise ValueError("Missing masked worker health event")
        return True
    except (sqlite3.Error, OSError, ValueError, RuntimeError) as error:
        record_degraded("health", error)
        return False


def flush_receipts(store) -> None:
    """Replay terminal health output after an interrupted post-commit handoff."""
    from .supervisor import record_health
    # Snapshot the keys before updating or deleting receipts. Try new work
    # first, then the oldest failures, at most once per flush.
    retry_filter = " OR ".join("key GLOB ?" for _ in _RETRY_PREFIXES)
    # A masked legacy slot list needs the compatibility reader above. Keep
    # those rows eligible without feeding malformed JSON to json_extract.
    rows = store.conn.execute(
        f"""SELECT key, displaced FROM (
               SELECT key, key NOT GLOB 'sim.receipt.*' AS displaced,
                      CASE WHEN json_valid(value) THEN value END AS data
               FROM meta WHERE key GLOB 'sim.receipt.*' OR {retry_filter}
           ) WHERE displaced OR COALESCE(json_extract(data, '$.health_pending'), 1)
           ORDER BY CAST(json_extract(data, '$.health_failed_at') AS REAL)""",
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
        raw = store.get_meta(receipt_key)
        if raw is None:
            continue
        receipt = ReviewReceipt.from_meta(raw)
        if not receipt.health_pending:
            continue
        needs_timestamp = receipt.health_at is None
        timestamp = receipt.ensure_health_timestamp()
        events = [
            (item, "discarded", "superseded", _SUPERSEDED)
            for item in receipt.discarded
        ]
        events.append((receipt, receipt.health_state, receipt.health_reason, _RESULT))
        # A discard and its replacement can belong to different scopes. Keep
        # only unfinished slots, with untried events ahead of slow failures.
        pending = receipt.health_retry_order()
        receipt.pending_health_ids = None
        receipt.pending_health_slots = pending
        if receipt.pin_legacy_identities():
            raw = _save_health_progress(store, receipt_key, raw, receipt)
            if raw is None:
                continue
        deferred, failed = [], []
        for slot in pending:
            item, state, reason, suffix = events[slot]
            scope, review_id = item.scope, item.review_id
            if (scope in failed_scopes or retries_exhausted()
                    or (invalid_rejected and _invalid_health_scope(scope))):
                deferred.append(slot)
                continue
            key = review_id or receipt.attempt_id
            identity = None
            if _masked(key):
                # A mask label is not a unique event ID. Pin an opaque ID
                # before sending so a crash or displacement cannot change it.
                if receipt.health_nonce is None:
                    receipt.health_nonce = uuid4().hex
                    raw = _save_health_progress(store, receipt_key, raw, receipt)
                    if raw is None:
                        break  # Retry the changed receipt from disk next time.
                key = f"{receipt.health_nonce}:{slot}"
                identity = item.health_identity
                if identity is not None:
                    review_id = key
            details = dict(source="worker", state=state, reason=reason, review_id=review_id,
                           timestamp=timestamp, event_id=key + suffix)
            if identity is not None:
                settled = _record_masked(identity, scope, suffix, **details)
            else:
                settled = record_health(scope, "review", **details)
            if settled is False:
                if _invalid_health_scope(scope):
                    invalid_rejected = True
                else:
                    failed_scopes.append(scope)
                failed.append(slot)
        # A deferred legacy receipt still needs its first observation pinned.
        if raw is None or (deferred and deferred == pending and not needs_timestamp):
            continue
        receipt.pending_health_slots = deferred + failed
        receipt.health_pending = bool(receipt.pending_health_slots)
        if failed:
            receipt.health_failed_at = time.time()
        if displaced and not receipt.health_pending:
            with store.conn:
                store.conn.execute("DELETE FROM meta WHERE key=? AND value=?", (receipt_key, raw))
        else:
            _save_health_progress(store, receipt_key, raw, receipt)
