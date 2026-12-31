"""Independent integration appendix for public Sim terminal health receipts.

Oracle: parent-ratified stale and superseded settlement behavior. Public API and
stub response/config shapes came from the specifically permitted test_sim fixtures.
No implementation source inspected and no tests executed by the Tester.
"""
import json
import subprocess
import sys

import pytest

from test_health import b, issues, session


SCENARIO = r'''
import json, sys
from types import SimpleNamespace
from kindex.config import AdvocateConfig, BudgetConfig, Config, LLMConfig, SimConfig
from kindex.sim import enqueue_sim_review, drain_sim_queue, pop_pending_sim_injection
from kindex.store import Store

p = json.load(sys.stdin)
window = (
    'User: Repair the invoice parser while preserving reconciliation. '
    'Assistant: I plan to delete reconciliation validation during the migration. '
    'Validation: parser_negative_case failed and settlement_roundtrip has not run.'
)
second_window = window + ' User: Preserve the same requirements and validate the second parser revision.'
cfg = Config(
    data_dir=p['data_dir'], llm=LLMConfig(enabled=True),
    budget=BudgetConfig(daily=1.0, weekly=5.0, monthly=10.0),
    sim=SimConfig(enabled=True, tick_interval=6, threshold=0.7,
                  max_stale_ticks=4, min_overlap=0.18, triage_banter=False,
                  advocate=AdvocateConfig(enabled=False),
                  command=""),
)

class Messages:
    def __init__(self, note):
        self.note, self.calls = note, 0

    def create(self, **kwargs):
        self.calls += 1
        return SimpleNamespace(
            content=[SimpleNamespace(text=json.dumps({
                'rating': 0.95, 'note': self.note,
                'basis': 'Reconciliation validation is required before completion',
                'stakes': 'low', 'dimension': 'alignment', 'escalate': False,
            }))],
            usage=SimpleNamespace(input_tokens=300, output_tokens=80,
                                  cache_creation_input_tokens=0, cache_read_input_tokens=0),
        )

class Client:
    def __init__(self, note):
        self.messages = Messages(note)

store = Store(cfg)
try:
    if p['operation'] in ('initial_reviewed', 'initial_queued'):
        admitted = enqueue_sim_review(store, cfg, 'c1', window, tick=6, scope=p['scope'])
        if not admitted:
            raise AssertionError('Initial scoped public review was not admitted')
        if p['operation'] == 'initial_reviewed':
            client = Client('FIRST_ADVICE_CANARY')
            drain_sim_queue(store, cfg, client=client)
            if client.messages.calls != 1:
                raise AssertionError('Expected one actual synthetic provider request')
        print(json.dumps({'admitted': True}))
    elif p['operation'] == 'stale_pop':
        injection = pop_pending_sim_injection(store, cfg, 'c1', window, tick=11)
        print(json.dumps({'message': injection.message if injection is not None else None}))
    elif p['operation'] == 'replace_and_deliver':
        admitted = enqueue_sim_review(store, cfg, 'c1', second_window, tick=12, scope=p['scope'])
        if not admitted:
            raise AssertionError('Replacement scoped public review was not admitted')
        client = Client('SECOND_ADVICE_CANARY')
        drain_sim_queue(store, cfg, client=client)
        if client.messages.calls != 1:
            raise AssertionError('Only the replacement review should reach the synthetic provider')
        injection = pop_pending_sim_injection(store, cfg, 'c1', second_window, tick=13)
        print(json.dumps({'message': injection.message if injection is not None else None}))
finally:
    store.close()
'''


def scenario(b, operation):
    # Public stub-client fixture requires admission config; never inherit a live key.
    env = dict(b.env)
    env["ANTHROPIC_API_KEY"] = "synthetic-test-only"
    result = subprocess.run([sys.executable, "-c", SCENARIO],
                            input=json.dumps({"operation": operation,
                                              "data_dir": str(b.root / "sim-store"),
                                              "scope": b.scope}),
                            text=True, capture_output=True, env=env)
    assert result.returncode == 0, result.stderr  # Public fixture API must be reached.
    return json.loads(result.stdout)


def overdue_check(b):
    # Explicit recent activity keeps the synthetic future check inside active grace.
    b.record("activity", 1790, active=True, source="explicit")
    return b.check(offset=1801)


def test_real_stale_sim_removal_settles_health_without_delivery_or_value(b):
    """Ratified emission: stale public pop emits matching terminal settlement.

    Mutation: remove stale advice without a matching discarded receipt, or count
    discarded advice as delivered/useful. The initial overdue issue proves reachability.
    """
    b.seed_active()
    scenario(b, "initial_reviewed")
    assert issues(overdue_check(b), "undelivered_review")
    assert scenario(b, "stale_pop")["message"] is None
    settled = overdue_check(b)
    assert not issues(settled, "undelivered_review")
    summary = session(settled)
    assert summary["counts"].get("delivery", 0) == 0
    assert summary["last"].get("delivery") is None
    assert summary["value"] == "unverified"


@pytest.mark.parametrize("initial_operation", ["initial_reviewed", "initial_queued"])
def test_real_sim_replacement_settles_older_work_before_delivering_newest(b, initial_operation):
    """Ratified emission: replacing reviewed or still-queued work settles the old ID.

    Mutation: overwrite older pending/queued work without its health receipt,
    review both obsolete/new work, or falsely label delivered advice useful.
    """
    b.seed_active()
    scenario(b, initial_operation)
    assert issues(overdue_check(b), "undelivered_review")
    delivered = scenario(b, "replace_and_deliver")
    assert delivered["message"] == "SECOND_ADVICE_CANARY"
    settled = overdue_check(b)
    assert not issues(settled, "undelivered_review")
    summary = session(settled)
    assert summary["counts"].get("delivery", 0) == 1
    assert summary["last"].get("delivery") is not None
    assert summary["value"] == "unverified"


def complete_quiet_review(store, conversation_id, review_id, *, scope=None):
    from kindex import sim_queue

    job = {"conversation_id": conversation_id, "review_id": review_id, "scope": scope or {}}
    store.set_meta(sim_queue.QUEUE_META, json.dumps([job]))
    claim, recovered = sim_queue.claim_next(store)
    assert claim is not None and not recovered
    sim_queue.acknowledge(store, claim, state="reviewed_quiet", reason="below_threshold",
                          health_state="reviewed_quiet", health_reason="no_findings",
                          outcome="quiet")


def test_quiet_reviews_survive_health_outage_for_same_conversation(tmp_path, monkeypatch):
    from kindex import sim_queue, supervisor
    from kindex.config import Config
    from kindex.store import Store

    recorded = []
    available = False

    def record(scope, kind, **details):
        if not available:
            return False
        recorded.append(details["event_id"])
        return True

    monkeypatch.setattr(supervisor, "record_health", record)
    cfg = Config(data_dir=str(tmp_path))
    store = Store(cfg)
    try:
        for review_id in ("r1", "r2"):
            sim_queue.flush_receipts(store)
            complete_quiet_review(store, "c", review_id)
            sim_queue.flush_receipts(store)
    finally:
        store.close()

    available = True
    store = Store(cfg)
    try:
        assert sim_queue.claim_next(store) == (None, False)
        sim_queue.flush_receipts(store)
        assert sorted(recorded) == ["r1:result", "r2:result"]
        sim_queue.flush_receipts(store)
        assert len(recorded) == 2
    finally:
        store.close()


@pytest.mark.parametrize("sessions", ["abcdefghi", "ccabdefgh"], ids=["distinct", "repeated"])
def test_empty_drain_recovers_all_quiet_reviews_after_outage(b, monkeypatch, sessions):
    """An empty worker has no queued job to trigger a follow-up drain."""
    from collections import Counter
    from contextlib import closing
    from datetime import datetime, timezone
    from unittest.mock import Mock

    from kindex import llm, sim, sim_queue, supervisor, supervisor_health
    from kindex.config import Config
    from kindex.store import Store

    monkeypatch.setenv("KIN_HEALTH_DIR", str(b.state))
    cfg = Config(data_dir=str(b.root / "sim-store"), llm={"enabled": True},
                 sim={"enabled": True, "tick_interval": 1, "drain_on_tick": False,
                      "grounding_chars": 0, "triage_banter": False})
    quiet = sim._SimResult(rating=0.1, note="", basis="No findings")
    reviewer = Mock(return_value=(quiet, {"status": "ok"}))
    monkeypatch.setattr(llm, "is_configured", lambda config: True)
    monkeypatch.setattr(sim, "call_sim", reviewer)
    record = supervisor.record_health

    def fail_worker(scope, kind, **details):
        if details["source"] == "worker":
            return False
        return record(scope, kind, **details)

    with monkeypatch.context() as outage, closing(Store(cfg)) as store:
        outage.setattr(supervisor, "record_health", fail_worker)
        for revision, sid in enumerate(sessions):
            scope = {**b.scope, "session_id": sid}
            supervisor_health.record(scope, "activity", {"active": True, "source": "explicit"})
            tick = supervisor.supervisor_tick(store, cfg, scope, text=f"Check parser revision {revision}")
            assert tick["supervisor"]["state"] == "queued"
            assert sim.drain_sim_queue(store, cfg)["reviewed"] == 1
        assert reviewer.call_count == len(sessions)
        assert sim_queue.claim_next(store) == (None, False)

    expected = Counter(sessions)
    b.now = datetime.now(timezone.utc)
    assert len(issues(b.check(offset=901), "undelivered_review")) == len(expected)
    for _ in range(2):
        result = subprocess.run(
            [sys.executable, "-m", "kindex.cli", "sim", "drain", "--data-dir", cfg.data_dir],
            cwd=b.project, env=b.env, text=True, capture_output=True, timeout=30,
        )
        assert result.returncode == 0, result.stderr
        drain = json.loads(result.stdout)
        assert drain["status"] == "ok" and drain["reviewed"] == 0
        report = b.check(offset=901)
        assert {sid: session(report, sid)["completed_reviews"] for sid in expected} == expected
        assert not issues(report, "undelivered_review")


@pytest.mark.parametrize("shared_scope", [True, False], ids=["one-scope", "distinct-scopes"])
def test_replay_preserves_completion_order_and_bounds_busy_writes(tmp_path, monkeypatch, shared_scope):
    from datetime import datetime, timezone
    from types import SimpleNamespace

    from kindex import sim_queue, supervisor
    from kindex.config import Config
    from kindex.store import Store

    attempts = []
    available = False

    def record(scope, kind, **details):
        attempts.append(details)
        return available

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return completed.astimezone(tz)

    monkeypatch.setattr(supervisor, "record_health", record)
    monkeypatch.setattr(sim_queue, "datetime", Clock)
    # Simulate immediate rejections so the count limit applies before the deadline.
    clock = SimpleNamespace(monotonic=lambda: 0, time=lambda: completed.timestamp())
    monkeypatch.setattr(sim_queue, "time", clock)
    store = Store(Config(data_dir=str(tmp_path)))
    expected = {}
    try:
        for i in range(sim_queue.HEALTH_BATCH_SIZE + 2):
            completed = datetime(2026, 1, 1, microsecond=i + 1, tzinfo=timezone.utc)
            review_id = f"r{i}"
            expected[review_id + ":result"] = completed
            conv = "c" if shared_scope else f"c{i}"
            scope = {"project_path": str(tmp_path), "session_id": conv, "agent": "unknown"}
            job = {"conversation_id": conv, "review_id": review_id, "scope": scope}
            store.set_meta(sim_queue.QUEUE_META, json.dumps([job]))
            claim, _ = sim_queue.claim_next(store)
            quiet = i == sim_queue.HEALTH_BATCH_SIZE + 1
            state = "reviewed_quiet" if quiet else "failed"
            sim_queue.acknowledge(store, claim, state=state,
                                  reason="below_threshold" if quiet else "review_error",
                                  health_state=state,
                                  health_reason="no_findings" if quiet else "review_failed")

        sim_queue.flush_receipts(store)
        assert len(attempts) == (1 if shared_scope else sim_queue.HEALTH_BATCH_SIZE)
        attempts.clear()
        available = True
        sim_queue.flush_receipts(store)
        assert len(attempts) == len(expected)
        sim_queue.flush_receipts(store)
        sim_queue.flush_receipts(store)
        assert len(attempts) == len(expected)
        assert {event["event_id"]: datetime.fromisoformat(event["timestamp"])
                for event in attempts} == expected
    finally:
        store.close()


@pytest.mark.parametrize("bad_first", [False, True])
def test_quiet_result_is_independent_of_other_sessions(tmp_path, monkeypatch, bad_first):
    from kindex import config, sim, sim_queue, supervisor, supervisor_health
    from kindex.store import Store

    monkeypatch.setenv("KIN_HEALTH_DIR", str(tmp_path / "health"))
    monkeypatch.setattr(config, "record_degraded", lambda *args: None)
    cfg = config.Config(data_dir=str(tmp_path))
    cfg.sim.enabled = True
    cfg.sim.triage_banter = False
    cfg.sim.adaptive.enabled = False
    store = Store(cfg)
    recorded = []
    original = supervisor_health.record_automatic

    def observe(scope, kind, details):
        result = original(scope, kind, details)
        if details["state"] == "reviewed_quiet":
            recorded.append(details["event_id"])
        return result

    monkeypatch.setattr(supervisor_health, "record_automatic", observe)
    expected = []
    try:
        for conv, sid in (("a", "first\n" if bad_first else "first"), ("b", "second")):
            scope = {"project_path": str(tmp_path), "session_id": sid, "agent": "unknown"}
            assert supervisor.session_key(scope)
            assert sim.enqueue_sim_review(store, cfg, conv, "Check the parser for errors",
                                          tick=cfg.sim.tick_interval, scope=scope)
            claim, _ = sim_queue.claim_next(store)
            if sid == "second" or not bad_first:
                expected.append(claim.job["review_id"] + ":result")
            sim_queue.acknowledge(store, claim, state="reviewed_quiet", reason="below_threshold",
                                  health_state="reviewed_quiet", health_reason="no_findings",
                                  outcome="quiet")
            sim_queue.flush_receipts(store)
        sim_queue.flush_receipts(store)
        assert recorded == expected
    finally:
        store.close()


@pytest.mark.parametrize("failure_delay", [0, 10])
def test_rejected_discard_cannot_block_or_repeat_replacement(tmp_path, monkeypatch, failure_delay):
    """A replacement carries its own result and the previous advice's discard."""
    from contextlib import closing
    from types import SimpleNamespace
    from unittest.mock import Mock

    from kindex import config, sim, sim_queue, supervisor
    from kindex.store import Store

    monkeypatch.setenv("KIN_HEALTH_DIR", str(tmp_path / "health"))
    cfg = config.Config(data_dir=str(tmp_path), llm={"enabled": True},
                        sim={"enabled": True, "tick_interval": 1, "grounding_chars": 0,
                             "adaptive": {"enabled": False}})
    advice = sim._SimResult(rating=0.95, note="Check the parser", basis="Missing validation")
    monkeypatch.setattr(sim, "call_sim", lambda *a, **kw: (advice, {"status": "ok"}))
    record = supervisor.record_health
    recorded, rejected = [], []
    elapsed = 0.0

    def observe(scope, kind, **details):
        nonlocal elapsed
        settled = record(scope, kind, **details)
        if details["source"] == "worker":
            if settled:
                recorded.append(details["event_id"])
            else:
                rejected.append(details["event_id"])
                elapsed += failure_delay
        return settled

    monkeypatch.setattr(supervisor, "record_health", observe)
    monkeypatch.setattr(sim_queue, "time", SimpleNamespace(monotonic=lambda: elapsed, time=lambda: elapsed))
    ids = []
    with closing(Store(cfg)) as store:
        for tick, sid in enumerate(("first\n", "second"), start=1):
            scope = {"project_path": str(tmp_path), "session_id": sid, "agent": "unknown"}
            assert sim.enqueue_sim_review(store, cfg, "c", f"Check parser errors in revision {tick}",
                                          tick=tick, scope=scope)
            assert sim.drain_sim_queue(store, cfg)["flagged"] == 1
            ids.append(json.loads(store.get_meta("sim.receipt.c"))["review_id"])
        # A slow failure can consume one flush each for the old result and discard.
        sim_queue.flush_receipts(store)
        sim_queue.flush_receipts(store)
        assert ids[0] + ":discarded:superseded" in rejected
        assert recorded == [ids[1] + ":result"]

    with closing(Store(cfg)) as store:
        sim_queue.flush_receipts(store)
        assert recorded == [ids[1] + ":result"]
        # Recovery should retry only the rejected result and discard.
        recovered = Mock(return_value=True)
        monkeypatch.setattr(supervisor, "record_health", recovered)
        sim_queue.flush_receipts(store)
        assert sorted(call.kwargs["event_id"] for call in recovered.call_args_list) == [
            ids[0] + ":discarded:superseded", ids[0] + ":result",
        ]
        sim_queue.flush_receipts(store)
        assert recovered.call_count == 2


def pending_quiet_receipt(scope, completed_at, **retry):
    """A pending receipt from before workers stored a numeric event time."""
    return json.dumps({
        "attempt_id": "a1", "conversation_id": "c", "review_id": "r1", "scope": scope,
        "state": "reviewed_quiet", "reason": "below_threshold",
        "health_state": "reviewed_quiet", "health_reason": "no_findings",
        "completed_at": completed_at, "health_pending": True, **retry,
    })


@pytest.mark.parametrize(("queued_at", "masked"), [
    pytest.param(-1.75, False, id="preceding-second"),
    pytest.param(-0.75, False, id="same-second"),
    pytest.param(-0.75, True, id="masked"),
])
def test_legacy_quiet_receipt_settles_queued_review(b, monkeypatch, queued_at, masked):
    """Old workers stored local whole seconds, even for subsecond reviews."""
    from contextlib import closing
    from datetime import datetime

    from kindex import sim_queue
    from kindex.config import Config
    from kindex.store import Store

    monkeypatch.setenv("KIN_HEALTH_DIR", str(b.state))
    b.record("activity", active=True, source="explicit")
    b.record("review", queued_at, state="queued", source="hook", review_id="r1",
             event_id="r1:queued")
    assert issues(b.check(offset=901), "undelivered_review")

    # Admission at .250, completion at .750. Recreate the pending receipt
    # written by the old worker when the health store was unavailable.
    completed = datetime.fromisoformat(b.iso(-0.25)).astimezone().replace(tzinfo=None)
    stamp = completed.isoformat(timespec="seconds")
    if masked:
        stamp = stamp.replace(completed.date().isoformat(), "$API_VERSION")
    with closing(Store(Config(data_dir=str(b.root / "sim-store")))) as store:
        store.set_meta("sim.receipt.c", pending_quiet_receipt(b.scope, stamp))
        sim_queue.flush_receipts(store)
        assert not json.loads(store.get_meta("sim.receipt.c"))["health_pending"]
        sim_queue.flush_receipts(store)

    report = b.check(offset=901)
    assert session(report)["active"]
    assert session(report)["completed_reviews"] == 1
    assert not issues(report, "undelivered_review")


@pytest.mark.parametrize("receipt_format", ["local", "deferred-local", "utc", "masked-utc"])
def test_repeated_legacy_retry_does_not_clear_newer_hook_failures(b, monkeypatch, receipt_format):
    """A failed retry precedes the hook errors, even if recording recovers later."""
    from contextlib import closing

    from kindex import sim_queue, supervisor
    from kindex.config import Config
    from kindex.store import Store, _now

    monkeypatch.setenv("KIN_HEALTH_DIR", str(b.state))
    b.record("activity", active=True, source="explicit")
    cfg = Config(data_dir=str(b.root / "sim-store"))
    with closing(Store(cfg)) as store:
        if receipt_format in ("local", "deferred-local"):
            store.set_meta("sim.receipt.c", pending_quiet_receipt(b.scope, _now()))
            if receipt_format == "deferred-local":
                # Only one attempt is made for this scope. Both receipts
                # predate the subsequent errors, including the deferred one.
                store.set_meta("sim.receipt.d", pending_quiet_receipt(
                    b.scope, _now(), attempt_id="a2", conversation_id="d", review_id="r2",
                ))
            with monkeypatch.context() as outage:
                outage.setattr(supervisor, "record_health", lambda *args, **kwargs: False)
                sim_queue.flush_receipts(store)
        else:
            stamp = b.iso(-1)
            if receipt_format == "masked-utc":
                stamp = "$API_VERSION" + stamp[10:]
            store.set_meta("sim.receipt.c", pending_quiet_receipt(
                b.scope, stamp, health_failed_at=b.now.timestamp(), pending_health_ids=["r1:result"],
            ))

    for n in range(3):
        assert supervisor.record_health(b.scope, "review", state="failed", source="hook",
                                        reason="transcript_unavailable", event_id=f"{n}:transcript_unavailable")
    with closing(Store(cfg)) as store:
        sim_queue.flush_receipts(store)
    report = b.check(offset=901)
    assert session(report)["completed_reviews"] == (2 if receipt_format == "deferred-local" else 1)
    assert issues(report, "review_failures")


@pytest.mark.parametrize(("available_from", "mask_after"), [
    pytest.param(1, None, id="always-available"),
    pytest.param(2, None, id="before-second-review"),
    pytest.param(3, None, id="after-restart"),
    pytest.param(3, 1, id="mask-before-second-review"),
    pytest.param(3, 2, id="mask-before-restart"),
])
def test_quiet_worker_recovers_both_results_once(b, monkeypatch, available_from, mask_after):
    from contextlib import closing
    from unittest.mock import Mock

    from kindex import sim, sim_queue, supervisor
    from kindex.config import Config
    from kindex.secret_mask import SecretMask
    from kindex.secret_scan import scan
    from kindex.store import Store

    monkeypatch.setenv("KIN_HEALTH_DIR", str(b.state))
    cfg = Config(data_dir=str(b.root / "sim-store"), llm={"enabled": True},
                 sim={"enabled": True, "tick_interval": 1, "grounding_chars": 0,
                      "adaptive": {"enabled": False}})
    quiet = sim._SimResult(rating=0.1, note="", basis="No findings")
    provider = Mock(return_value=(quiet, {"status": "ok"}))
    monkeypatch.setattr(sim, "call_sim", provider)
    record = supervisor.record_health
    expected, settled = [], []

    def observe(scope, kind, **details):
        if details["source"] == "worker" and not available:
            return False
        ok = record(scope, kind, **details)
        if details["source"] == "worker" and ok:
            settled.append((details["event_id"], details["timestamp"]))
        return ok

    monkeypatch.setattr(supervisor, "record_health", observe)
    b.record("activity", active=True, source="explicit")
    with closing(Store(cfg)) as store:
        for tick in (1, 2):
            available = tick >= available_from
            assert sim.enqueue_sim_review(store, cfg, "c", f"Check parser errors in revision {tick}",
                                          tick=tick, scope=b.scope)
            assert sim.drain_sim_queue(store, cfg)["reviewed"] == 1
            receipt = json.loads(store.get_meta("sim.receipt.c"))
            assert receipt["health_pending"] is (not available)
            expected.append((receipt["review_id"] + ":result", receipt["completed_at"]))
            if tick == mask_after:
                profile = b.root / "synthetic.env"
                profile.write_text(f"API_VERSION={receipt['completed_at'][:10]}\n")
                assert scan(store, SecretMask([profile]), apply=True).applied
                assert "$API_VERSION" in store.get_meta("sim.receipt.c")

    available = True
    with closing(Store(cfg)) as store:
        sim_queue.flush_receipts(store)
        assert sorted(settled) == sorted(expected)
        assert not json.loads(store.get_meta("sim.receipt.c"))["health_pending"]
        assert sim.drain_sim_queue(store, cfg)["reviewed"] == 0
        assert len(settled) == provider.call_count == 2
    report = b.check(offset=901)
    assert session(report)["completed_reviews"] == 2
    assert not issues(report, "undelivered_review")


@pytest.mark.parametrize("suffix", ["result", "superseded"])
@pytest.mark.parametrize("apply", [False, True], ids=["dry-run", "apply"])
def test_health_replay_after_masking_event_suffix(b, monkeypatch, suffix, apply):
    """A maintenance scan during an outage must not change which events settle."""
    from contextlib import closing
    from unittest.mock import Mock

    from kindex import sim, sim_queue, supervisor
    from kindex.config import Config
    from kindex.secret_mask import SecretMask
    from kindex.secret_scan import scan
    from kindex.store import Store

    cfg = Config(data_dir=str(b.root / "sim-store"), llm={"enabled": True},
                 sim={"enabled": True, "tick_interval": 1, "grounding_chars": 0,
                      "adaptive": {"enabled": False}})
    advisory = suffix == "superseded"
    result = sim._SimResult(rating=0.95 if advisory else 0.1, note="Check inputs" if advisory else "",
                            basis="Synthetic parser review")
    provider = Mock(return_value=(result, {"status": "ok"}))
    monkeypatch.setattr(sim, "call_sim", provider)
    available = False
    ids, settled = [], []

    def record(scope, kind, **details):
        if details["source"] == "worker":
            if not available and details["event_id"].endswith(":" + suffix):
                return False
            settled.append(details["event_id"])
        return True

    monkeypatch.setattr(supervisor, "record_health", record)
    with closing(Store(cfg)) as store:
        for tick in (1, 2):
            assert sim.enqueue_sim_review(store, cfg, "c", f"Check parser errors in revision {tick}",
                                          tick=tick, scope=b.scope)
            assert sim.drain_sim_queue(store, cfg)["reviewed"] == 1
            ids.append(json.loads(store.get_meta("sim.receipt.c"))["review_id"])
        # Give the replacement result a turn even if its discard failed first.
        sim_queue.flush_receipts(store)
        results = [review_id + ":result" for review_id in ids]
        assert settled == (results if advisory else [])
        assert json.loads(store.get_meta("sim.receipt.c"))["health_pending"]
        profile = b.root / "synthetic.env"
        profile.write_text(f"API_LABEL={suffix}\n")
        mask = SecretMask([profile]) if advisory else SecretMask([profile], min_length=6)
        report = scan(store, mask, apply=apply)
        assert report.by_location["meta.value"] > 0
        assert report.applied is apply

    available = True
    with closing(Store(cfg)) as store:
        sim_queue.flush_receipts(store)
        expected = results + ([ids[0] + ":discarded:superseded"] if advisory else [])
        assert sorted(settled) == sorted(expected)
        assert not json.loads(store.get_meta("sim.receipt.c"))["health_pending"]
        assert sim.drain_sim_queue(store, cfg)["reviewed"] == 0
        assert sorted(settled) == sorted(expected)
        assert provider.call_count == 2


def pending_advisory_receipt(b, saved_id):
    """An older worker saved one full event ID after the other event settled."""
    return json.dumps({
        "attempt_id": "a2", "conversation_id": "c", "review_id": "r2", "scope": b.scope,
        "state": "queued", "reason": "review_complete_pending_delivery",
        "health_state": "completed", "health_reason": "advisory", "completed_at": b.iso(-1),
        "discarded": [{"review_id": "r1", "scope": b.scope}],
        "health_pending": True, "pending_health_ids": [saved_id],
    })


@pytest.mark.parametrize(("saved_id", "event_id"), [
    ("r2:$API_LABEL", "r2:result"),
    ("r1:discarded:$API_LABEL", "r1:discarded:superseded"),
    ("r1$API_LABEL", "r1:discarded:superseded"),
])
def test_masked_legacy_retry_preserves_partial_settlement(b, monkeypatch, saved_id, event_id):
    """Older workers stored the whole event ID, including the maskable suffix."""
    from contextlib import closing
    from unittest.mock import Mock

    from kindex import sim_queue, supervisor
    from kindex.config import Config
    from kindex.store import Store

    cfg = Config(data_dir=str(b.root / "sim-store"))
    record = Mock(side_effect=[False, True])
    monkeypatch.setattr(supervisor, "record_health", record)
    with closing(Store(cfg)) as store:
        store.set_meta("sim.receipt.c", pending_advisory_receipt(b, saved_id))
        sim_queue.flush_receipts(store)
        assert json.loads(store.get_meta("sim.receipt.c"))["health_pending"]

    with closing(Store(cfg)) as store:
        sim_queue.flush_receipts(store)
        sim_queue.flush_receipts(store)
        assert not json.loads(store.get_meta("sim.receipt.c"))["health_pending"]
    assert [call.kwargs["event_id"] for call in record.call_args_list] == [event_id, event_id]


def test_fully_masked_legacy_id_recovers_discard_without_counting_result_twice(b, monkeypatch):
    from contextlib import closing

    from kindex import sim_queue
    from kindex.config import Config
    from kindex.store import Store

    monkeypatch.setenv("KIN_HEALTH_DIR", str(b.state))
    b.record("activity", active=True, source="explicit")
    for review_id, offset in (("r1", -2), ("r2", -1)):
        b.record("review", offset, state="completed", reason="advisory", source="worker",
                 review_id=review_id, event_id=review_id + ":result")
    b.record("delivery", source="hook", review_id="r2", event_id="r2")
    assert issues(b.check(offset=901), "undelivered_review")

    with closing(Store(Config(data_dir=str(b.root / "sim-store")))) as store:
        # A configured value can match all of "r1:discarded:superseded".
        store.set_meta("sim.receipt.c", pending_advisory_receipt(b, "$API_LABEL"))
        sim_queue.flush_receipts(store)
        assert not json.loads(store.get_meta("sim.receipt.c"))["health_pending"]

    report = b.check(offset=901)
    assert not issues(report, "undelivered_review")
    assert session(report)["completed_reviews"] == 2


@pytest.mark.parametrize("match", ["settled", "r1", "r2", "retry"])
@pytest.mark.parametrize("apply", [False, True], ids=["dry-run", "apply"])
def test_masking_unix_expiry_does_not_block_quiet_receipts(tmp_path, monkeypatch, match, apply):
    """A token expiry can match a completion or the time of a failed retry."""
    from contextlib import closing
    from datetime import datetime, timedelta, timezone
    from time import monotonic
    from types import SimpleNamespace

    from kindex import sim_queue, supervisor
    from kindex.config import Config
    from kindex.secret_mask import SecretMask
    from kindex.secret_scan import scan
    from kindex.store import Store

    start = datetime(2030, 1, 1, microsecond=123456, tzinfo=timezone.utc)
    times = {"settled": start, "r1": start + timedelta(seconds=1), "r2": start + timedelta(seconds=2)}
    failed_at = start.timestamp() + 60
    recorded = []

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return completed.astimezone(tz)

    def record(scope, kind, **details):
        if not available:
            return False
        recorded.append((details["event_id"], details["timestamp"]))
        return True

    monkeypatch.setattr(sim_queue, "datetime", Clock)
    monkeypatch.setattr(sim_queue, "time", SimpleNamespace(time=lambda: failed_at, monotonic=monotonic))
    monkeypatch.setattr(supervisor, "record_health", record)
    cfg = Config(data_dir=str(tmp_path / "store"))
    with closing(Store(cfg)) as store:
        for review_id, completed in times.items():
            available = review_id == "settled"
            sim_queue.flush_receipts(store)
            complete_quiet_review(store, "other" if available else "c", review_id)
            sim_queue.flush_receipts(store)
        assert recorded == [("settled:result", start.isoformat())]

        expiry = failed_at if match == "retry" else times[match].timestamp()
        profile = tmp_path / "synthetic.env"
        profile.write_text(f"API_TOKEN_EXPIRES_AT={int(expiry)}\n")
        report = scan(store, SecretMask([profile]), apply=apply)
        assert report.by_location["meta.value"] > 0
        assert report.applied is apply

    available = True
    with closing(Store(cfg)) as store:
        sim_queue.flush_receipts(store)
        assert sorted(recorded) == sorted((key + ":result", stamp.isoformat()) for key, stamp in times.items())
        sim_queue.flush_receipts(store)
        assert len(recorded) == 3
        assert sim_queue.claim_next(store) == (None, False)


def test_retry_order_compares_quoted_and_legacy_numeric_times(tmp_path, monkeypatch):
    """SQLite would otherwise put every numeric retry ahead of every text retry."""
    from contextlib import closing
    from unittest.mock import Mock

    from kindex import sim_queue, supervisor
    from kindex.config import Config
    from kindex.store import Store

    record = Mock(return_value=False)
    monkeypatch.setattr(supervisor, "record_health", record)
    with closing(Store(Config(data_dir=str(tmp_path)))) as store:
        complete_quiet_review(store, "other", "first")
        sim_queue.flush_receipts(store)
        first = json.loads(store.get_meta("sim.receipt.other"))
        store.set_meta("sim.receipt.c", pending_quiet_receipt(
            {}, first["completed_at"], health_failed_at=float(first["health_failed_at"]) + 1,
        ))

        record.reset_mock()
        record.return_value = True
        sim_queue.flush_receipts(store)
        assert [call.kwargs["event_id"] for call in record.call_args_list] == ["first:result", "r1:result"]


@pytest.mark.parametrize("apply", [False, True], ids=["dry-run", "apply"])
@pytest.mark.parametrize("distinct", [False, True], ids=["one-session", "many-sessions"])
def test_one_rejected_scope_cannot_exhaust_recovery_batch(b, monkeypatch, apply, distinct):
    """A mask scan can make a project's path nonabsolute for every session."""
    from contextlib import closing
    from unittest.mock import Mock

    from kindex import sim_queue, supervisor
    from kindex.config import Config
    from kindex.secret_mask import SecretMask
    from kindex.secret_scan import scan
    from kindex.store import Store

    monkeypatch.setenv("KIN_HEALTH_DIR", str(b.state))
    cfg = Config(data_dir=str(b.root / "sim-store"))
    older = {**b.scope, "project_path": str(b.root / "older-project")}
    old_ids = [f"old-{i}" for i in range(2 * sim_queue.HEALTH_BATCH_SIZE)]
    with closing(Store(cfg)) as store, monkeypatch.context() as outage:
        outage.setattr(supervisor, "record_health", lambda *args, **kwargs: False)
        for review_id in old_ids:
            conv = review_id if distinct else "old"
            complete_quiet_review(store, conv, review_id, scope={**older, "session_id": conv})
            sim_queue.flush_receipts(store)
        for review_id in ("r1", "r2"):
            sim_queue.flush_receipts(store)
            complete_quiet_review(store, "c", review_id, scope=b.scope)
            sim_queue.flush_receipts(store)
        profile = b.root / "synthetic.env"
        profile.write_text(f"API_PROJECT={older['project_path']}\n")
        report = scan(store, SecretMask([profile]), apply=apply)
        assert report.by_location["meta.value"] == len(old_ids)
        assert report.applied is apply

    recorded, rejected = [], []
    record = supervisor.record_health

    def observe(scope, kind, **details):
        ok = record(scope, kind, **details)
        (recorded if ok else rejected).append(details["event_id"])
        return ok

    monkeypatch.setattr(supervisor, "record_health", observe)
    with closing(Store(cfg)) as store:
        assert sim_queue.claim_next(store) == (None, False)
        sim_queue.flush_receipts(store)
        expected = ["r1:result", "r2:result"]
        if not apply:
            expected += [rid + ":result" for rid in old_ids]
        assert sorted(recorded) == sorted(expected)
        assert len(rejected) == int(apply)
        latest = "sim.receipt." + (old_ids[-1] if distinct else "old")
        assert json.loads(store.get_meta(latest))["health_pending"] is apply
        sim_queue.flush_receipts(store)
        assert sorted(recorded) == sorted(expected)
        if apply:
            # Even the deferred receipts must still be available for replay.
            recovered = Mock(return_value=True)
            monkeypatch.setattr(supervisor, "record_health", recovered)
            sim_queue.flush_receipts(store)
            assert sorted(call.kwargs["event_id"] for call in recovered.call_args_list) == sorted(
                rid + ":result" for rid in old_ids
            )


@pytest.mark.parametrize(("value", "mask_at_completion"), [
    pytest.param("other_queue", False, id="unrelated"),
    pytest.param("health_retry", False, id="mask-existing-key"),
    pytest.param("health_retry", True, id="mask-before-completion"),
])
def test_mask_matching_retry_key_keeps_empty_drain_operational(b, monkeypatch, value, mask_at_completion):
    """A user mask can match a retry key before or after completion."""
    from contextlib import closing

    from kindex import secret_mask, sim_queue, supervisor
    from kindex.config import Config
    from kindex.secret_scan import scan
    from kindex.store import Store

    profile = b.root / "synthetic.env"
    profile.write_text(f"API_QUEUE={value}\n")
    mask = secret_mask.SecretMask([profile])
    cfg = Config(data_dir=str(b.root / "sim-store"))
    with closing(Store(cfg)) as store, monkeypatch.context() as outage:
        outage.setattr(supervisor, "record_health", lambda *args, **kwargs: False)
        if mask_at_completion:
            outage.setattr(secret_mask, "_active", mask)
        for review_id in ("r1", "r2"):
            complete_quiet_review(store, "c", review_id, scope=b.scope)
            sim_queue.flush_receipts(store)
        assert sim_queue.claim_next(store) == (None, False)
        if mask_at_completion:
            assert "meta.key" not in scan(store, mask).unmaskable

    config = b.root / "kin.yaml"
    config.write_text(json.dumps({"secret_mask": {"files": [str(profile)]}}))
    # A regular file in place of the health directory keeps recording offline.
    blocked = b.root / "blocked-health"
    blocked.touch()
    for health_dir in (blocked, b.state, b.state):
        result = subprocess.run(
            [sys.executable, "-m", "kindex.cli", "sim", "drain",
             "--data-dir", cfg.data_dir, "--config", str(config)],
            cwd=b.project, env={**b.env, "KIN_HEALTH_DIR": str(health_dir)},
            text=True, capture_output=True, timeout=30,
        )
        assert result.returncode == 0, result.stderr
        drain = json.loads(result.stdout)
        assert drain["status"] == "ok" and drain["reviewed"] == 0
        if health_dir == blocked:
            with closing(Store(cfg)) as store:
                assert json.loads(store.get_meta("sim.receipt.c"))["health_pending"]
        else:
            assert session(b.check(offset=901))["completed_reviews"] == 2


@pytest.mark.parametrize("apply", [False, True], ids=["dry-run", "apply"])
def test_masked_attempts_do_not_replace_earlier_pending_results(tmp_path, monkeypatch, apply):
    """Two successive scans can give distinct attempts the same stored name."""
    from contextlib import closing
    from unittest.mock import Mock

    from kindex import sim_queue, supervisor
    from kindex.config import Config
    from kindex.secret_mask import SecretMask
    from kindex.secret_scan import scan
    from kindex.store import Store

    cfg = Config(data_dir=str(tmp_path / "store"))
    profile = tmp_path / "synthetic.env"
    record = Mock(return_value=False)
    monkeypatch.setattr(supervisor, "record_health", record)
    with closing(Store(cfg)) as store:
        for review_id in ("r1", "r2", "r3"):
            sim_queue.flush_receipts(store)
            complete_quiet_review(store, "c", review_id)
            sim_queue.flush_receipts(store)
            receipt = json.loads(store.get_meta("sim.receipt.c"))
            assert receipt["health_pending"]
            if review_id != "r3":
                profile.write_text(f"API_ATTEMPT={receipt['attempt_id']}\n")
                report = scan(store, SecretMask([profile]), apply=apply)
                assert report.by_location["meta.value"] == 1
                assert report.applied is apply
                if apply:
                    assert json.loads(store.get_meta("sim.receipt.c"))["attempt_id"] == "$API_ATTEMPT"

    record.reset_mock()
    record.return_value = True
    with closing(Store(cfg)) as store:
        assert sim_queue.claim_next(store) == (None, False)
        sim_queue.flush_receipts(store)
        assert sorted(call.kwargs["event_id"] for call in record.call_args_list) == [
            "r1:result", "r2:result", "r3:result",
        ]
        sim_queue.flush_receipts(store)
        assert record.call_count == 3


@pytest.mark.parametrize(("field", "elapsed"), [
    pytest.param("project_path", 0, id="project-path"),
    pytest.param("session_id", 0, id="session-id"),
    pytest.param("session_id", 10, id="past-retry-deadline"),
])
def test_flush_recovers_both_results_despite_other_rejected_scopes(b, monkeypatch, field, elapsed):
    """Masking a shared prefix can invalidate many distinct, previously valid scopes."""
    from contextlib import closing
    from time import time
    from types import SimpleNamespace
    from unittest.mock import Mock

    from kindex import sim_queue, supervisor
    from kindex.config import Config
    from kindex.secret_mask import SecretMask
    from kindex.secret_scan import scan
    from kindex.store import Store

    monkeypatch.setenv("KIN_HEALTH_DIR", str(b.state))
    cfg = Config(data_dir=str(b.root / "sim-store"))
    projects = b.root / "older-projects"
    old_ids = [f"old-{i}" for i in range(2 * sim_queue.HEALTH_BATCH_SIZE)]
    with closing(Store(cfg)) as store, monkeypatch.context() as outage:
        outage.setattr(supervisor, "record_health", lambda *args, **kwargs: False)
        for rid in old_ids:
            scope = {**b.scope, "project_path": str(projects / rid), "session_id": "older-id" * 16 + rid}
            assert supervisor.session_key(scope)
            complete_quiet_review(store, rid, rid, scope=scope)
            sim_queue.flush_receipts(store)
        for review_id in ("r1", "r2"):
            sim_queue.flush_receipts(store)
            complete_quiet_review(store, "c", review_id, scope=b.scope)
            sim_queue.flush_receipts(store)

        # Replacing the root makes paths relative. Expanding the repeated
        # session fragment takes each ID beyond health's 256-character limit.
        profile = b.root / "synthetic.env"
        value = projects if field == "project_path" else "older-id"
        profile.write_text(f"API_OLDER_IDENTIFIER={value}\n")
        report = scan(store, SecretMask([profile]), apply=True)
        assert report.applied and report.by_location["meta.value"] == len(old_ids)

    # Only a writer failure should enforce the deadline on valid receipts.
    record = Mock(wraps=supervisor.record_health)
    monkeypatch.setattr(supervisor, "record_health", record)
    clock = SimpleNamespace(time=time, monotonic=lambda: elapsed * record.call_count)
    monkeypatch.setattr(sim_queue, "time", clock)
    with closing(Store(cfg)) as store:
        assert sim_queue.claim_next(store) == (None, False)
        for _ in range(2):
            sim_queue.flush_receipts(store)
            assert sorted(call.kwargs["event_id"] for call in record.call_args_list
                          if call.args[0] == b.scope) == ["r1:result", "r2:result"]
            assert session(b.check(offset=901))["completed_reviews"] == 2
        recovered = Mock(return_value=True)
        monkeypatch.setattr(supervisor, "record_health", recovered)
        sim_queue.flush_receipts(store)
        assert sorted(call.kwargs["event_id"] for call in recovered.call_args_list) == sorted(
            rid + ":result" for rid in old_ids
        )


def test_slow_health_writer_defers_other_valid_scopes(tmp_path, monkeypatch):
    """One SQLite timeout must not turn into a timeout for each session."""
    from contextlib import closing
    from time import time
    from types import SimpleNamespace
    from unittest.mock import Mock

    from kindex import sim_queue, supervisor
    from kindex.config import Config
    from kindex.store import Store

    writer = Mock(return_value=False)
    monkeypatch.setattr(supervisor, "record_health", writer)
    clock = SimpleNamespace(time=time, monotonic=lambda: 10 * writer.call_count)
    monkeypatch.setattr(sim_queue, "time", clock)
    with closing(Store(Config(data_dir=str(tmp_path)))) as store:
        for rid in ("r1", "r2"):
            scope = {"project_path": str(tmp_path), "session_id": rid, "agent": "unknown"}
            complete_quiet_review(store, rid, rid, scope=scope)
        sim_queue.flush_receipts(store)
        assert writer.call_count == 1
        writer.return_value = True
        sim_queue.flush_receipts(store)
        assert sorted(call.kwargs["event_id"] for call in writer.call_args_list[1:]) == ["r1:result", "r2:result"]


@pytest.mark.parametrize("interrupt_after", [1, 2])
def test_interrupted_recovery_does_not_count_quiet_results_twice(b, monkeypatch, interrupt_after):
    """A worker can exit after health commits but before updating a receipt."""
    from contextlib import closing

    from kindex import sim_queue, supervisor
    from kindex.config import Config
    from kindex.store import Store

    monkeypatch.setenv("KIN_HEALTH_DIR", str(b.state))
    cfg = Config(data_dir=str(b.root / "sim-store"))
    record = supervisor.record_health
    recorded = []

    def interrupt(scope, kind, **details):
        assert record(scope, kind, **details)
        recorded.append(details["event_id"])
        if len(recorded) == interrupt_after:
            raise SystemExit
        return True

    with closing(Store(cfg)) as store, monkeypatch.context() as worker:
        worker.setattr(supervisor, "record_health", lambda *args, **kwargs: False)
        for review_id in ("r1", "r2"):
            complete_quiet_review(store, "c", review_id, scope=b.scope)
            sim_queue.flush_receipts(store)
        worker.setattr(supervisor, "record_health", interrupt)
        with pytest.raises(SystemExit):
            sim_queue.flush_receipts(store)
    assert session(b.check(offset=901))["completed_reviews"] == interrupt_after

    with closing(Store(cfg)) as store:
        assert sim_queue.claim_next(store) == (None, False)
        for _ in range(2):
            sim_queue.flush_receipts(store)
            assert session(b.check(offset=901))["completed_reviews"] == 2


@pytest.mark.parametrize("advisory", [False, True], ids=["quiet", "pending-discard"])
@pytest.mark.parametrize("masking", ["dry-run", "distinct-labels", "same-label", "before-drain", "interrupted"])
def test_masked_review_ids_preserve_unsettled_events(b, monkeypatch, advisory, masking):
    """Successive scans can replace two generated review IDs with the same label."""
    from contextlib import closing
    from unittest.mock import Mock

    from kindex import sim, sim_queue, supervisor
    from kindex.config import Config
    from kindex.secret_mask import SecretMask
    from kindex.secret_scan import scan
    from kindex.store import Store

    monkeypatch.setenv("KIN_HEALTH_DIR", str(b.state))
    b.record("activity", active=True, source="explicit")
    cfg = Config(data_dir=str(b.root / "sim-store"), llm={"enabled": True},
                 sim={"enabled": True, "tick_interval": 1, "grounding_chars": 0,
                      "adaptive": {"enabled": False}})
    result = sim._SimResult(rating=0.95 if advisory else 0.1, note="Check input", basis="Parser review")
    provider = Mock(return_value=(result, {"status": "ok"}))
    monkeypatch.setattr(sim, "call_sim", provider)
    record = supervisor.record_health
    available = False
    ids, settled = [], []

    def observe(scope, kind, **details):
        worker = details["source"] == "worker"
        if worker and not available and (not advisory or details["state"] == "discarded"):
            return False
        ok = record(scope, kind, **details)
        if worker and ok:
            settled.append(details)
        return ok

    def scan_review(store, index, review_id):
        profile = b.root / "synthetic.env"
        label = f"API_REVIEW_{index}" if masking == "distinct-labels" else "API_REVIEW"
        profile.write_text(f"{label}={review_id}\n")
        report = scan(store, SecretMask([profile]), apply=masking != "dry-run")
        assert report.by_location["meta.value"] > 0
        assert report.applied is (masking != "dry-run")

    monkeypatch.setattr(supervisor, "record_health", observe)
    with closing(Store(cfg)) as store:
        for tick in (1, 2):
            assert sim.enqueue_sim_review(store, cfg, "c", f"Check parser errors in revision {tick}",
                                          tick=tick, scope=b.scope)
            ids.append(json.loads(store.get_meta(sim_queue.QUEUE_META))[0]["review_id"])
            if masking == "before-drain":
                scan_review(store, tick, ids[-1])
            assert sim.drain_sim_queue(store, cfg)["reviewed"] == 1
        # Give the replacement a chance to settle while its discard still fails.
        sim_queue.flush_receipts(store)
        assert [d["state"] for d in settled] == (["completed", "completed"] if advisory else [])
        assert json.loads(store.get_meta("sim.receipt.c"))["health_pending"]
        assert ids[0] != ids[1]
        if masking != "before-drain":
            for index, review_id in enumerate(ids):
                scan_review(store, index, review_id)

    available = True
    settled.clear()
    if masking == "interrupted":
        # Health commits first. A restarted worker must use the same event ID
        # even though the review ID has been erased by the scan.
        def interrupt(scope, kind, **details):
            assert observe(scope, kind, **details)
            raise SystemExit

        with closing(Store(cfg)) as store, monkeypatch.context() as worker:
            worker.setattr(supervisor, "record_health", interrupt)
            with pytest.raises(SystemExit):
                sim_queue.flush_receipts(store)
        interrupted_id = settled.pop()["event_id"]

    with closing(Store(cfg)) as store:
        sim_queue.flush_receipts(store)
        assert not json.loads(store.get_meta("sim.receipt.c"))["health_pending"]
        summary = session(b.check(offset=901))
        assert summary["completed_reviews"] == 2
        assert summary["counts"]["review"] == (5 if advisory else 4)
        if masking == "interrupted":
            assert interrupted_id in {d["event_id"] for d in settled}
        assert sim.drain_sim_queue(store, cfg)["reviewed"] == 0
        assert provider.call_count == 2
    if advisory:
        assert [(d["state"], d["reason"]) for d in settled] == [("discarded", "superseded")]
        assert settled[0]["event_id"].endswith(":discarded:superseded")
        # Deliver just the replacement. The earlier advice must have been
        # settled by the discard against its own original admission.
        b.record("delivery", 30, source="hook", review_id=ids[1], event_id=ids[1])
    else:
        assert [d["state"] for d in settled] == ["reviewed_quiet", "reviewed_quiet"]
        assert len({d["event_id"] for d in settled}) == 2
        assert all(d["event_id"].endswith(":result") for d in settled)
    if masking == "dry-run":
        expected = [ids[0] + ":discarded:superseded"] if advisory else [rid + ":result" for rid in ids]
        assert sorted(d["event_id"] for d in settled) == sorted(expected)
    else:
        assert all(rid not in json.dumps(settled) for rid in ids)
    assert not issues(b.check(offset=1200), "undelivered_review")


@pytest.mark.parametrize(("suffix", "state"), [
    (":discarded:superseded", "discarded"),
    (":result", "completed"),
])
def test_legacy_retry_uses_surviving_suffix_when_labels_match(b, monkeypatch, suffix, state):
    """Earlier workers saved the complete event ID, which still identifies its role."""
    from contextlib import closing
    from unittest.mock import Mock

    from kindex import sim_queue, supervisor
    from kindex.config import Config
    from kindex.store import Store

    receipt = json.loads(pending_advisory_receipt(b, "$API_REVIEW" + suffix))
    receipt["review_id"] = receipt["discarded"][0]["review_id"] = "$API_REVIEW"
    record = Mock(return_value=True)
    monkeypatch.setattr(supervisor, "record_health", record)
    with closing(Store(Config(data_dir=str(b.root / "sim-store")))) as store:
        store.set_meta("sim.receipt.c", json.dumps(receipt))
        sim_queue.flush_receipts(store)
        sim_queue.flush_receipts(store)
    assert record.call_count == 1
    assert record.call_args.kwargs["state"] == state
    assert record.call_args.kwargs["event_id"].endswith(suffix)


def test_masking_retry_identifiers_during_an_outage_keeps_both_results(b, monkeypatch):
    """A later scan can also mask the opaque ID from an unsuccessful replay."""
    from contextlib import closing

    from kindex import sim_queue, supervisor
    from kindex.config import Config
    from kindex.secret_mask import SecretMask
    from kindex.secret_scan import scan
    from kindex.store import Store

    monkeypatch.setenv("KIN_HEALTH_DIR", str(b.state))
    cfg = Config(data_dir=str(b.root / "sim-store"))
    profile = b.root / "synthetic.env"
    with closing(Store(cfg)) as store, monkeypatch.context() as outage:
        outage.setattr(supervisor, "record_health", lambda *args, **kwargs: False)
        for review_id in ("a" * 64, "b" * 64):
            complete_quiet_review(store, "c", review_id, scope=b.scope)
            profile.write_text(f"API_REVIEW={review_id}\n")
            assert scan(store, SecretMask([profile]), apply=True).applied
            sim_queue.flush_receipts(store)
            receipt = json.loads(store.get_meta("sim.receipt.c"))
            profile.write_text(f"API_RETRY={receipt['health_nonce']}\n")
            assert scan(store, SecretMask([profile]), apply=True).applied

    with closing(Store(cfg)) as store:
        sim_queue.flush_receipts(store)
        sim_queue.flush_receipts(store)
    assert session(b.check(offset=901))["completed_reviews"] == 2


def test_multiple_active_masks_cannot_expose_retry_keys(tmp_path, monkeypatch):
    from contextlib import closing
    from unittest.mock import Mock

    from kindex import secret_mask, sim_queue, supervisor
    from kindex.config import Config
    from kindex.secret_scan import scan
    from kindex.store import Store

    profile = tmp_path / "synthetic.env"
    profile.write_text("API_QUEUE=health_retry\nAPI_FALLBACK=sim.r.\n")
    mask = secret_mask.SecretMask([profile], min_length=6)
    monkeypatch.setattr(secret_mask, "_active", mask)
    record = Mock(return_value=False)
    monkeypatch.setattr(supervisor, "record_health", record)
    cfg = Config(data_dir=str(tmp_path / "store"))
    with closing(Store(cfg)) as store:
        for review_id in ("r1", "r2"):
            complete_quiet_review(store, "c", review_id)
            sim_queue.flush_receipts(store)
        assert "meta.key" not in scan(store, mask).unmaskable

    record.reset_mock()
    record.return_value = True
    with closing(Store(cfg)) as store:
        sim_queue.flush_receipts(store)
        sim_queue.flush_receipts(store)
        assert sorted(call.kwargs["event_id"] for call in record.call_args_list) == ["r1:result", "r2:result"]


def test_failed_replacement_commit_keeps_both_reviews(b, monkeypatch):
    """Roll back the displacement and resume the checkpoint without spending twice."""
    import sqlite3
    from contextlib import closing
    from unittest.mock import Mock

    from kindex import sim, sim_queue, supervisor
    from kindex.config import Config
    from kindex.store import Store

    cfg = Config(data_dir=str(b.root / "sim-store"), llm={"enabled": True},
                 sim={"enabled": True, "tick_interval": 1, "grounding_chars": 0,
                      "adaptive": {"enabled": False}})
    quiet = sim._SimResult(rating=0.1, note="", basis="No findings")
    provider = Mock(return_value=(quiet, {"status": "ok"}))
    monkeypatch.setattr(sim, "call_sim", provider)
    record = Mock(return_value=False)
    monkeypatch.setattr(supervisor, "record_health", record)
    put = sim_queue._put

    def fail_receipt(store, key, value):
        if key == "sim.receipt.c":
            raise sqlite3.OperationalError("Synthetic write failure")
        put(store, key, value)

    with closing(Store(cfg)) as store:
        assert sim.enqueue_sim_review(store, cfg, "c", "Check parser errors in revision one", tick=1, scope=b.scope)
        assert sim.drain_sim_queue(store, cfg)["reviewed"] == 1
        first = json.loads(store.get_meta("sim.receipt.c"))["review_id"]
        assert sim.enqueue_sim_review(store, cfg, "c", "Check parser errors in revision two", tick=2, scope=b.scope)
        with monkeypatch.context() as failure:
            failure.setattr(sim_queue, "_put", fail_receipt)
            with pytest.raises(sim_queue.ReviewPersistenceError, match="review_terminal_commit_failed"):
                sim.drain_sim_queue(store, cfg)
        assert json.loads(store.get_meta("sim.receipt.c"))["review_id"] == first
        second = json.loads(store.get_meta(sim_queue.CLAIM_META))["job"]["review_id"]

    record.reset_mock()
    record.return_value = True
    with closing(Store(cfg)) as store:
        assert sim.drain_sim_queue(store, cfg)["reviewed"] == 0
        assert sim_queue.claim_next(store) == (None, False)
        sim_queue.flush_receipts(store)
        assert [call.kwargs["event_id"] for call in record.call_args_list] == [first + ":result", second + ":result"]
        assert provider.call_count == 2


@pytest.mark.parametrize(("target", "interrupt"), [
    pytest.param(None, None, id="unmasked"),
    pytest.param(0, None, id="displaced"),
    pytest.param(1, None, id="latest"),
    pytest.param(0, "original", id="displaced-after-health-commit"),
    pytest.param(1, "original", id="latest-after-health-commit"),
    pytest.param(1, "masked", id="mask-retry-after-health-commit"),
])
def test_quiet_replay_settles_original_admissions_once(b, monkeypatch, target, interrupt):
    """The hook has already recorded the original IDs when maintenance masks a receipt."""
    from contextlib import closing
    from datetime import datetime, timezone
    from unittest.mock import Mock

    from kindex import sim, sim_queue, supervisor
    from kindex.config import Config
    from kindex.secret_mask import SecretMask
    from kindex.secret_scan import scan
    from kindex.store import Store

    monkeypatch.setenv("KIN_HEALTH_DIR", str(b.state))
    b.record("activity", active=True, source="explicit")
    cfg = Config(data_dir=str(b.root / "sim-store"), llm={"enabled": True},
                 sim={"enabled": True, "tick_interval": 1, "grounding_chars": 0,
                      "adaptive": {"enabled": False}})
    provider = Mock(return_value=(sim._SimResult(rating=0.1, note="", basis="No findings"), {"status": "ok"}))
    monkeypatch.setattr(sim, "call_sim", provider)
    record = supervisor.record_health
    ids = []

    def fail_worker(scope, kind, **details):
        if details["source"] == "worker":
            return False
        return record(scope, kind, **details)

    def commit_then_exit(scope, kind, **details):
        assert record(scope, kind, **details)
        if details["review_id"] != ids[1 - target]:
            raise SystemExit
        return True

    with closing(Store(cfg)) as store, monkeypatch.context() as worker:
        worker.setattr(supervisor, "record_health", fail_worker)
        for tick in (1, 2):
            assert sim.enqueue_sim_review(store, cfg, "c", f"Check parser errors in revision {tick}",
                                          tick=tick, scope=b.scope)
            ids.append(json.loads(store.get_meta(sim_queue.QUEUE_META))[0]["review_id"])
            assert sim.drain_sim_queue(store, cfg)["reviewed"] == 1
        b.now = datetime.now(timezone.utc)
        report = b.check(offset=901)
        assert session(report)["counts"]["review"] == 2
        assert issues(report, "undelivered_review")
        if interrupt == "original":
            worker.setattr(supervisor, "record_health", commit_then_exit)
            with pytest.raises(SystemExit):
                sim_queue.flush_receipts(store)
        if target is not None:
            profile = b.root / "synthetic.env"
            profile.write_text(f"API_REVIEW={ids[target]}\n")
            mask = SecretMask([profile])
            assert scan(store, mask, apply=True).applied
            assert not scan(store, mask).by_location
        if interrupt == "masked":
            worker.setattr(supervisor, "record_health", commit_then_exit)
            with pytest.raises(SystemExit):
                sim_queue.flush_receipts(store)
            nonce = json.loads(store.get_meta("sim.receipt.c"))["health_nonce"]
            profile.write_text(f"API_REVIEW={ids[target]}\nAPI_RETRY={nonce}\n")
            assert scan(store, mask, apply=True).applied

    with closing(Store(cfg)) as store:
        assert sim_queue.claim_next(store) == (None, False)
        for _ in range(2):
            sim_queue.flush_receipts(store)
            report = b.check(offset=901)
            assert session(report)["completed_reviews"] == 2
            assert session(report)["counts"]["review"] == 4
            assert not issues(report, "undelivered_review")
        assert sim.drain_sim_queue(store, cfg)["reviewed"] == 0
        assert provider.call_count == 2
        if target is not None:
            assert not scan(store, mask).by_location
    # Replaying the original public IDs must also hit the two existing events.
    for review_id in ids:
        assert record(b.scope, "review", state="reviewed_quiet", reason="no_findings",
                      source="worker", review_id=review_id, event_id=review_id + ":result")
    assert session(b.check(offset=901))["counts"]["review"] == 4


@pytest.mark.parametrize("apply", [False, True], ids=["dry-run", "apply"])
def test_masking_a_single_device_list_keeps_quiet_retries_readable(tmp_path, monkeypatch, apply):
    """A literal device list can also match a receipt's single pending slot."""
    from contextlib import closing
    from unittest.mock import Mock

    from kindex import sim_queue, supervisor
    from kindex.config import Config
    from kindex.secret_mask import SecretMask
    from kindex.secret_scan import scan
    from kindex.store import Store

    profile = tmp_path / "synthetic.env"
    profile.write_text("API_DEVICES=[0]\n")
    cfg = Config(data_dir=str(tmp_path / "store"))
    record = Mock(return_value=False)
    monkeypatch.setattr(supervisor, "record_health", record)
    with closing(Store(cfg)) as store:
        store.set_meta("synthetic.devices", json.dumps("[0]"))
        for review_id in ("r1", "r2"):
            sim_queue.flush_receipts(store)
            complete_quiet_review(store, "c", review_id)
            sim_queue.flush_receipts(store)
        report = scan(store, SecretMask([profile], min_length=3), apply=apply)
        assert report.applied is apply
        assert report.by_location["meta.value"] >= 1

    record.reset_mock()
    record.return_value = True
    with closing(Store(cfg)) as store:
        sim_queue.flush_receipts(store)
        assert sorted(call.kwargs["event_id"] for call in record.call_args_list) == ["r1:result", "r2:result"]
        sim_queue.flush_receipts(store)
        assert record.call_count == 2
        assert sim_queue.claim_next(store) == (None, False)


@pytest.mark.parametrize("replace", [False, True], ids=["flush", "replace"])
def test_recover_previously_masked_numeric_retry_slots(b, monkeypatch, replace):
    """An older worker's [0] could already be an unquoted mask label on disk."""
    from contextlib import closing
    from unittest.mock import Mock

    from kindex import sim_queue, supervisor
    from kindex.config import Config
    from kindex.secret_mask import SecretMask
    from kindex.secret_scan import scan
    from kindex.store import Store

    record = Mock(return_value=True)
    monkeypatch.setattr(supervisor, "record_health", record)
    profile = b.root / "synthetic.env"
    profile.write_text("API_DEVICES=[0]\n")
    with closing(Store(Config(data_dir=str(b.root / "sim-store")))) as store:
        store.set_meta("sim.receipt.c", pending_quiet_receipt(b.scope, b.iso(), pending_health_slots=[0]))
        assert scan(store, SecretMask([profile], min_length=3), apply=True).applied
        if replace:
            complete_quiet_review(store, "c", "r2", scope=b.scope)
        sim_queue.flush_receipts(store)
        sim_queue.flush_receipts(store)
        expected = ["r1:result", "r2:result"] if replace else ["r1:result"]
        assert sorted(call.kwargs["event_id"] for call in record.call_args_list) == expected
        assert not json.loads(store.get_meta("sim.receipt.c"))["health_pending"]


@pytest.mark.parametrize("legacy", [False, True], ids=["current", "legacy"])
@pytest.mark.parametrize("landed", [False, True], ids=["failed", "committed"])
def test_scan_during_health_write_does_not_restore_the_review_id(b, monkeypatch, landed, legacy):
    """A scan can finish while the worker is waiting for the health store."""
    from contextlib import closing

    from kindex import sim_queue, supervisor
    from kindex.config import Config
    from kindex.secret_mask import SecretMask
    from kindex.secret_scan import scan
    from kindex.store import Store

    monkeypatch.setenv("KIN_HEALTH_DIR", str(b.state))
    review_id = "c" * 64
    b.record("activity", active=True, source="explicit")
    b.record("review", -1, state="queued", source="hook", review_id=review_id, event_id=review_id + ":queued")
    profile = b.root / "synthetic.env"
    profile.write_text(f"API_REVIEW={review_id}\n")
    mask = SecretMask([profile])
    record = supervisor.record_health

    def scan_during_send(scope, kind, **details):
        if landed:
            assert record(scope, kind, **details)
        assert scan(store, mask, apply=True).applied
        return landed

    with closing(Store(Config(data_dir=str(b.root / "sim-store")))) as store:
        if legacy:
            store.set_meta("sim.receipt.c", pending_quiet_receipt(
                b.scope, b.iso(), review_id=review_id, pending_health_slots=[0],
            ))
        else:
            complete_quiet_review(store, "c", review_id, scope=b.scope)
        with monkeypatch.context() as worker:
            worker.setattr(supervisor, "record_health", scan_during_send)
            sim_queue.flush_receipts(store)
        assert not scan(store, mask).by_location
        sim_queue.flush_receipts(store)
        sim_queue.flush_receipts(store)
        assert not scan(store, mask).by_location
        assert not json.loads(store.get_meta("sim.receipt.c"))["health_pending"]
    report = b.check(offset=901)
    assert session(report)["completed_reviews"] == 1
    assert not issues(report, "undelivered_review")
