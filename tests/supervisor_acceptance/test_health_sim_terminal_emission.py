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
            job = {"conversation_id": "c", "review_id": review_id, "scope": {}}
            store.set_meta(sim_queue.QUEUE_META, json.dumps([job]))
            claim, recovered = sim_queue.claim_next(store)
            assert claim is not None and not recovered
            sim_queue.acknowledge(store, claim, state="reviewed_quiet", reason="below_threshold",
                                  health_state="reviewed_quiet", health_reason="no_findings",
                                  outcome="quiet")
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


def test_replay_preserves_completion_order_and_bounds_busy_writes(tmp_path, monkeypatch):
    from datetime import datetime, timezone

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
    store = Store(Config(data_dir=str(tmp_path)))
    expected = {}
    try:
        for i in range(sim_queue.HEALTH_BATCH_SIZE + 2):
            completed = datetime(2026, 1, 1, microsecond=i + 1, tzinfo=timezone.utc)
            review_id = f"r{i}"
            expected[review_id + ":result"] = completed
            job = {"conversation_id": "c", "review_id": review_id, "scope": {}}
            store.set_meta(sim_queue.QUEUE_META, json.dumps([job]))
            claim, _ = sim_queue.claim_next(store)
            quiet = i == sim_queue.HEALTH_BATCH_SIZE + 1
            state = "reviewed_quiet" if quiet else "failed"
            sim_queue.acknowledge(store, claim, state=state,
                                  reason="below_threshold" if quiet else "review_error",
                                  health_state=state,
                                  health_reason="no_findings" if quiet else "review_failed")

        sim_queue.flush_receipts(store)
        assert len(attempts) == 1
        attempts.clear()
        available = True
        sim_queue.flush_receipts(store)
        assert 0 < len(attempts) <= sim_queue.HEALTH_BATCH_SIZE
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
