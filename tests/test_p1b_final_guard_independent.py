"""Independent B1a acceptance: real SQLite, synthetic local Signet and clock only."""
from dataclasses import FrozenInstanceError
from math import inf, nan
from types import SimpleNamespace

import pytest

from kindex import integrations, task_service, tasks
from test_p1_admission_independent import args, empty, env, opt, refused


@pytest.fixture
def clock(env, monkeypatch):
    # Fixed wall time from published fixture, separate local monotonic epoch.
    now = SimpleNamespace(mono=100.0)
    monkeypatch.setattr(integrations.time, "monotonic", lambda: now.mono)
    return now


def limit(deadline=105.0, digest="a" * 64):
    return integrations.FinalPermitLimit(permit_digest=digest, expires_monotonic=deadline)


def run(env, guard, first=lambda _: True, **kwargs):
    return opt(env, first, final_permit_guard=guard, **kwargs)


def denied(env, guard, code="final_permit_denied", first=lambda _: True, **kwargs):
    refused(lambda: run(env, guard, first, **kwargs), {code})
    empty(env)


@pytest.mark.parametrize("describes", [(8, 20, 25), (20, 8, 25), (20, 25, 8)])
def test_final_guard_after_matching_policy_has_earliest_capability_and_owned_write(
    env, clock, monkeypatch, describes
):
    store, scope, policy = env
    original = policy.__call__
    remaining = iter(describes)
    prior = []

    def wire(command, payload, **kwargs):
        answer = original(command, payload, **kwargs)
        if command == "describe":
            answer["valid_until"] = policy.original_time + next(remaining)
        return answer

    monkeypatch.setattr(integrations, "_signet", wire)
    def first(ctx):
        prior.append(ctx)
        return True

    def guard(ctx):
        assert store.conn.in_transaction
        assert not tasks.list_tasks(store, status="all", limit=None)
        assert task_service.lookup_completed(store, "create", args(), scope) is None
        assert len(policy.receipts) == 3
        assert ctx.admission == prior[0]
        assert ctx.capability_valid_until == policy.original_time + min(describes)
        with pytest.raises((FrozenInstanceError, AttributeError, TypeError)):
            ctx.capability_valid_until = 99999999
        return limit()

    result = run(env, guard, first)
    assert result["ok"], result
    task = result["task"]["id"]
    assert len(tasks.list_tasks(store, status="all", limit=None)) == 1
    assert task_service.lookup_completed(store, "create", args(), scope)["task"]["id"] == task
    policy.available = False
    replay = run(env, lambda _: pytest.fail("historical replay re-entered final guard"),
                 lambda _: pytest.fail("historical replay re-entered legacy callback"))
    assert replay["ok"] and replay["replayed"] and replay["task"]["id"] == task
    assert len(tasks.list_tasks(store, status="all", limit=None)) == 1


@pytest.mark.parametrize("value", ["truth", True, None, 1, {}, object()])
def test_wrong_guard_result_cannot_authorize_mutation(env, clock, value):
    denied(env, lambda _: value)


@pytest.mark.parametrize("digest,deadline", [
    ("0" * 64, 105), ("A" * 64, 105), ("a" * 63, 105),
    ("a" * 64, True), ("a" * 64, inf), ("a" * 64, nan),
    ("a" * 64, 100), ("a" * 64, 99.999),
])
def test_exact_final_permit_requires_valid_digest_and_exclusive_finite_deadline(
    env, clock, digest, deadline
):
    denied(env, lambda _: limit(deadline, digest))


def test_expired_permit_after_final_adjudication_does_not_inherit_earlier_callback(env, clock, monkeypatch):
    policy = env[2]
    original = policy.__call__
    def wire(command, payload, **kwargs):
        answer = original(command, payload, **kwargs)
        if command == "adjudicate" and len(policy.receipts) == 3:
            clock.mono = 105
        return answer
    monkeypatch.setattr(integrations, "_signet", wire)
    admitted = []
    def first(_):
        admitted.append(clock.mono)
        return True
    denied(env, lambda _: limit(), first=first)
    assert admitted == [100]


def test_guard_raising_is_redacted_and_rolls_back(env, clock):
    def guard(_):
        raise RuntimeError("synthetic-sensitive-material")
    msg = refused(lambda: run(env, guard), {"final_permit_denied"})
    assert "synthetic-sensitive-material" not in msg
    empty(env)


def test_last_policy_refusal_cannot_be_overridden_by_final_guard(env, clock, monkeypatch):
    policy = env[2]
    original = policy.__call__
    def wire(command, payload, **kwargs):
        if command == "adjudicate" and len(policy.receipts) == 2:
            policy.decision = "deny"
        return original(command, payload, **kwargs)
    monkeypatch.setattr(integrations, "_signet", wire)
    denied(env, lambda _: pytest.fail("guard must not grant policy denial"), code="policy_denied")


@pytest.mark.parametrize("bound", ["capability", "receipt"])
def test_wall_clock_crossing_during_final_guard_refuses_before_effect(env, clock, monkeypatch, bound):
    policy = env[2]
    original = policy.__call__
    def wire(command, payload, **kwargs):
        answer = original(command, payload, **kwargs)
        if command == "describe" and bound == "capability":
            answer["valid_until"] = policy.original_time + 4
        return answer
    monkeypatch.setattr(integrations, "_signet", wire)
    def guard(_):
        policy.now = policy.original_time + (4 if bound == "capability" else 30)
        return limit(deadline=200)
    denied(env, guard, code="authorization_mismatch")


@pytest.mark.parametrize("bound", ["permit", "capability", "receipt"])
def test_real_staged_mutation_rolls_back_if_deadline_crosses_before_commit(
    env, clock, monkeypatch, bound
):
    store, scope, policy = env
    original_wire = policy.__call__
    def wire(command, payload, **kwargs):
        answer = original_wire(command, payload, **kwargs)
        if command == "describe" and bound == "capability":
            answer["valid_until"] = policy.original_time + 4
        return answer
    monkeypatch.setattr(integrations, "_signet", wire)
    original_apply = task_service._apply
    staged = []
    def real_apply(*a, **kw):
        result = original_apply(*a, **kw)
        # Observe real write before introducing delay; not a fake result.
        assert store.conn.in_transaction
        markers = tasks.list_tasks(store, status="all", limit=None)
        assert len(markers) == 1
        staged.append(markers[0])
        if bound == "permit":
            clock.mono = 105
        else:
            policy.now = policy.original_time + (4 if bound == "capability" else 30)
        return result
    monkeypatch.setattr(task_service, "_apply", real_apply)
    denied(env, lambda _: limit(),
           code="final_permit_denied" if bound == "permit" else "authorization_mismatch")
    assert len(staged) == 1
    assert not store.conn.in_transaction


@pytest.mark.parametrize("end", ["commit", "rollback"])
def test_final_guard_cannot_replace_owned_transaction(env, clock, end):
    store = env[0]
    def guard(_):
        getattr(store.conn, end)()
        store.conn.execute("BEGIN IMMEDIATE")
        return limit()
    denied(env, guard, code="transaction_conflict")
    assert not store.conn.in_transaction


def test_guard_alone_is_not_an_admission(env, clock):
    refused(lambda: run(env, lambda _: pytest.fail("partial opt-in reached guard"), first=None),
            {"invalid_admission"})
    empty(env)
