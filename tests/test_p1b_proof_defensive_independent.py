"""B1b amendment05 defensive controls, actual disposable SQLite and clocks."""
import json
from types import SimpleNamespace

import pytest

from kindex import integrations, task_service
from kindex.config import Config
from kindex.store import Store
from test_p1_admission_independent import env, refused
from test_p1b_commit_proof_independent import (
    args, guard, independent_read_only, invoke, lookup, no_effect, scenario,
)


@pytest.mark.parametrize("delay", [0, 4, 5, 6, -1])
def test_real_admission_clock_pairing_interval_cannot_be_lost_before_effect(
    scenario, monkeypatch, delay
):
    _, _, policy, clock = scenario
    original_wire = policy.__call__
    def wire(command, payload, **kwargs):
        answer = original_wire(command, payload, **kwargs)
        if command == "describe":
            answer["valid_until"] = policy.original_time + 5
        return answer
    monkeypatch.setattr(integrations, "_signet", wire)
    # Only the first actual anchor clock sampling experiences a scheduler pause
    # following acquisition of wall time. We do not replace the sampler result.
    sample = integrations.proof_sample
    observed = []
    def first_sample(local_clock, *a, **kw):
        if observed:
            return sample(local_clock, *a, **kw)
        observed.append(True)
        def wall_then_pause():
            wall = local_clock.time()
            clock.mono += delay
            return wall
        bracket_clock = SimpleNamespace(time=wall_then_pause, monotonic=local_clock.monotonic)
        return sample(bracket_clock, *a, **kw)
    monkeypatch.setattr(integrations, "proof_sample", first_sample)
    callback = guard(changes={"clock_uncertainty_ms": 0}, expiry=120)
    if delay in {0, 4}:
        result = invoke(scenario, callback=callback)
        assert result["ok"] and result["commit_proof_state"] == "committed", result
        binding = lookup(scenario)["binding"]
        assert binding["admission_observation"] == {
            "wall_upper_ms": (policy.original_time + delay) * 1000,
            "monotonic_ns": int((100 + delay) * 1e9),
        }
    else:
        refused(lambda: invoke(scenario, callback=callback),
                {"invalid_admission", "authorization_mismatch", "final_permit_denied"})
        no_effect(scenario)
    assert observed == [True]


@pytest.mark.parametrize("survives", ["outcome-only", "observation-only", "both"])
def test_absent_exact_operation_with_any_surviving_link_is_not_genuine_absence(
    scenario, survives
):
    result = invoke(scenario)
    assert result["ok"] and independent_read_only(scenario)["state"] == "committed"
    conn = scenario[0].conn
    conn.execute("DELETE FROM meta WHERE key LIKE 'task.operation.%'")
    if survives == "outcome-only":
        conn.execute("DELETE FROM meta WHERE key LIKE 'task.proof-observation.%'")
    elif survives == "observation-only":
        conn.execute("DELETE FROM meta WHERE key LIKE 'task.outcome.%'")
    conn.commit()
    before, calls = conn.total_changes, list(scenario[2].calls)
    # Unrelated scoped and operation keys are still genuinely absent.
    assert lookup(scenario, item=args("different")) is None
    assert lookup(scenario, scope={**scenario[1], "session_id": "different"}) is None
    with pytest.raises(task_service.TaskServiceError) as error:
        lookup(scenario)
    assert error.value.code == "authorization_mismatch"
    assert conn.total_changes == before and scenario[2].calls == calls


def test_absent_open_qualified_store_is_readonly(scenario):
    assert independent_read_only(scenario) is None


@pytest.mark.parametrize("read_only", [False, True])
def test_lookup_rejects_unopened_store_without_creating_files_or_opening_connection(
    scenario, tmp_path, read_only
):
    directory = tmp_path / "must-remain-absent"
    store = Store(Config(data_dir=str(directory)), read_only=read_only)
    assert not directory.exists() and store._conn is None
    calls = list(scenario[2].calls)
    try:
        with pytest.raises(task_service.TaskServiceError) as error:
            task_service.lookup_committed_proof(store, "create", args(), scenario[1])
        assert error.value.code == "invalid_admission"
        assert not directory.exists()
        assert store._conn is None
        assert scenario[2].calls == calls
    finally:
        store.close()


def test_closed_existing_store_requires_explicit_reopen_and_preserves_proof(scenario):
    store, scope, policy, _ = scenario
    result = invoke(scenario)
    assert result["ok"]
    expected = lookup(scenario)
    reader = Store(store.config)
    reader.conn  # Explicitly opened through existing normal path.
    assert task_service.lookup_committed_proof(reader, "create", args(), scope) == expected
    reader.close()
    assert reader._conn is None
    calls = list(policy.calls)
    try:
        with pytest.raises(task_service.TaskServiceError) as error:
            task_service.lookup_committed_proof(reader, "create", args(), scope)
        assert error.value.code == "invalid_admission"
        assert reader._conn is None and policy.calls == calls
        assert lookup(scenario) == expected
    finally:
        reader.close()
