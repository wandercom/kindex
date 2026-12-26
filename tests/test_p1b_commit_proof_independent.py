"""P1-B1b independent, actual SQLite with synthetic local clock and Signet only."""
import json
import sqlite3
from types import SimpleNamespace

import pytest

from kindex import integrations, task_service, tasks
from test_p1_admission_independent import args as task_args, digest, env, refused

DIGEST = "a" * 64
OTHER = "b" * 64
def PASS(_):
    return True


def args(name="marker"):
    return {**task_args(name), "scope": "contextual"}


@pytest.fixture
def scenario(env, monkeypatch):
    store, scope, policy = env
    # Wire scope is the published Signet host scope; task scope additionally
    # opts out of global explicitly. Avoid touching the host clock.
    scope = {**scope, "include_global": False}
    clock = SimpleNamespace(mono=100.0, wall=float(policy.original_time))
    fake = SimpleNamespace(
        time=lambda: clock.wall, monotonic=lambda: clock.mono,
        time_ns=lambda: int(clock.wall * 1e9),
        monotonic_ns=lambda: int(clock.mono * 1e9),
    )
    monkeypatch.setattr(integrations, "time", fake)
    monkeypatch.setattr(task_service, "time", fake)
    return store, scope, policy, clock


def fields(item=None):
    return dict(
        tenant="tenant_fixture", request_id="request_fixture", request_version=1,
        effect_digest="1" * 64, source_ref="7" * 64, attempt_id="attempt_fixture",
        fence=3, runner_subject="runner_fixture", runner_epoch=2, host_id="host_fixture",
        host_epoch=4, boot_id="boot_fixture", key_id="key_fixture", key_epoch=5,
        adapter_sha="2" * 64, project_digest="3" * 64, store_digest="4" * 64,
        store_incarnation="incarnation_fixture", account_digest="5" * 64,
        args_digest=digest(args() if item is None else item), clock_epoch="clock_fixture",
        clock_uncertainty_ms=50, guard_proof_digest="6" * 64,
    )


def guard(item=None, changes=None, expiry=105.0):
    def callback(_):
        proof = integrations.FinalPermitProof(**{**fields(item), **(changes or {})})
        return integrations.FinalPermitLimit(DIGEST, expiry, proof=proof)
    return callback


def invoke(scenario, *, callback=None, item=None, scope=None, require=True, first=PASS):
    store, exact_scope, policy, _ = scenario
    return integrations.execute_task(
        store, "create", args() if item is None else item,
        exact_scope if scope is None else scope,
        source_tool="fixture.source", source_input={"private_source": "source-private-fixture"},
        expected_owner="signet-eval", expected_policy_revision=policy.revision,
        pre_effect_admission=first, final_permit_guard=guard(item) if callback is None else callback,
        require_commit_proof=require,
    )


def lookup(scenario, *, scope=None, item=None, expected=None, **evidence):
    store, exact_scope, _, _ = scenario
    return task_service.lookup_committed_proof(
        store, "create", args() if item is None else item,
        exact_scope if scope is None else scope, expected_binding_digest=expected, **evidence,
    )


def rows(scenario, prefix):
    return scenario[0].conn.execute(
        "SELECT key, value FROM meta WHERE key LIKE ? ORDER BY key", (prefix + "%",)
    ).fetchall()


def no_effect(scenario):
    assert not tasks.list_tasks(scenario[0], status="all", limit=None)
    for prefix in ("task.operation.", "task.outcome.", "task.proof-observation."):
        assert not rows(scenario, prefix)


def durable_row(scenario):
    found = rows(scenario, "task.operation.")
    assert len(found) == 1
    return found[0]["key"], json.loads(found[0]["value"])


def independent_read_only(scenario, expected=None):
    conn, _, policy, _ = scenario
    before = conn.conn.total_changes
    calls = list(policy.calls)
    first = lookup(scenario, expected=expected)
    second = lookup(scenario, expected=expected)
    assert first == second
    assert conn.conn.total_changes == before
    assert policy.calls == calls
    assert not conn.conn.in_transaction
    return first


def test_exact_same_commit_binding_observation_and_projection(scenario):
    store, scope, policy, clock = scenario
    # Hold the receipt pending to inspect local link without claiming external audit.
    result = invoke(scenario)
    assert result["ok"] and result["commit_proof_state"] == "committed", result
    proof = independent_read_only(scenario)
    assert proof["state"] == "committed" and proof["marker_state"] == "present"
    assert result["binding_digest"] == proof["binding_digest"]
    assert proof["operation_id"] == args()["operation_id"]
    assert proof["marker_task_id"] == result["task"]["id"]
    assert proof["result_digest"] == digest({"operation_id": result["operation_id"], "task": result["task"]})
    assert len(proof["binding_digest"]) == 64
    bound = proof["binding"]
    assert digest({"domain": "kindex-p1b-commit-binding-v1", "binding": bound}) == proof["binding_digest"]
    # Exact original signed-permit metadata and verified Signet context.
    assert bound["version"] == 1
    assert bound["proof"] == fields()
    assert bound["permit_digest"] == DIGEST
    assert bound["expires_monotonic_ns"] == 105_000_000_000
    assert bound["admission"]["receipt_digest"] == digest(policy.receipts[0])
    assert bound["admission"]["source_input_digest"] == digest({"private_source": "source-private-fixture"})
    assert bound["capability_valid_until"] == policy.original_time + 30
    assert bound["admission_observation"] == {
        "wall_upper_ms": int(clock.wall * 1000) + 50, "monotonic_ns": 100_000_000_000
    }
    assert bound["precommit_observation"] == bound["admission_observation"]
    assert bound["marker_task_id"] == result["task"]["id"]
    assert bound["result_digest"] == proof["result_digest"]
    assert proof["observation"]["binding_digest"] == proof["binding_digest"]
    assert proof["observation"]["clock_epoch"] == fields()["clock_epoch"]
    assert proof["observation"]["wall_upper_ms"] == int(clock.wall * 1000) + 50
    assert proof["observation"]["monotonic_ns"] == 100_000_000_000
    serialized = json.dumps(proof)
    assert "source-private-fixture" not in serialized
    assert scope["project_path"] not in serialized
    assert "Fixture marker" not in serialized
    persisted = durable_row(scenario)[1]
    assert persisted["binding_digest"] == proof["binding_digest"]
    assert persisted["commit_binding"] == bound
    outcome = json.loads(rows(scenario, "task.outcome.")[0]["value"])
    assert outcome["binding_digest"] == proof["binding_digest"]
    assert "binding_digest" not in outcome["authorization_receipt"]
    assert proof["binding_digest"] in rows(scenario, "task.proof-observation.")[0]["value"]
    assert policy.receipts[0] == policy.receipts[-1]
    assert len(tasks.list_tasks(store, status="all", limit=None)) == 1
    assert independent_read_only(scenario, proof["binding_digest"]) == proof


@pytest.mark.parametrize("changes", [
    {"tenant": "path/like"}, {"request_version": True}, {"fence": 0}, {"host_epoch": -1},
    {"clock_uncertainty_ms": 1001}, {"clock_uncertainty_ms": False},
    {"effect_digest": "0" * 64}, {"adapter_sha": "A" * 64},
    {"args_digest": OTHER}, {"source_ref": "source_fixture"}, {"store_incarnation": ""},
    {"clock_epoch": "x" * 129},
])
def test_malformed_or_wrong_commit_proof_is_never_an_effect(scenario, changes):
    refused(lambda: invoke(scenario, callback=guard(changes=changes)),
            {"invalid_admission", "final_permit_denied", "authorization_mismatch"})
    no_effect(scenario)


@pytest.mark.parametrize("change", ["missing-global", "true-global", "nonbool-global", "noncontextual", "proof-absent", "without-optin", "optin-int"])
def test_proof_requires_exact_opt_in_scope_and_typed_evidence(scenario, change):
    scope = dict(scenario[1])
    options = {}
    if change == "missing-global":
        scope.pop("include_global")
    if change == "true-global":
        scope["include_global"] = True
    if change == "nonbool-global":
        scope["include_global"] = 0
    if change == "noncontextual":
        options["item"] = {**args(), "scope": "global"}
    if change == "proof-absent":
        options["callback"] = lambda _: integrations.FinalPermitLimit(DIGEST, 105)
    if change == "without-optin":
        options["require"] = False
    if change == "optin-int":
        options["require"] = 1
    refused(lambda: invoke(scenario, scope=scope, **options), {"invalid_admission", "final_permit_denied"})
    no_effect(scenario)


def test_scoped_lookup_rejects_wrong_input_expected_binding_and_never_reauthorizes(scenario):
    result = invoke(scenario)
    assert result["ok"]
    proof = independent_read_only(scenario)
    before = scenario[0].conn.total_changes
    calls = list(scenario[2].calls)
    scenario[2].available = False
    with pytest.raises(task_service.TaskServiceError) as wrong:
        lookup(scenario, item={**args(), "title": "different"})
    assert wrong.value.code == "operation_conflict"
    with pytest.raises(task_service.TaskServiceError) as wrong:
        lookup(scenario, expected=OTHER)
    assert wrong.value.code == "authorization_mismatch"
    assert lookup(scenario, scope={**scenario[1], "session_id": "other"}) is None
    assert lookup(scenario, item=args("absent")) is None
    assert lookup(scenario, expected=proof["binding_digest"]) == proof
    assert scenario[0].conn.total_changes == before
    assert scenario[2].calls == calls


@pytest.mark.parametrize("older", ["legacy", "B1a"])
def test_legacy_or_b1a_completed_operation_cannot_gain_proof_on_replay(scenario, older):
    store, scope, policy, _ = scenario
    kwargs = {} if older == "legacy" else {
        "expected_policy_revision": policy.revision, "pre_effect_admission": PASS,
        "final_permit_guard": lambda _: integrations.FinalPermitLimit(DIGEST, 105),
    }
    original = integrations.execute_task(store, "create", args(), scope, expected_owner="signet-eval", **kwargs)
    assert original["ok"]
    before = durable_row(scenario)
    prior = independent_read_only(scenario)
    assert prior == {"state": "legacy", "operation_id": args()["operation_id"]}
    with pytest.raises(task_service.TaskServiceError):
        lookup(scenario, expected=OTHER)
    repeat = invoke(scenario, callback=lambda _: pytest.fail("legacy replay attempted final guard"),
                    first=lambda _: pytest.fail("legacy replay attempted first admission"))
    assert repeat["ok"] and repeat["replayed"]
    assert repeat["commit_proof_state"] == "replay_unverified"
    assert "binding_digest" not in repeat
    assert repeat["task"]["id"] == original["task"]["id"]
    assert durable_row(scenario) == before
    assert independent_read_only(scenario) == prior
    assert not rows(scenario, "task.proof-observation.")


def test_precommit_deadline_rolls_back_real_staged_write_and_proof(scenario, monkeypatch):
    store, _, _, clock = scenario
    original = task_service._apply
    staged = []
    def apply(*a, **kw):
        result = original(*a, **kw)
        assert store.conn.in_transaction
        assert len(tasks.list_tasks(store, status="all", limit=None)) == 1
        staged.append(True)
        clock.mono = 105
        return result
    monkeypatch.setattr(task_service, "_apply", apply)
    refused(lambda: invoke(scenario), {"final_permit_denied", "authorization_mismatch"})
    assert staged == [True]
    no_effect(scenario)
    assert not store.conn.in_transaction


def test_late_real_commit_is_historical_unknown_without_fresh_timing_on_replay(scenario):
    store, _, _, clock = scenario
    old = store.conn
    old.close()
    seen = []
    class DelayedCommit(sqlite3.Connection):
        def commit(self):
            marker = self.execute("SELECT key FROM meta WHERE key LIKE 'task.operation.%'").fetchone()
            super().commit()
            if marker and not seen:
                seen.append(True)
                clock.mono = 105.0  # exactly at exclusive permit deadline, after actual commit
    conn = sqlite3.connect(str(store.db_path), factory=DelayedCommit)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    store._conn = conn
    result = invoke(scenario)
    assert seen == [True] and result["ok"]
    assert result["commit_proof_state"] == "outcome_unknown"
    assert len(tasks.list_tasks(store, status="all", limit=None)) == 1
    assert task_service.lookup_completed(store, "create", args(), scenario[1])["task"]["id"] == result["task"]["id"]
    proof = independent_read_only(scenario)
    assert proof["state"] == "outcome_unknown"
    record = durable_row(scenario)
    clock.mono = 200
    replay = invoke(scenario, callback=lambda _: pytest.fail("replay final guard"))
    assert replay["ok"] and replay["replayed"]
    assert replay["commit_proof_state"] == "replay_unverified" and "binding_digest" not in replay
    assert independent_read_only(scenario) == proof
    assert durable_row(scenario) == record


def test_audit_delivery_delay_is_not_commit_return_delay(scenario, monkeypatch):
    _, _, policy, clock = scenario
    original = policy.__call__
    def wire(command, payload, **kwargs):
        if command == "record-result":
            clock.mono = 110
        return original(command, payload, **kwargs)
    monkeypatch.setattr(integrations, "_signet", wire)
    result = invoke(scenario)
    assert clock.mono == 110 and result["ok"]
    assert result["commit_proof_state"] == "committed"
    assert independent_read_only(scenario)["state"] == "committed"


def test_observation_storage_failure_preserves_marker_and_cannot_be_retried(scenario):
    store, _, _, clock = scenario
    store.conn.execute("""CREATE TRIGGER fixture_observation_fault BEFORE INSERT ON meta
                        WHEN NEW.key LIKE 'task.proof-observation.%'
                        BEGIN SELECT RAISE(ABORT, 'fixture observation unavailable'); END""")
    store.conn.commit()
    result = invoke(scenario)
    assert result["ok"] and result["commit_proof_state"] == "outcome_unknown", result
    assert len(tasks.list_tasks(store, status="all", limit=None)) == 1
    original = durable_row(scenario)
    assert independent_read_only(scenario)["state"] == "outcome_unknown"
    assert not rows(scenario, "task.proof-observation.")
    store.conn.execute("DROP TRIGGER fixture_observation_fault")
    store.conn.commit()
    clock.mono = 106
    replay = invoke(scenario, callback=lambda _: pytest.fail("replay attempted proof"))
    assert replay["ok"] and replay["replayed"]
    assert replay["commit_proof_state"] == "replay_unverified" and "binding_digest" not in replay
    assert durable_row(scenario) == original
    assert independent_read_only(scenario)["state"] == "outcome_unknown"
    assert not rows(scenario, "task.proof-observation.")


def test_stored_binding_or_result_corruption_does_not_project_as_valid(scenario):
    result = invoke(scenario)
    assert result["ok"]
    key, record = durable_row(scenario)
    record["result"]["task"]["title"] = "tampered marker"
    conn = scenario[0].conn
    conn.execute("UPDATE meta SET value=? WHERE key=?", (json.dumps(record), key))
    conn.commit()
    with pytest.raises(task_service.TaskServiceError) as error:
        lookup(scenario)
    assert error.value.code == "authorization_mismatch"


@pytest.mark.parametrize("problem", ["observation-missing", "observation-invalid", "marker-changed", "marker-deleted"])
def test_observation_integrity_and_historical_marker_status_are_separate(scenario, problem):
    result = invoke(scenario)
    assert result["ok"]
    conn = scenario[0].conn
    if problem == "observation-missing":
        conn.execute("DELETE FROM meta WHERE key LIKE 'task.proof-observation.%'")
    elif problem == "observation-invalid":
        conn.execute("UPDATE meta SET value='{}' WHERE key LIKE 'task.proof-observation.%'")
    elif problem == "marker-changed":
        conn.execute("UPDATE nodes SET title='mismatched marker' WHERE id=?", (result["task"]["id"],))
    elif problem == "marker-deleted":
        conn.execute("DELETE FROM nodes WHERE id=?", (result["task"]["id"],))
    conn.commit()
    projected = independent_read_only(scenario)
    if problem.startswith("marker-"):
        assert projected["state"] == "committed"
        assert projected["binding_digest"] == result["binding_digest"]
        assert projected["marker_state"] == ("changed" if problem == "marker-changed" else "missing")
    else:
        assert projected["state"] == "outcome_unknown"
        assert projected["marker_state"] == "present"


@pytest.mark.parametrize("sample", ["nan-wall", "nan-monotonic", "no-clock"])
def test_missing_or_uncertain_commit_return_clock_never_claims_qualification(scenario, monkeypatch, sample):
    store, _, _, clock = scenario
    original = store.conn
    original.close()
    seen = []
    class UncertainCommit(sqlite3.Connection):
        def commit(self):
            marker = self.execute("SELECT key FROM meta WHERE key LIKE 'task.operation.%'").fetchone()
            super().commit()
            if marker and not seen:
                seen.append(True)
                if sample == "nan-wall":
                    clock.wall = float("nan")
                elif sample == "nan-monotonic":
                    clock.mono = float("nan")
                else:
                    def missing():
                        raise RuntimeError("synthetic clock observation unavailable")
                    monkeypatch.setattr(task_service.time, "time", missing)
    connection = sqlite3.connect(str(store.db_path), factory=UncertainCommit)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys=ON")
    store._conn = connection
    result = invoke(scenario)
    assert seen and result["ok"], result
    assert result["commit_proof_state"] == "outcome_unknown"
    assert independent_read_only(scenario)["state"] == "outcome_unknown"
    assert len(tasks.list_tasks(store, status="all", limit=None)) == 1


def test_binding_and_outcome_link_are_already_present_in_original_marker_commit(scenario):
    store, _, _, _ = scenario
    store.conn.close()
    verified = []
    class WitnessCommit(sqlite3.Connection):
        def commit(self):
            marker = self.execute("SELECT value FROM meta WHERE key LIKE 'task.operation.%'").fetchone()
            if marker and not verified:
                record = json.loads(marker["value"])
                outcome = self.execute("SELECT value FROM meta WHERE key LIKE 'task.outcome.%'").fetchone()
                observation = self.execute("SELECT value FROM meta WHERE key LIKE 'task.proof-observation.%'").fetchone()
                assert self.in_transaction
                assert record["commit_binding"]["marker_task_id"] == record["result"]["task"]["id"]
                assert json.loads(outcome["value"])["binding_digest"] == record["binding_digest"]
                assert observation is None
                # A separate connection cannot see the uncommitted mutation/proof.
                with sqlite3.connect(str(store.db_path)) as observer:
                    assert not observer.execute("SELECT key FROM meta WHERE key LIKE 'task.operation.%'").fetchone()
                    assert not observer.execute("SELECT id FROM nodes WHERE type='task'").fetchone()
                verified.append(record["binding_digest"])
            super().commit()
    conn = sqlite3.connect(str(store.db_path), factory=WitnessCommit)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    store._conn = conn
    result = invoke(scenario)
    assert result["ok"] and result["commit_proof_state"] == "committed"
    proof = independent_read_only(scenario)
    assert verified == [proof["binding_digest"]]


def test_exact_known_permit_attempt_fence_are_required_as_complete_tuple(scenario):
    result = invoke(scenario)
    assert result["ok"]
    original = lookup(scenario)
    pins = {"expected_permit_digest": DIGEST, "expected_attempt_id": fields()["attempt_id"],
            "expected_fence": fields()["fence"]}
    assert lookup(scenario, **pins) == original
    for wrong in (
        {**pins, "expected_permit_digest": OTHER}, {**pins, "expected_attempt_id": "wrong"},
        {**pins, "expected_fence": 99}, {**pins, "expected_fence": True},
        {"expected_permit_digest": DIGEST}, {"expected_attempt_id": fields()["attempt_id"]},
        {"expected_fence": fields()["fence"]},
    ):
        with pytest.raises(task_service.TaskServiceError) as error:
            lookup(scenario, **wrong)
        assert error.value.code in {"authorization_mismatch", "invalid_admission"}


def test_reader_refuses_caller_transaction_and_never_consumes_it(scenario):
    result = invoke(scenario)
    assert result["ok"]
    conn = scenario[0].conn
    original = lookup(scenario)
    conn.execute("BEGIN IMMEDIATE")
    conn.execute("UPDATE meta SET value='{}' WHERE key LIKE 'task.operation.%'")
    assert conn.in_transaction
    with pytest.raises(task_service.TaskServiceError) as error:
        lookup(scenario)
    assert error.value.code == "transaction_conflict"
    assert conn.in_transaction
    conn.rollback()
    assert lookup(scenario) == original


def test_missing_binding_with_existing_observation_or_outcome_link_is_not_legacy(scenario):
    result = invoke(scenario)
    assert result["ok"]
    key, record = durable_row(scenario)
    record.pop("commit_binding")
    record.pop("binding_digest")
    conn = scenario[0].conn
    conn.execute("UPDATE meta SET value=? WHERE key=?", (json.dumps(record), key))
    conn.commit()
    with pytest.raises(task_service.TaskServiceError) as error:
        lookup(scenario)
    assert error.value.code == "authorization_mismatch"


def test_transactional_replay_after_another_call_won_never_returns_new_proof(scenario, monkeypatch):
    store, _, _, _ = scenario
    actual_lookup = task_service.lookup_completed
    winners = []
    def after_read(*a, **kw):
        seen = actual_lookup(*a, **kw)
        if seen is None and not winners:
            # Simulate exact competing operation committed after prior lookup,
            # before outer re-adjudication; real winner uses same SQLite store.
            monkeypatch.setattr(task_service, "lookup_completed", actual_lookup)
            winners.append(invoke(scenario))
        return seen
    monkeypatch.setattr(task_service, "lookup_completed", after_read)
    result = invoke(scenario, callback=lambda _: pytest.fail("transactional replay ran final guard"),
                    first=lambda _: pytest.fail("transactional replay ran pre-admission"))
    assert len(winners) == 1 and winners[0]["ok"]
    assert result["ok"] and result["replayed"]
    assert result["commit_proof_state"] == "replay_unverified" and "binding_digest" not in result
    assert result["task"]["id"] == winners[0]["task"]["id"]
    assert len(tasks.list_tasks(store, status="all", limit=None)) == 1
    assert lookup(scenario)["binding_digest"] == winners[0]["binding_digest"]


@pytest.mark.parametrize("regress", [False, True])
def test_conservative_paired_clock_precommit_refuses_wall_rollback_or_monotonic_regression(scenario, monkeypatch, regress):
    store, _, policy, clock = scenario
    original = task_service._apply
    staged = []
    def apply(*a, **kw):
        result = original(*a, **kw)
        assert store.conn.in_transaction
        staged.append(True)
        clock.wall = policy.original_time - 10
        clock.mono = 99 if regress else 130
        return result
    monkeypatch.setattr(task_service, "_apply", apply)
    refused(lambda: invoke(scenario, callback=guard(expiry=200)),
            {"authorization_mismatch", "final_permit_denied", "invalid_admission"})
    assert staged == [True]
    no_effect(scenario)


@pytest.mark.parametrize("regress", [False, True])
def test_conservative_paired_clock_commit_return_unknown_even_if_wall_rolled_back(scenario, regress):
    store, _, policy, clock = scenario
    store.conn.close()
    seen = []
    class DelayedCommit(sqlite3.Connection):
        def commit(self):
            marker = self.execute("SELECT key FROM meta WHERE key LIKE 'task.operation.%'").fetchone()
            super().commit()
            if marker and not seen:
                seen.append(True)
                clock.wall = policy.original_time - 10
                clock.mono = 99 if regress else 130
    conn = sqlite3.connect(str(store.db_path), factory=DelayedCommit)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    store._conn = conn
    result = invoke(scenario, callback=guard(expiry=200))
    assert seen and result["ok"] and result["commit_proof_state"] == "outcome_unknown"
    assert lookup(scenario)["state"] == "outcome_unknown"
    assert len(tasks.list_tasks(store, status="all", limit=None)) == 1


def test_actual_commit_then_error_is_unknown_not_definite_rollback(scenario):
    store, _, _, _ = scenario
    store.conn.close()
    seen = []
    class AmbiguousCommit(sqlite3.Connection):
        def commit(self):
            marker = self.execute("SELECT key FROM meta WHERE key LIKE 'task.operation.%'").fetchone()
            super().commit()
            if marker and not seen:
                seen.append(True)
                raise sqlite3.OperationalError("synthetic commit return interrupted")
    conn = sqlite3.connect(str(store.db_path), factory=AmbiguousCommit)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    store._conn = conn
    result = invoke(scenario)
    assert seen
    assert (result.get("commit_proof_state") == "outcome_unknown"
            or result.get("error", {}).get("code") == "outcome_unknown"), result
    assert len(tasks.list_tasks(store, status="all", limit=None)) == 1
    assert lookup(scenario)["state"] == "outcome_unknown"
    assert not rows(scenario, "task.proof-observation.")


@pytest.mark.parametrize("phase,delta", [("final", 0), ("final", 4), ("final", 5),
                                        ("final", 6), ("final", -1), ("pre", 6)])
def test_initial_verified_clock_anchor_cannot_reset_after_trusted_callback(
    scenario, monkeypatch, phase, delta
):
    _, _, policy, clock = scenario
    original_wire = policy.__call__
    def wire(command, payload, **kwargs):
        answer = original_wire(command, payload, **kwargs)
        if command == "describe":
            answer["valid_until"] = policy.original_time + 5
        return answer
    monkeypatch.setattr(integrations, "_signet", wire)
    if phase == "pre":
        # Move wall backward to receipt authorization time, not before it.
        # Ordinary Signet freshness checks therefore cannot mask the anchor failure.
        clock.wall = policy.original_time + 1
    calls = []
    def move():
        calls.append(True)
        clock.mono += delta
        if delta:
            clock.wall = policy.original_time - (1 if phase == "final" else 0)
    def first(_):
        if phase == "pre":
            move()
        return True
    def final(ctx):
        if phase == "final":
            move()
        return guard(changes={"clock_uncertainty_ms": 0}, expiry=120)(ctx)
    result = invoke(scenario, callback=final, first=first)
    assert calls == [True]
    if phase == "final" and delta in {0, 4}:
        assert result["ok"] and result["commit_proof_state"] == "committed", result
        proof = lookup(scenario)
        assert proof["binding"]["admission_observation"] == {
            "wall_upper_ms": policy.original_time * 1000,
            "monotonic_ns": 100_000_000_000,
        }
        assert proof["binding"]["precommit_observation"]["wall_upper_ms"] >= (
            policy.original_time + delta
        ) * 1000
    else:
        assert not result["ok"], result
        assert result["error"]["code"] in {"authorization_mismatch", "final_permit_denied",
                                           "invalid_admission"}
        no_effect(scenario)


def test_exact_persisted_sanitized_receipt_digest_and_original_evidence(scenario):
    result = invoke(scenario)
    assert result["ok"]
    projected = independent_read_only(scenario)
    persisted = json.loads(rows(scenario, "task.outcome.")[0]["value"])
    assert projected["binding"]["persisted_receipt_digest"] == digest(persisted["authorization_receipt"])
    assert projected["binding"]["admission"]["receipt_digest"] == digest(scenario[2].receipts[0])
    assert projected["state"] == "committed"


@pytest.mark.parametrize("alteration", ["evidence", "unexpected-field", "remove-field"])
def test_readonly_proof_refuses_any_persisted_authorization_receipt_tamper(scenario, alteration):
    result = invoke(scenario)
    assert result["ok"]
    # Matching commit and exact readback must work before deliberate alteration.
    original = independent_read_only(scenario)
    assert original["state"] == "committed"
    operation = durable_row(scenario)
    row = rows(scenario, "task.outcome.")[0]
    persisted = json.loads(row["value"])
    auth = persisted["authorization_receipt"]
    if alteration == "evidence":
        auth["evidence"] = "other"
    elif alteration == "unexpected-field":
        auth["extra"] = "unrelated-inert"
    else:
        auth.pop("evidence")
    conn = scenario[0].conn
    conn.execute("UPDATE meta SET value=? WHERE key=?", (json.dumps(persisted), row["key"]))
    conn.commit()
    changes = conn.total_changes
    calls = list(scenario[2].calls)
    with pytest.raises(task_service.TaskServiceError) as error:
        lookup(scenario, expected=original["binding_digest"])
    assert error.value.code == "authorization_mismatch"
    assert conn.total_changes == changes
    assert scenario[2].calls == calls
    assert durable_row(scenario) == operation
    assert len(tasks.list_tasks(scenario[0], status="all", limit=None)) == 1


def test_verified_original_receipt_digest_is_distinct_from_redacted_persisted_receipt_digest(scenario):
    policy = scenario[2]
    # Explicitly synthetic fixture-only string, never a credential or real source.
    sentinel = "INERT-FIXTURE-VALUE"
    policy.receipt_edit["token"] = sentinel
    result = invoke(scenario)
    assert result["ok"], result
    proof = independent_read_only(scenario)
    assert proof["state"] == "committed"
    raw_digest = digest(policy.receipts[0])
    outcome = json.loads(rows(scenario, "task.outcome.")[0]["value"])
    persisted = outcome["authorization_receipt"]
    assert persisted["token"] == "[REDACTED]"
    assert raw_digest != digest(persisted)
    assert proof["binding"]["admission"]["receipt_digest"] == raw_digest
    assert proof["binding"]["persisted_receipt_digest"] == digest(persisted)
    assert sentinel not in json.dumps(proof)
    assert sentinel not in json.dumps(outcome)
