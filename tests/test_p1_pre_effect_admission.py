"""Trusted opt-in pre-effect prerequisite; stub only local Signet protocol."""
from dataclasses import FrozenInstanceError
from copy import deepcopy
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
import subprocess
import threading
import time

import pytest

from kindex import integrations, task_service, tasks


@pytest.fixture
def scope(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    subprocess.run(["git", "init", "-q", str(root)], check=True, capture_output=True)
    return {"project_path": str(root.resolve()), "session_id": "p1-fixture", "agent": "p1-runner"}


class Signet:
    def __init__(self, scope):
        self.scope = scope
        self.revision = "policy-p1"
        self.adapter = "fixture-adapter"
        self.now = int(time.time())
        self.expires = self.now + 30
        self.active = True
        self.decision = "allow"
        self.calls = []
        self.modify = lambda receipt: None

    def __call__(self, command, payload):
        self.calls.append((command, deepcopy(payload)))
        if command == "describe":
            return {"protocol_version": 1, "owner": "signet-eval", "active": self.active,
                    "reason": None if self.active else "disabled", "scope": self.scope,
                    "policy_revision": self.revision, "adapter_revision": self.adapter,
                    "valid_until": self.expires,
                    "capabilities": {"task_enforcement": {"ready": self.active, "protocol_version": 1,
                                                          "targets": ["create", "get"]}}}
        if command == "adjudicate":
            if self.decision != "allow":
                return {"protocol_version": 1, "owner": "signet-eval", "decision": self.decision}
            receipt = {"protocol_version": 1, "owner": "signet-eval", "operation_id": payload["operation_id"],
                       "scope": self.scope, "scope_digest": integrations._digest(self.scope),
                       "input_digest": integrations._digest(payload["input"]),
                       "source_input_digest": integrations._digest(payload["source_input"]),
                       "source_tool": payload["source_tool"], "target_tool": payload["target_tool"],
                       "policy_revision": self.revision, "adapter_revision": self.adapter,
                       "authorized_at": self.now, "expires_at": self.expires, "evidence": "authorized_intent"}
            self.modify(receipt)
            return {"protocol_version": 1, "owner": "signet-eval", "decision": "allow",
                    "policy_revision": self.revision, "receipt": receipt}
        assert command == "record-result"
        return None  # No external delivery; preserve pending local evidence.


@pytest.fixture
def fixture(scope, monkeypatch):
    signet = Signet(scope)
    monkeypatch.setattr(integrations, "_signet", signet)
    store = integrations.open_project_store(scope)
    try:
        yield store, signet
    finally:
        store.close()


def args(op="p1-marker"):
    return {"operation_id": op, "title": "P1 fixture marker", "scope": "contextual"}


def execute(store, scope, *, callback=None, revision="policy-p1", arguments=None, **kw):
    return integrations.execute_task(store, "create", args() if arguments is None else arguments, scope,
                                     source_tool="kindex.task.create", expected_owner="signet-eval",
                                     expected_policy_revision=revision, pre_effect_admission=callback, **kw)


def empty(store, scope):
    assert not tasks.list_tasks(store, status="all", limit=None)
    assert not store.conn.execute("SELECT key FROM meta WHERE key LIKE 'task.operation.%' OR key LIKE 'task.outcome.%'").fetchall()
    assert task_service.lookup_completed(store, "create", args(), scope) is None


def test_authorized_immutable_callback_at_transaction_and_replay(fixture, scope):
    store, signet = fixture
    seen = []
    def callback(context):
        assert store.conn.in_transaction
        assert not tasks.list_tasks(store, status="all", limit=None)
        assert context.protocol_version == 1 and context.owner == "signet-eval"
        assert context.operation == "create" and context.operation_id == "p1-marker"
        assert context.policy_revision == "policy-p1" and context.adapter_revision == "fixture-adapter"
        assert context.source_tool == context.target_tool == "kindex.task.create"
        assert len(context.scope_digest) == len(context.receipt_digest) == 64
        with pytest.raises(FrozenInstanceError):
            context.operation_id = "changed"
        assert not hasattr(context, "scope") and not hasattr(context, "args")
        seen.append(context)
        return True
    first = execute(store, scope, callback=callback)
    assert first["ok"], first
    assert len(seen) == 1
    requests = [p for c, p in signet.calls if c == "adjudicate"]
    assert len(requests) == 3 and requests[0] == requests[1] == requests[2]
    assert len(tasks.list_tasks(store, status="all", limit=None)) == 1
    readback = task_service.lookup_completed(store, "create", args(), scope)
    assert readback["task"]["id"] == first["task"]["id"] and readback["replayed"]
    signet.active = False
    repeated = execute(store, scope, callback=callback)
    assert repeated["ok"] and repeated["replayed"] and repeated["task"]["id"] == first["task"]["id"]
    assert len(seen) == 1
    assert len([c for c, _ in signet.calls if c == "adjudicate"]) == 3


@pytest.mark.parametrize("value", [False, None, 1, "yes"])
def test_callback_requires_literal_true(fixture, scope, value):
    store, signet = fixture
    result = execute(store, scope, callback=lambda _: value)
    assert result["error"]["code"] == "pre_effect_denied"
    empty(store, scope)
    assert not any(c == "record-result" for c, _ in signet.calls)


def test_callback_exception_redacted(fixture, scope):
    store, signet = fixture
    def callback(_):
        raise RuntimeError("SYNTHETIC PRIVATE DETAIL")
    result = execute(store, scope, callback=callback)
    assert result["error"]["code"] == "pre_effect_denied"
    assert "SYNTHETIC PRIVATE DETAIL" not in str(result)
    empty(store, scope)


@pytest.mark.parametrize("change", ["revision", "adapter", "expiry", "denial", "receipt"])
def test_drift_during_callback_no_effect(fixture, scope, change):
    store, signet = fixture
    seen = []
    def callback(context):
        seen.append(context)
        if change == "revision":
            signet.revision = "policy-p2"
        elif change == "adapter":
            signet.adapter = "replacement-adapter"
        elif change == "expiry":
            signet.expires = int(time.time())
        elif change == "denial":
            signet.decision = "deny"
        else:
            signet.modify = lambda receipt: receipt.update({"authorized_at": receipt["authorized_at"] - 1})
        return True
    result = execute(store, scope, callback=callback)
    assert not result["ok"] and len(seen) == 1
    empty(store, scope)


@pytest.mark.parametrize("field", ["source_input_digest", "adapter_revision", "authorized_at", "evidence"])
def test_missing_required_receipt_binding_never_callback(fixture, scope, field):
    store, signet = fixture
    signet.modify = lambda receipt: receipt.pop(field)
    seen = []
    with pytest.raises(integrations.IntegrationError, match="admission receipt"):
        execute(store, scope, callback=lambda x: seen.append(x) or True)
    assert not seen
    empty(store, scope)


def test_initial_policy_mismatch_and_unsupported_refuse(fixture, scope):
    store, signet = fixture
    seen = []
    with pytest.raises(integrations.IntegrationError) as error:
        execute(store, scope, callback=lambda x: seen.append(x) or True, revision="wrong")
    assert error.value.code == "policy_revision_changed"
    assert not any(c == "adjudicate" for c, _ in signet.calls)
    signet.decision = "ask"
    assert execute(store, scope, callback=lambda x: seen.append(x) or True)["error"]["code"] == "policy_denied"
    assert not seen
    empty(store, scope)


def test_legacy_unchanged_and_explicit_opt_in_parameters(fixture, scope):
    store, signet = fixture
    for kw in ({"pre_effect_admission": lambda _: True}, {"expected_policy_revision": "policy-p1"},
               {"pre_effect_admission": True, "expected_policy_revision": "policy-p1", "expected_owner": "signet-eval"}):
        with pytest.raises(integrations.IntegrationError) as error:
            integrations.execute_task(store, "create", args(), scope, **kw)
        assert error.value.code == "invalid_admission"
    assert not signet.calls
    with pytest.raises(integrations.IntegrationError) as error:
        execute(store, {**scope, "authorization_receipt": {"forged": "yes"}}, callback=lambda _: True)
    assert error.value.code == "invalid_admission"
    signet.modify = lambda receipt: [receipt.pop(k) for k in ("source_input_digest", "adapter_revision", "authorized_at", "evidence")]
    # Legacy caller is intentionally untouched, including prior optional fields.
    assert integrations.execute_task(store, "create", args(), scope, expected_owner="signet-eval")["ok"]


def test_opt_in_scope_and_args_are_isolated_from_retained_callback_alias(fixture, scope):
    store, signet = fixture
    original = args()
    retained_scope = dict(scope)
    def callback(_):
        original["title"] = "changed"
        retained_scope["session_id"] = "changed"
        return True
    result = execute(store, retained_scope, callback=callback, arguments=original)
    assert result["ok"] and result["task"]["title"] == "P1 fixture marker"
    assert task_service.lookup_completed(store, "create", args(), scope)["task"]["id"] == result["task"]["id"]


def test_exact_concurrent_create_calls_callback_once(fixture, scope):
    store, signet = fixture
    barrier = threading.Barrier(2)
    seen = []
    lock = threading.Lock()
    def callback(_):
        with lock:
            seen.append(True)
        return True
    # Open/qualify each SQLite connection before racing actual task writes.
    store.conn.execute("SELECT 1")
    def lane():
        with lock:
            own = integrations.open_project_store(scope)
            own.conn.execute("SELECT 1")
        try:
            barrier.wait(timeout=5)
            return execute(own, scope, callback=callback)
        finally:
            own.close()
    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = list(pool.map(lambda _: lane(), range(2)))
    assert first["ok"] and second["ok"], (first, second)
    assert first["task"]["id"] == second["task"]["id"]
    assert sum(r["replayed"] for r in (first, second)) == 1
    assert len(seen) == 1 and len(tasks.list_tasks(store, status="all", limit=None)) == 1


def test_initial_receipt_expiry_equality_refused(fixture, scope):
    store, signet = fixture
    seen = []
    signet.modify = lambda receipt: receipt.update({"expires_at": signet.now})
    with pytest.raises(integrations.IntegrationError):
        execute(store, scope, callback=lambda x: seen.append(x) or True)
    assert not seen
    empty(store, scope)


def test_target_transaction_wait_policy_drift_before_callback(fixture, scope, monkeypatch):
    store, signet = fixture
    seen = []
    original = tasks.transaction
    @contextmanager
    def after_lock(target):
        with original(target) as conn:
            signet.revision = "policy-p2"
            yield conn
    monkeypatch.setattr(tasks, "transaction", after_lock)
    result = execute(store, scope, callback=lambda x: seen.append(x) or True)
    assert result["error"]["code"] == "policy_revision_changed"
    assert not seen
    empty(store, scope)


@pytest.mark.parametrize("expire_at_adjudication", [1, 2, 3])
def test_describe_validity_checked_after_its_exact_adjudication(fixture, scope, monkeypatch, expire_at_adjudication):
    store, signet = fixture
    clock = [float(signet.now)]
    count = [0]
    seen = []
    monkeypatch.setattr(integrations.time, "time", lambda: clock[0])
    def short_capability(command, payload):
        answer = signet(command, payload)
        if command == "describe":
            answer["valid_until"] = signet.now + 2
        elif command == "adjudicate":
            count[0] += 1
            if count[0] == expire_at_adjudication:
                clock[0] = signet.now + 2
        return answer
    monkeypatch.setattr(integrations, "_signet", short_capability)
    callback = lambda ctx: seen.append(ctx) or True
    if expire_at_adjudication == 1:
        with pytest.raises(integrations.IntegrationError) as error:
            execute(store, scope, callback=callback)
        assert error.value.code == "authorization_mismatch"
    else:
        result = execute(store, scope, callback=callback)
        assert result["error"]["code"] == "authorization_mismatch"
    assert len(seen) == (1 if expire_at_adjudication == 3 else 0)
    empty(store, scope)

def _stale_concept(store):
    node = store.add_node("Synthetic stale read", queue_embedding=False)
    store.conn.execute("UPDATE nodes SET last_accessed='2000-01-01T00:00:00+00:00' WHERE id=?", (node,))
    store.conn.commit()
    return node


def test_callback_get_node_releases_lock_then_competing_create(fixture, scope):
    store, signet = fixture
    node = _stale_concept(store)
    contender = integrations.open_project_store(scope)
    seen = []
    try:
        def callback(_):
            assert store.conn.in_transaction
            assert store.get_node(node)
            assert not store.conn.in_transaction
            seen.append(execute(contender, scope))
            return True
        result = execute(store, scope, callback=callback)
        assert seen[0]["ok"]
        markers = tasks.list_tasks(store, status="all", limit=None)
        assert len(markers) == 1, (result, len(markers))
        assert result["error"]["code"] == "transaction_conflict"
        assert task_service.lookup_completed(store, "create", args(), scope)["task"]["id"] == seen[0]["task"]["id"]
    finally:
        contender.close()


@pytest.mark.parametrize("method,replace", [
    ("commit", False), ("rollback", False), ("commit", True), ("rollback", True),
])
def test_callback_loses_original_transaction(fixture, scope, method, replace):
    store, signet = fixture
    def callback(_):
        getattr(store.conn, method)()
        if replace:
            store.conn.execute("BEGIN IMMEDIATE")
        return True
    result = execute(store, scope, callback=callback)
    assert result["error"]["code"] == "transaction_conflict"
    empty(store, scope)
    assert not store.conn.in_transaction


def test_callback_peek_preserves_owned_transaction(fixture, scope):
    store, signet = fixture
    node = _stale_concept(store)
    def callback(_):
        assert store.peek_node(node)
        assert store.conn.in_transaction
        return True
    result = execute(store, scope, callback=callback)
    assert result["ok"] and len(tasks.list_tasks(store, status="all", limit=None)) == 1

def test_final_guard_after_exact_last_adjudication(fixture, scope):
    store, signet = fixture
    seen=[]
    def guard(context):
        assert store.conn.in_transaction
        assert isinstance(context, integrations.FinalPermitAdmission)
        assert context.capability_valid_until == signet.expires
        assert context.admission.receipt_digest
        assert len([c for c,_ in signet.calls if c=="adjudicate"]) == 3
        seen.append(context)
        return integrations.FinalPermitLimit("a"*64, time.monotonic()+5)
    result=execute(store, scope, callback=lambda _:True, final_permit_guard=guard)
    assert result["ok"] and len(seen)==1
    repeated=execute(store, scope, callback=lambda _:False, final_permit_guard=guard)
    assert repeated["replayed"] and len(seen)==1


@pytest.mark.parametrize("wrong",[None,True,1,("a"*64,1),integrations.FinalPermitLimit("0"*64,1e18),
    integrations.FinalPermitLimit("a"*64,float("inf")),integrations.FinalPermitLimit("a"*64,False)])
def test_final_guard_wrong_refuses(fixture,scope,wrong):
    store,_=fixture
    result=execute(store,scope,callback=lambda _:True,final_permit_guard=lambda _:wrong)
    assert result["error"]["code"]=="final_permit_denied"
    empty(store,scope)


def test_final_guard_not_called_after_prior_callback_loses_transaction(fixture,scope):
    store,_=fixture
    seen=[]
    def callback(_):
        store.conn.commit()
        store.conn.execute("BEGIN IMMEDIATE")
        return True
    result=execute(store,scope,callback=callback,final_permit_guard=lambda v:seen.append(v))
    assert result["error"]["code"]=="transaction_conflict" and not seen
    empty(store,scope)


def test_final_guard_precommit_expiry_rolls_back(fixture,scope,monkeypatch):
    store,_=fixture
    original=task_service._apply
    real_mono=time.monotonic
    clock=[real_mono()]
    class Clock:
        time=staticmethod(time.time)
        monotonic=staticmethod(lambda:clock[0])
    monkeypatch.setattr(integrations,"time",Clock)
    monkeypatch.setattr(task_service,"time",Clock)
    def apply(*a,**kw):
        result=original(*a,**kw)
        clock[0]+=1
        return result
    monkeypatch.setattr(task_service,"_apply",apply)
    result=execute(store,scope,callback=lambda _:True,
                   final_permit_guard=lambda _:integrations.FinalPermitLimit("a"*64,clock[0]+1))
    assert result["error"]["code"]=="final_permit_denied"
    empty(store,scope)


def _commit_proof():
    from kindex import commit_proof as cp
    return integrations.FinalPermitProof(
        tenant="fixture",request_id="r1",request_version=1,effect_digest="a"*64,source_ref="b"*64,
        attempt_id="a1",fence=1,runner_subject="p1-runner",runner_epoch=1,host_id="mini",host_epoch=1,
        boot_id="boot",key_id="key",key_epoch=1,adapter_sha="c"*64,project_digest="d"*64,
        store_digest="e"*64,store_incarnation="store1",account_digest="f"*64,
        args_digest=cp.digest(args()),clock_epoch="clock",clock_uncertainty_ms=1,guard_proof_digest="1"*64)


def _bound_execute(store,scope,proof=None,**kw):
    return execute(store,{**scope,"include_global":False},callback=lambda _:True,
                   final_permit_guard=lambda _:integrations.FinalPermitLimit("2"*64,time.monotonic()+5,
                                                                                proof=proof or _commit_proof()),
                   require_commit_proof=True,**kw)


def test_bound_commit_exact_read_only_projection_and_replay(fixture,scope):
    store,signet=fixture
    scoped={**scope,"include_global":False}
    result=_bound_execute(store,scope)
    assert result["ok"] and result["commit_proof_state"]=="committed",result
    calls=len(signet.calls)
    total=store.conn.total_changes
    proof=task_service.lookup_committed_proof(store,"create",args(),scoped)
    assert proof["state"]=="committed",proof
    assert proof["binding"]["proof"]["attempt_id"]=="a1"
    assert proof["binding"]["permit_digest"]=="2"*64
    assert proof["marker_task_id"]==result["task"]["id"]
    assert len(signet.calls)==calls and store.conn.total_changes==total
    assert task_service.lookup_committed_proof(store,"create",args(),scoped,expected_binding_digest=proof["binding_digest"])==proof
    with pytest.raises(task_service.TaskServiceError):
        task_service.lookup_committed_proof(store,"create",args(),scoped,expected_binding_digest="3"*64)
    replay=_bound_execute(store,scope)
    assert replay["replayed"] and replay["commit_proof_state"] == "replay_unverified"
    assert task_service.lookup_committed_proof(store,"create",args(),scoped)==proof


def test_bound_commit_observation_missing_is_unknown(fixture,scope,monkeypatch):
    store,_=fixture
    monkeypatch.setattr(task_service,"_observe_commit",lambda *a:"outcome_unknown")
    result=_bound_execute(store,scope)
    assert result["ok"] and result["commit_proof_state"]=="outcome_unknown"
    proof=task_service.lookup_committed_proof(store,"create",args(),{**scope,"include_global":False})
    assert proof["state"]=="outcome_unknown" and proof["observation"] is None
    assert _bound_execute(store,scope)["replayed"]
    assert task_service.lookup_committed_proof(store,"create",args(),{**scope,"include_global":False})==proof


def test_bound_commit_mismatch_refuses(fixture,scope):
    from dataclasses import replace
    store,_=fixture
    result=_bound_execute(store,scope,replace(_commit_proof(),args_digest="3"*64))
    assert result["error"]["code"]=="invalid_admission"
    empty(store,scope)


def test_bound_legacy_read_is_historical(fixture,scope):
    store,_=fixture
    scoped={**scope,"include_global":False}
    assert execute(store,scoped,callback=lambda _:True)["ok"]
    assert task_service.lookup_committed_proof(store,"create",args(),scoped)=={"state":"legacy","operation_id":"p1-marker"}
    assert _bound_execute(store,scope)["replayed"]


def test_bound_postcommit_delay_preserves_real_marker_unknown(fixture,scope,monkeypatch):
    store,_=fixture
    wall=time.time()
    mono=time.monotonic()
    class Clock:
        time=staticmethod(lambda:wall)
        monotonic=staticmethod(lambda:mono)
    monkeypatch.setattr(task_service,"time",Clock)
    monkeypatch.setattr(integrations,"time",Clock)
    transaction=tasks.transaction
    @contextmanager
    def delayed(target):
        nonlocal mono
        own = not target.conn.in_transaction
        with transaction(target):
            yield
        if own:
            mono += 5
    monkeypatch.setattr(tasks,"transaction",delayed)
    result=execute(store,{**scope,"include_global":False},callback=lambda _:True,
                   final_permit_guard=lambda _:integrations.FinalPermitLimit("2"*64,mono+5,proof=_commit_proof()),
                   require_commit_proof=True)
    assert result["ok"] and result["commit_proof_state"]=="outcome_unknown"
    proof=task_service.lookup_committed_proof(store,"create",args(),{**scope,"include_global":False})
    assert proof["state"]=="outcome_unknown" and proof["observation"] is not None
    assert len(tasks.list_tasks(store,status="all",limit=None))==1


def test_bound_flush_delay_does_not_shift_commit_return(fixture,scope,monkeypatch):
    store,_=fixture
    wall=time.time()
    mono=time.monotonic()
    class Clock:
        time=staticmethod(lambda:wall)
        monotonic=staticmethod(lambda:mono)
    monkeypatch.setattr(task_service,"time",Clock)
    monkeypatch.setattr(integrations,"time",Clock)
    def flush(*_):
        nonlocal mono
        mono += 100
        return 1
    monkeypatch.setattr(integrations,"_flush",flush)
    result=execute(store,{**scope,"include_global":False},callback=lambda _:True,
                   final_permit_guard=lambda _:integrations.FinalPermitLimit("2"*64,mono+5,proof=_commit_proof()),
                   require_commit_proof=True)
    assert result["ok"] and result["commit_proof_state"]=="committed"
    proof=task_service.lookup_committed_proof(store,"create",args(),{**scope,"include_global":False})
    assert proof["state"]=="committed" and proof["observation"]["monotonic_ns"]<proof["binding"]["expires_monotonic_ns"]


def test_bound_historical_survives_marker_edit_and_exact_permit_tuple(fixture,scope):
    store,_=fixture
    scoped={**scope,"include_global":False}
    result=_bound_execute(store,scope)
    assert result["binding_digest"]
    reader=lambda **kw:task_service.lookup_committed_proof(store,"create",args(),scoped,**kw)
    expected={"expected_permit_digest":"2"*64,"expected_attempt_id":"a1","expected_fence":1}
    assert reader(**expected)["marker_state"]=="present"
    store.conn.execute("UPDATE nodes SET title=? WHERE id=?",("changed marker",result["task"]["id"]))
    store.conn.commit()
    proof=reader(**expected)
    assert proof["state"]=="committed" and proof["marker_state"]=="changed"
    with pytest.raises(task_service.TaskServiceError):
        reader(**{**expected,"expected_fence":2})
    store.conn.execute("BEGIN")
    with pytest.raises(task_service.TaskServiceError) as error:
        reader(**expected)
    assert error.value.code=="transaction_conflict"
    store.conn.rollback()


def test_bound_wall_regression_uses_monotonic_anchor(fixture,scope,monkeypatch):
    store,signet=fixture
    wall=float(signet.expires)-2
    mono=time.monotonic()
    class Clock:
        time=staticmethod(lambda:wall)
        monotonic=staticmethod(lambda:mono)
    monkeypatch.setattr(task_service,"time",Clock)
    monkeypatch.setattr(integrations,"time",Clock)
    original=task_service._apply
    def apply(*a,**kw):
        nonlocal wall,mono
        result=original(*a,**kw)
        wall-=20
        mono+=3
        return result
    monkeypatch.setattr(task_service,"_apply",apply)
    result=execute(store,{**scope,"include_global":False},callback=lambda _:True,
                   final_permit_guard=lambda _:integrations.FinalPermitLimit("2"*64,mono+5,proof=_commit_proof()),
                   require_commit_proof=True)
    assert not result["ok"] and result["error"]["code"]=="authorization_mismatch"
    empty(store,scope)


def test_bound_clock_rollback_during_final_guard_cannot_extend_cap(fixture,scope,monkeypatch):
    store,signet=fixture
    wall=float(signet.expires)-5
    mono=200.0
    class Clock:
        time=staticmethod(lambda:wall)
        monotonic=staticmethod(lambda:mono)
    monkeypatch.setattr(integrations,"time",Clock)
    monkeypatch.setattr(task_service,"time",Clock)
    def guard(_):
        nonlocal wall,mono
        wall-=1
        mono+=6
        return integrations.FinalPermitLimit("2"*64,220.,proof=_commit_proof())
    result=execute(store,{**scope,"include_global":False},callback=lambda _:True,
                   final_permit_guard=guard,require_commit_proof=True)
    assert not result["ok"] and result["error"]["code"]=="authorization_mismatch"
    empty(store,scope)


def test_bound_exact_sanitized_receipt_digest(fixture,scope):
    import json
    from kindex import commit_proof as cp
    store,_=fixture
    assert _bound_execute(store,scope)["ok"]
    scoped={**scope,"include_global":False}
    proof=task_service.lookup_committed_proof(store,"create",args(),scoped)
    row=store.conn.execute("SELECT key,value FROM meta WHERE key LIKE 'task.outcome.%'").fetchone()
    data=json.loads(row["value"])
    assert proof["binding"]["persisted_receipt_digest"]==cp.digest(data["authorization_receipt"])
    data["authorization_receipt"]["evidence"]="different"
    store.conn.execute("UPDATE meta SET value=? WHERE key=?",(json.dumps(data),row["key"]))
    store.conn.commit()
    with pytest.raises(task_service.TaskServiceError) as error:
        task_service.lookup_committed_proof(store,"create",args(),scoped)
    assert error.value.code=="authorization_mismatch"


def test_bound_clock_pairing_interval_is_conservative():
    from kindex import commit_proof as cp
    class Clock:
        def __init__(self, end):
            self.mono=200.
            self.end=end
        def monotonic(self):
            return self.mono
        def time(self):
            self.mono=self.end
            return 100.
    assert cp.sample(Clock(200.),0)=={"wall_upper_ms":100000,"monotonic_ns":200000000000}
    assert cp.sample(Clock(206.),0)=={"wall_upper_ms":106000,"monotonic_ns":206000000000}
    with pytest.raises(ValueError):
        cp.sample(Clock(199.),0)


@pytest.mark.parametrize("survivor",["both","outcome","observation"])
def test_bound_missing_operation_surviving_exact_rows_refused(fixture,scope,survivor):
    store,_=fixture
    scoped={**scope,"include_global":False}
    store.conn.execute("SELECT 1")
    assert task_service.lookup_committed_proof(store,"create",args(),scoped) is None
    assert _bound_execute(store,scope)["ok"]
    store.conn.execute("DELETE FROM meta WHERE key LIKE 'task.operation.%'")
    if survivor=="outcome":
        store.conn.execute("DELETE FROM meta WHERE key LIKE 'task.proof-observation.%'")
    elif survivor=="observation":
        store.conn.execute("DELETE FROM meta WHERE key LIKE 'task.outcome.%'")
    store.conn.commit()
    with pytest.raises(task_service.TaskServiceError) as error:
        task_service.lookup_committed_proof(store,"create",args(),scoped)
    assert error.value.code=="authorization_mismatch"


def test_bound_unopened_store_cannot_initialize_proof(tmp_path):
    from kindex.config import Config
    from kindex.store import Store
    store=Store(Config(data_dir=str(tmp_path),user="fixture"),manage_project_storage=False)
    scoped={"project_path":str(tmp_path),"session_id":"fixture","agent":"fixture","include_global":False}
    assert not store.db_path.exists()
    try:
        with pytest.raises(task_service.TaskServiceError) as error:
            task_service.lookup_committed_proof(store,"create",args(),scoped)
        assert error.value.code=="invalid_admission"
        assert not store.db_path.exists()
        store.conn.execute("SELECT 1")
        assert task_service.lookup_committed_proof(store,"create",args(),scoped) is None
        store.close()
        with pytest.raises(task_service.TaskServiceError):
            task_service.lookup_committed_proof(store,"create",args(),scoped)
    finally:
        store.close()
