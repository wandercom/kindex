"""Independent synthetic admission acceptance; stub only Signet wire protocol."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import FrozenInstanceError, fields
import hashlib
import json
import subprocess
import threading
import time

import pytest

from kindex import integrations, tasks
from kindex.config import Config
from kindex.store import Store
from kindex.task_service import lookup_completed, pending_outcomes


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


class Policy:
    def __init__(self, scope):
        self.scope = scope
        self.now = int(time.time())
        self.original_time = self.now
        self.revision = "policy-fixture-1"
        self.adapter = "adapter-fixture-1"
        self.decision = "allow"
        self.describe_edit = {}
        self.receipt_edit = {}
        self.omit = set()
        self.calls = []
        self.receipts = []
        self.available = True
        self.first_barrier = None
        self.seen_threads = set()
        self.guard = threading.Lock()

    def __call__(self, command, payload, **_kwargs):
        with self.guard:
            self.calls.append((command, deepcopy(payload)))
        if not self.available:
            raise RuntimeError("fixture policy unavailable")
        if command == "describe":
            return {"protocol_version": 1, "owner": "signet-eval", "active": True,
                    "scope": self.scope.copy(), "policy_revision": self.revision,
                    "adapter_revision": self.adapter, "valid_until": self.now + 30,
                    "capabilities": {"task_enforcement": {"ready": True,
                        "protocol_version": 1, "targets": ["create", "get", "list", "update"]}},
                    **self.describe_edit}
        if command == "adjudicate":
            scoped = {k: payload[k] for k in ("project_path", "session_id", "agent")}
            receipt = {"protocol_version": 1, "owner": "signet-eval",
                       "operation_id": payload["operation_id"], "scope": scoped,
                       "scope_digest": digest(scoped), "input_digest": digest(payload["input"]),
                       "source_input_digest": digest(payload["source_input"]),
                       "policy_revision": self.revision, "adapter_revision": self.adapter,
                       "source_tool": payload["source_tool"], "target_tool": payload["target_tool"],
                       "evidence": "authorized_intent", "authorized_at": self.original_time,
                       "expires_at": self.original_time + 30, **self.receipt_edit}
            for key in self.omit:
                receipt.pop(key, None)
            who = threading.get_ident()
            with self.guard:
                self.receipts.append(deepcopy(receipt))
                first = who not in self.seen_threads
                self.seen_threads.add(who)
            if first and self.first_barrier:
                self.first_barrier.wait(timeout=4)
            return {"protocol_version": 1, "owner": "signet-eval",
                    "decision": self.decision, "policy_revision": self.revision,
                    "receipt": receipt}
        if command == "record-result":
            return {"protocol_version": 1, "owner": "signet-eval", "status": "recorded",
                    "operation_id": payload["operation_id"], "outcome_digest": digest(payload["task_receipt"])}
        raise AssertionError(command)


@pytest.fixture
def env(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / "config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(home / "data"))
    root = tmp_path / "repo"
    root.mkdir()
    subprocess.run(["git", "init", "-q", str(root)], check=True, capture_output=True)
    scope = {"project_path": str(root.resolve()), "session_id": "fixture-session", "agent": "fixture-agent"}
    policy = Policy(scope)
    monkeypatch.setattr(integrations, "_signet", policy)
    monkeypatch.setattr(integrations.time, "time", lambda: policy.now)
    store = Store(Config(data_dir=str(tmp_path / "store")))
    try:
        store.conn
        yield store, scope, policy
    finally:
        store.close()


def args(name="marker"):
    return {"operation_id": "fixture-op-" + name, "title": "Fixture marker",
            "namespace": "fixture-admission", "external_id": "fixture-ext-" + name}


def invoke(env, *, operation="create", item=None, scope=None, **kwargs):
    store, actual_scope, _ = env
    return integrations.execute_task(store, operation, args() if item is None else item,
                                     actual_scope if scope is None else scope, **kwargs)


def opt(env, callback=None, **kwargs):
    params = {"expected_owner": "signet-eval", "expected_policy_revision": "policy-fixture-1",
              "pre_effect_admission": callback}
    params.update(kwargs)
    return invoke(env, **params)


def refused(call, codes):
    try:
        result = call()
    except integrations.IntegrationError as e:
        assert e.code in codes
        return str(e)
    assert result["ok"] is False, result
    assert result["error"]["code"] in codes, result
    return result["error"]["message"]


def empty(env):
    store, scope, policy = env
    assert tasks.list_tasks(store, status="all", limit=None) == []
    assert lookup_completed(store, "create", args(), scope) is None
    assert pending_outcomes(store, scope) == []
    assert not [x for x in policy.calls if x[0] == "record-result"]


def test_legacy_without_opt_in_retains_current_behavior(env):
    policy = env[2]
    policy.omit = {"adapter_revision", "source_input_digest", "authorized_at", "evidence"}
    first = invoke(env, expected_owner="signet-eval")
    assert first["ok"], first
    assert sum(c[0] == "adjudicate" for c in policy.calls) == 1
    policy.available = False
    repeat = invoke(env, expected_owner="signet-eval")
    assert repeat["ok"] and repeat["replayed"]
    assert repeat["task"]["id"] == first["task"]["id"]


def test_verified_context_frozen_before_one_effect_and_replay_no_callback(env):
    store, scope, policy = env
    observed = []
    source = {"subject": "fixture source distinct from target args"}
    def admission(ctx):
        assert store.conn.in_transaction
        assert tasks.list_tasks(store, status="all", limit=None) == []
        assert lookup_completed(store, "create", args(), scope) is None
        assert pending_outcomes(store, scope) == []
        assert len(policy.receipts) >= 2  # initial plus target-lock verification
        assert {f.name for f in fields(ctx)} == {"protocol_version", "owner", "operation", "operation_id",
                "source_tool", "target_tool", "policy_revision", "adapter_revision", "scope_digest",
                "input_digest", "source_input_digest", "receipt_digest", "authorized_at", "expires_at"}
        assert ctx.protocol_version == 1 and ctx.owner == "signet-eval" and ctx.operation == "create"
        assert ctx.operation_id == args()["operation_id"] and ctx.source_tool == "fixture.source"
        assert ctx.target_tool == "kindex.task.create" and ctx.policy_revision == policy.revision
        assert ctx.adapter_revision == policy.adapter and ctx.scope_digest == digest(scope)
        assert ctx.input_digest == policy.receipts[0]["input_digest"]
        assert ctx.source_input_digest == digest(source)
        assert ctx.receipt_digest == digest(policy.receipts[0])
        assert ctx.authorized_at == policy.original_time and ctx.expires_at == policy.original_time + 30
        with pytest.raises((FrozenInstanceError, AttributeError, TypeError)):
            ctx.operation_id = "other"
        assert not hasattr(ctx, "__dict__")
        assert str(scope["project_path"]) not in repr(ctx)
        observed.append(ctx)
        return True
    result = opt(env, admission, source_tool="fixture.source", source_input=source)
    assert result["ok"], result
    assert len(observed) == 1 and len(policy.receipts) >= 3
    adjudications = [p for c,p in policy.calls if c == "adjudicate"]
    assert all(a == adjudications[0] for a in adjudications)
    assert len(tasks.list_tasks(store, status="all", limit=None)) == 1
    readback = lookup_completed(store, "create", args(), scope)
    assert readback and readback["task"]["id"] == result["task"]["id"]
    policy.available = False
    replay = opt(env, lambda _: pytest.fail("committed replay must not re-admit"),source_tool="fixture.source",source_input=source)
    assert replay["ok"] and replay["replayed"] and replay["task"]["id"] == result["task"]["id"]
    assert len(observed) == 1


@pytest.mark.parametrize("options", [
    {"expected_owner": None}, {"expected_owner":"kindex"}, {"expected_policy_revision": ""},
    {"expected_policy_revision": 42}, {"expected_policy_revision":"x"*300},
    {"expected_policy_revision": None}, {"pre_effect_admission": True},
    {"operation":"list"}, {"item":{"title":"no operation ID"}},
    {"scope":{"authorization_receipt":{"operation_id":"fixture-op-marker"}}},
])
def test_bad_opt_in_fails_before_policy_or_effect(env, options):
    if "scope" in options:
        options = {**options, "scope": {**env[1], **options["scope"]}}
    refused(lambda: opt(env, lambda _:pytest.fail("invalid opt-in admitted"), **options), {"invalid_admission"})
    empty(env)
    assert not env[2].calls


def test_initial_wrong_policy_revision_never_adjudicates(env):
    refused(lambda: opt(env, lambda _:pytest.fail("wrong revision admitted"), expected_policy_revision="old"),
            {"policy_revision_changed"})
    empty(env)
    assert not [x for x in env[2].calls if x[0] == "adjudicate"]


@pytest.mark.parametrize("decision", ["ask", "deny", "gate", "ensure", "unsupported", "unknown"])
def test_nonalow_cannot_be_promoted_by_callback(env, decision):
    env[2].decision = decision
    refused(lambda: opt(env, lambda _:pytest.fail("policy refusal admitted")), {"policy_denied"})
    empty(env)


@pytest.mark.parametrize("field,value", [
    ("target_tool","kindex.task.update"), ("source_tool","other"), ("operation_id","different"),
    ("scope_digest","a"*64), ("input_digest","b"*64), ("source_input_digest","c"*64),
    ("adapter_revision","other-adapter"), ("evidence","not-authorized"), ("policy_revision","other"),
    ("authorized_at",True), ("expires_at",True),
])
def test_receipt_mismatch_never_admits(env, field, value):
    env[2].receipt_edit[field] = value
    refused(lambda: opt(env, lambda _:pytest.fail("invalid receipt admitted")),
            {"authorization_mismatch","invalid_protocol","policy_revision_changed"})
    empty(env)


@pytest.mark.parametrize("field", ["source_input_digest","adapter_revision","evidence","authorized_at"])
def test_required_receipt_binding_cannot_be_missing(env, field):
    env[2].omit.add(field)
    refused(lambda: opt(env, lambda _:pytest.fail("missing binding admitted")), {"authorization_mismatch","invalid_protocol"})
    empty(env)


@pytest.mark.parametrize("how", ["expiry_equal","ttl_overlong","future_authorized","describe_expiry_equal"])
def test_exclusive_validity_and_ttl(env, how):
    p = env[2]
    if how == "expiry_equal": p.receipt_edit["expires_at"] = p.now
    elif how == "ttl_overlong": p.receipt_edit["expires_at"] = p.now+31
    elif how == "future_authorized": p.receipt_edit["authorized_at"] = p.now+1
    else: p.describe_edit["valid_until"] = p.now
    refused(lambda: opt(env, lambda _:pytest.fail("expired or invalid period admitted")),
            {"authorization_mismatch","invalid_protocol","policy_revision_changed"})
    empty(env)


@pytest.mark.parametrize("value", [False,None,1,"yes",{},[]])
def test_callback_literal_true_only(env,value):
    seen = []
    def deny(ctx):
        seen.append(ctx)
        return value
    refused(lambda: opt(env,deny), {"pre_effect_denied"})
    assert len(seen)==1
    empty(env)


def test_callback_exception_redaction_and_retry(env):
    def bad(_): raise RuntimeError("private-fixture-error-details")
    msg = refused(lambda: opt(env,bad), {"pre_effect_denied"})
    assert "private-fixture-error-details" not in msg
    empty(env)
    result = opt(env,lambda _: True)
    assert result["ok"], result
    assert len(tasks.list_tasks(env[0],status="all",limit=None)) == 1


@pytest.mark.parametrize("change", ["revision","adapter","expiry","decision","receipt"])
def test_change_during_callback_prevents_effect(env,change):
    p = env[2]
    seen=[]
    def drift(ctx):
        seen.append(ctx)
        if change=="revision": p.revision="later"
        elif change=="adapter": p.adapter="adapter-later"
        elif change=="expiry": p.now=ctx.expires_at
        elif change=="decision": p.decision="deny"
        else: p.receipt_edit["expires_at"]=p.original_time+29
        return True
    refused(lambda: opt(env,drift), {"policy_revision_changed","authorization_mismatch","policy_denied"})
    assert len(seen)==1
    empty(env)


def test_concurrent_exact_replay_only_one_admission_and_effect(env):
    store,scope,p=env
    p.first_barrier=threading.Barrier(2)
    attempts=[]
    def run():
        local=Store(store.config)
        try:
            def callback(ctx):
                assert local.conn.in_transaction
                attempts.append(ctx.operation_id)
                return True
            return opt((local,scope,p),callback)
        finally: local.close()
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(run),pool.submit(run)]
        results=[f.result(timeout=8) for f in futures]
    assert all(r["ok"] for r in results),results
    assert sorted(r["replayed"] for r in results)==[False,True]
    assert results[0]["task"]["id"]==results[1]["task"]["id"]
    assert attempts==[args()["operation_id"]]
    assert len(tasks.list_tasks(store,status="all",limit=None))==1


@pytest.mark.parametrize("stage", [1,2,3], ids=["initial","pre-callback","post-callback"])
@pytest.mark.parametrize("offset", [4,5,6], ids=["current","expiry-equality","after-expiry"])
def test_describe_validity_paired_with_completed_adjudication(env,monkeypatch,stage,offset):
    """A later fresh describe must not rescue a stale declaration already paired with ALLOW."""
    _,_,p=env
    seen=[]
    calls=Counter()
    chosen_valid_until=p.original_time+5
    def wire(command,payload,**kwargs):
        calls[command]+=1
        reply=p(command,payload,**kwargs)
        if command=="describe" and calls[command]==stage:
            reply["valid_until"]=chosen_valid_until
        if command=="adjudicate" and calls[command]==stage:
            # Model a blocking provider response over the declaration's validity
            # edge while independently verified intent receipt is still current.
            p.now=p.original_time+offset
            assert p.now<reply["receipt"]["expires_at"]
        return reply
    monkeypatch.setattr(integrations,"_signet",wire)
    def permit(ctx):
        seen.append(ctx)
        return True
    if offset==4:
        result=opt(env,permit)
        assert result["ok"],result
        assert len(seen)==1 and len(tasks.list_tasks(env[0],status="all",limit=None))==1
    else:
        refused(lambda:opt(env,permit),{"invalid_protocol","authorization_mismatch","policy_revision_changed","policy_denied"})
        assert len(seen)==(1 if stage==3 else 0)
        empty(env)


def stale_fixture_node(store):
    node=store.add_node("Fixture unrelated concept",queue_embedding=False)
    store.conn.execute("UPDATE nodes SET last_accessed=? WHERE id=?",("2000-01-01T00:00:00Z",node))
    store.conn.commit()
    return node


def test_readonly_peek_preserves_original_admission_transaction(env):
    store=env[0]
    node=stale_fixture_node(store)
    seen=[]
    def callback(_):
        assert store.conn.in_transaction
        assert store.peek_node(node)["id"]==node
        assert store.conn.in_transaction
        seen.append(node)
        return True
    result=opt(env,callback)
    assert result["ok"],result
    assert seen==[node] and len(tasks.list_tasks(store,status="all",limit=None))==1


def test_get_node_access_write_releases_transaction_and_refuses_marker(env):
    store=env[0]
    node=stale_fixture_node(store)
    def callback(_):
        assert store.conn.in_transaction
        assert store.get_node(node)["id"]==node
        return True
    refused(lambda:opt(env,callback),{"transaction_conflict"})
    # The callback's own incidental access touch is not the requested marker.
    # No new marker, durable operation receipt, outcome or provider result is acceptable.
    empty(env)
    assert store.peek_node(node)["id"]==node


@pytest.mark.parametrize("change",["commit","rollback","commit-replace","rollback-replace","commit-then-raise"])
def test_admission_requires_same_continuously_owned_transaction(env,change):
    store=env[0]
    seen=[]
    def callback(_):
        assert store.conn.in_transaction
        seen.append(change)
        if change.startswith("commit"):store.conn.commit()
        else:store.conn.rollback()
        if change.endswith("replace"):
            store.conn.execute("BEGIN IMMEDIATE")
            assert store.conn.in_transaction
        if change.endswith("raise"):raise RuntimeError("private-fixture-callback-detail")
        return True
    result=refused(lambda:opt(env,callback),{"transaction_conflict"})
    assert seen==[change] and "private-fixture-callback-detail" not in result
    empty(env)


def test_get_node_transaction_loss_cannot_duplicate_competing_same_operation(env):
    store,scope,p=env
    node=stale_fixture_node(store)
    item={k:v for k,v in args().items() if k!='external_id'}
    first_left=threading.Event()
    second_done=threading.Event()
    def first():
        local=Store(store.config)
        try:
            def touches(_):
                assert local.conn.in_transaction
                try:assert local.get_node(node)["id"]==node
                finally:first_left.set()
                if not local.conn.in_transaction:assert second_done.wait(5)
                return True
            return opt((local,scope,p),touches,item=item)
        finally:local.close()
    def second():
        assert first_left.wait(5)
        local=Store(store.config)
        try:return opt((local,scope,p),lambda _:True,item=item)
        finally:
            local.close()
            second_done.set()
    with ThreadPoolExecutor(max_workers=2) as pool:
        a=pool.submit(first)
        b=pool.submit(second)
        first_result=a.result(timeout=8)
        second_result=b.result(timeout=8)
    assert len(tasks.list_tasks(store,status="all",limit=None))==1, (first_result,second_result)
    assert first_result["ok"] is False and first_result["error"]["code"]=="transaction_conflict",first_result
    assert second_result["ok"] and not second_result["replayed"],second_result
    all_tasks=tasks.list_tasks(store,status="all",limit=None)
    assert len(all_tasks)==1,all_tasks
    replay=lookup_completed(store,"create",item,scope)
    assert replay and replay["task"]["id"]==second_result["task"]["id"]
