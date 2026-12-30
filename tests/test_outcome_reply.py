"""Exercise raw adapter replies before JSON decoding can discard duplicate keys."""

import json
from unittest.mock import Mock

import pytest

from kindex import integrations, task_service


@pytest.fixture
def delivery(monkeypatch, tmp_path):
    scope = {"project_path": str(tmp_path)}
    item = {"scope": scope, "operation_id": "op1", "acknowledged": False,
            "authorization_receipt": {}, "result": {"ok": True}}
    store = Mock()
    store.conn.execute.return_value = [{"key": "task.outcome.op1", "value": json.dumps(item)}]
    store.get_meta.return_value = None
    monkeypatch.setattr(integrations, "project_scope", lambda scope: scope)
    monkeypatch.setattr(integrations, "open_project_store", lambda scope: store)
    monkeypatch.delenv("KIN_SIGNET_EXECUTABLE", raising=False)
    monkeypatch.setattr(integrations.shutil, "which", lambda name: name)
    run = Mock()
    monkeypatch.setattr(integrations.subprocess, "run", run)
    ack = Mock(return_value=True)
    monkeypatch.setattr(task_service, "acknowledge_outcome", ack)

    def reconcile(*statuses):
        envelope = json.dumps({"protocol_version": 1, "owner": "signet-eval",
                               "operation_id": "op1",
                               "outcome_digest": integrations._digest(item["result"])})
        fields = "".join(',"status":' + json.dumps(status) for status in statuses)
        run.return_value = Mock(returncode=0, stdout=envelope[:-1] + fields + "}")
        return integrations.reconcile_outcomes(scope)

    return reconcile, ack, store, scope


@pytest.mark.parametrize("statuses", [("failed", "recorded"), ("recorded", "failed")])
def test_conflicting_status_stays_pending_until_retry(delivery, statuses):
    reconcile, ack, store, scope = delivery
    report = reconcile(*statuses)
    ack.assert_not_called()
    assert report["delivered"] == 0
    assert report["pending"] == 1
    assert report["complete"] is False
    assert report["ok"] is False
    assert report["errors"] == [{"code": "audit_delivery_failed", "operation_id": "op1"}]

    retry = reconcile("recorded")
    ack.assert_called_once_with(store, scope, "op1")
    assert retry["complete"] and retry["delivered"] == 1 and retry["pending"] == 0


def test_recorded_reply_succeeds_on_first_attempt(delivery):
    reconcile, ack, store, scope = delivery
    report = reconcile("recorded")
    ack.assert_called_once_with(store, scope, "op1")
    assert report["ok"] and report["complete"]
    assert report["delivered"] == 1 and report["pending"] == 0
    assert report["errors"] == []


@pytest.mark.parametrize(("command", "reply"), [
    ("record-result", '{"status":"recorded","status":"recorded"}'),
    ("record-result", '{"status":"recorded","details":{"status":1,"status":2}}'),
    ("describe", '{"status":"failed","status":"recorded"}'),
])
def test_only_conflicting_delivery_statuses_are_rejected(monkeypatch, command, reply):
    monkeypatch.delenv("KIN_SIGNET_EXECUTABLE", raising=False)
    monkeypatch.setattr(integrations.shutil, "which", lambda name: name)
    result = Mock(returncode=0, stdout=reply)
    monkeypatch.setattr(integrations.subprocess, "run", Mock(return_value=result))
    assert integrations._signet(command, {})["status"] == "recorded"


def test_recorded_reply_preserves_decoder_depth(monkeypatch):
    monkeypatch.delenv("KIN_SIGNET_EXECUTABLE", raising=False)
    monkeypatch.setattr(integrations.shutil, "which", lambda name: name)
    result = Mock(returncode=0)
    monkeypatch.setattr(integrations.subprocess, "run", Mock(return_value=result))
    envelope = json.dumps({"protocol_version": 1, "owner": "signet-eval",
                           "operation_id": "op1", "outcome_digest": integrations._digest({"ok": True}),
                           "status": "recorded"})

    # Python versions and call stacks have different JSON nesting limits.
    def reply(depth):
        return envelope[:-1] + ',"details":' + '{"x":' * depth + '0' + '}' * (depth + 1)

    low, high = 0, 10000
    while low < high:
        depth = (low + high + 1) // 2
        result.stdout = reply(depth)
        try:
            integrations._signet("describe", {})
        except RecursionError:
            high = depth - 1
        else:
            low = depth

    result.stdout = reply(low)
    assert integrations._signet("record-result", {})["status"] == "recorded"
