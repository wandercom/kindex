"""RFC3339 offset boundaries for correction reads through the local host."""

import random
from contextlib import closing

import pytest

from kindex import correction_references as references
from kindex.practical_memory_host import run_correction_references
from kindex.store import Store
from practical_memory.reference_support import context_shape, explicit_config, span

VALID = "2030-02-01T13:00:00+00:59"
INVALID = "2030-02-01T13:00:00+00:60"


@pytest.fixture(params=range(10), ids=lambda seed: f"seed-{seed}")
def binding(request, tmp_path, monkeypatch):
    rng = random.Random(request.param)
    project = str(tmp_path.resolve())
    config = explicit_config(tmp_path, "offsets")
    monkeypatch.setenv("KIN_SESSION_ID", "session")
    monkeypatch.setenv("KIN_CLIENT", "codex")
    monkeypatch.delenv("CLAUDE_SESSION_ID", raising=False)
    monkeypatch.delenv("CODEX_THREAD_ID", raising=False)
    monkeypatch.setenv("KIN_NO_SCHEDULER_WRITES", "1")
    bodies = {
        "decision": "Use blue labels.",
        "revision": "Use green labels.",
        "final": "Use gold labels. See draft for background.",
        "draft": "This draft replaces decision with red labels.",
    }
    with closing(Store(config, manage_project_storage=False)) as store:
        for key, body in {"session": "", **bodies}.items():
            store.add_node(key, body, node_id=key, domains=[], queue_embedding=False,
                           node_type="session" if key == "session" else "decision",
                           extra={"project_path": project})
            if key in bodies:
                store.verify_node(key, verified_by="fixture", prov_method="invented-input",
                                  verified_at="2029-12-01T00:00:00Z")
        context = references.ReadContext(**context_shape(store.graph_id, project, "session"))

    with closing(Store(config, read_only=True, migrate=False, manage_project_storage=False)) as reader:
        refs = {
            key: references.capture_reference(reader, key, context=context,
                                              evaluation_time=VALID)["reference"]
            for key in bodies
        }

    def call(operation, payload):
        return run_correction_references(config, operation, payload, project_path=project,
                                         recorded_at="2030-01-01T00:00:00Z")

    def read(operation, at):
        payload = dict(evaluation_time=at, entry_refs=[refs["decision"]], query="",
                       mode="none", optional_limit=0)
        if operation == "reference":
            payload.update(schema="reference-request/1", reference_budget_bytes=16384)
        else:
            payload.update(schema="expand-request/1", base_budget_bytes=32768,
                           optional_budget_bytes=0, include_history=False)
        return call(operation, payload)

    edges = [("revision", "decision"), ("final", "revision")]
    rng.shuffle(edges)
    declared = {}
    for source, target in edges:
        assertion = {
            "schema": "correction-assertion/1", "subject_key": "labels", "claim_key": "color",
            "from_ref": refs[source], "to_ref": refs[target], "effect": "replace",
            "condition": "unconditional", "effective_from": None, "effective_until": None,
            "from_spans": [span(bodies[source])], "to_spans": [span(bodies[target])],
        }
        receipt = call("correction_add", assertion)
        declared[receipt["id"]] = assertion
        if len(declared) == 1:
            operation = rng.choice(["reference", "expand"])
            result = read(operation, VALID)
            field = "assertions" if operation == "reference" else "assertion_receipts"
            expected = [receipt["id"]] if target == "decision" else []
            assert [row["assertion_id"] for row in result[field]] == expected
    return read, declared, refs


def test_last_valid_offset_preserves_declared_chain(binding):
    read, declared, refs = binding
    resolved = read("reference", VALID)
    expanded = read("expand", VALID)
    assert resolved["evaluation_time"] == expanded["evaluation_time"] == VALID
    assert sorted(row["assertion_id"] for row in resolved["assertions"]) == sorted(declared)
    receipts = expanded["assertion_receipts"]
    assert len(receipts) == len(declared)
    assert {row["assertion_id"]: row["assertion"] for row in receipts} == declared
    assert resolved["priority_refs"][0] == refs["final"]
    assert sorted(ref["node_id"] for ref in resolved["priority_refs"]) == [
        "decision", "final", "revision",
    ]
    assert refs["draft"] not in resolved["priority_refs"]
    assert expanded["included_refs"] == [refs["final"]]


@pytest.mark.parametrize("operation", ["reference", "expand"])
def test_reject_offset_minute_sixty(binding, operation):
    read, _, _ = binding
    with pytest.raises(references.ReferenceError) as error:
        read(operation, INVALID)
    assert error.value.code == "invalid_request"
