"""Correction read options must be checked before opening the local graph."""

import random
import sqlite3
from contextlib import closing
from unittest.mock import patch

import pytest

from kindex import correction_references as references
from kindex.practical_memory_host import run_correction_references
from kindex.store import Store
from practical_memory.reference_support import context_shape, explicit_config

AT = "2030-02-01T12:00:00Z"


@pytest.fixture(params=range(10), ids=lambda seed: f"seed-{seed}")
def inventory(request, tmp_path, monkeypatch):
    rng = random.Random(request.param)
    project = str(tmp_path.resolve())
    config = explicit_config(tmp_path, "inventory")
    session = f"session-{request.param}"
    monkeypatch.setenv("KIN_SESSION_ID", session)
    monkeypatch.setenv("KIN_CLIENT", "codex")
    monkeypatch.delenv("CLAUDE_SESSION_ID", raising=False)
    monkeypatch.delenv("CODEX_THREAD_ID", raising=False)
    monkeypatch.setenv("KIN_NO_SCHEDULER_WRITES", "1")

    body = f"Keep {rng.randint(1, 100)} spare filters in bin {rng.randrange(1000)}."
    with closing(Store(config, manage_project_storage=False)) as store:
        for key, kind, content in [(session, "session", ""), ("inventory", "decision", body)]:
            store.add_node(key, content, node_id=key, node_type=kind, domains=[],
                           queue_embedding=False, extra={"project_path": project})
        store.verify_node("inventory", verified_by="fixture", prov_method="invented-input",
                          verified_at="2029-12-01T00:00:00Z")
        context = references.ReadContext(**context_shape(store.graph_id, project, session))

    with closing(Store(config, read_only=True, migrate=False, manage_project_storage=False)) as reader:
        ref = references.capture_reference(reader, "inventory", context=context,
                                           evaluation_time=AT)["reference"]
    return config, project, ref


@pytest.mark.parametrize("operation", ["reference", "expand"])
@pytest.mark.parametrize("mode,incoming_later", [
    ("none", True),
    ("dream", True),
    ("dream", False),
    ("direct", 1),
    ("direct", "false"),
    ("none", False),
    ("direct", True),
])
def test_history_read_options(inventory, operation, mode, incoming_later):
    config, project, ref = inventory
    payload = dict(schema=f"{operation}-request/1", evaluation_time=AT, entry_refs=[ref],
                   query="", mode=mode, optional_limit=0)
    if operation == "reference":
        payload.update(reference_budget_bytes=16384)
    else:
        payload.update(base_budget_bytes=32768, optional_budget_bytes=0, include_history=False)

    def read():
        return run_correction_references(config, operation, payload, project_path=project,
                                         incoming_later=incoming_later)

    with patch.object(Store, "__init__", autospec=True, side_effect=Store.__init__) as construct, \
            patch.object(sqlite3, "connect", wraps=sqlite3.connect) as connect:
        if type(incoming_later) is not bool or (incoming_later and mode != "direct"):
            with pytest.raises(references.ReferenceError) as error:
                read()
            assert error.value.code == "invalid_request"
            assert (construct.call_count, connect.call_count) == (0, 0)
        else:
            result = read()
            assert construct.call_count > 0 and connect.call_count > 0
            field = "priority_refs" if operation == "reference" else "included_refs"
            assert result[field] == [ref]
            if incoming_later:
                assert result["options"]["incoming_later"] is True
