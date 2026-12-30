"""Audit selection and packing stay deterministic across read-only reopens."""

import json
import random
from contextlib import closing

import pytest

from kindex.practical_memory import audit
from practical_memory.contract_assertions import canonical, digest
from practical_memory.native_fixture import make_store


@pytest.mark.parametrize("seed", range(10))
def test_audit_checkpoint_order(tmp_path, seed):
    rng = random.Random(seed)
    scopes = {}
    with closing(make_store(tmp_path)) as store:
        for project in ("east", "west"):
            path = str(tmp_path.resolve() / project)
            session = store.add_node(
                project, node_id=f"session-{project}", node_type="session",
                extra={"project_path": path, "tag": project, "session_status": "active"},
                queue_embedding=False,
            )
            scopes[project] = {
                "graph_id": store.graph_id, "profile": "", "project_path": path,
                "client": "codex", "session_id": session,
            }
            padding = "é" * rng.randint(1, 64)
            for suffix in rng.sample("ab", 2):
                key = project + suffix
                store.add_node(
                    key, f"{key} {padding}", node_id=key, node_type="checkpoint",
                    extra={"project_path": path}, queue_embedding=False,
                )
                store.verify_node(
                    key, verified_by="fixture", prov_method="synthetic-test",
                    verified_at="2026-10-01T00:00:00Z",
                )

    for project, scope in scopes.items():
        ids = [project + "a", project + "b"]
        request = {"scope": scope, "evaluation_time": "2026-10-19T12:00:00Z", "answer": "loop"}
        with closing(make_store(tmp_path, read_only=True)) as reader:
            packet = audit(reader, dict(request, constraint_ids=[], total_max_bytes=16384))
        payload = json.loads(packet["model_text"])
        entries = payload["entries"]
        assert [entry["constraint"]["node_id"] for entry in entries] == ids
        assert len(canonical(entries[0])) == len(canonical(entries[1]))
        commitment = digest("constraints", entries)
        fit = len(canonical(dict(payload, entries=entries[:1])))

        for selection in (ids[::-1], ids, []):
            with closing(make_store(tmp_path, read_only=True)) as reader:
                for budget, count in ((fit - 1, 0), (fit, 1), (fit + 1, 1), (16384, 2)):
                    result = audit(reader, dict(request, constraint_ids=selection,
                                                total_max_bytes=budget))
                    assert result["constraints_sha256"] == commitment
                    expected = canonical(dict(payload, entries=entries[:count]))
                    assert result["model_text"].encode("utf-8") == expected
                    assert result["utf8_bytes"] == len(expected) <= budget
