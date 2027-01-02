"""A provider marker can supply a missing client, but cannot repair a bad one."""

import hashlib
import json
import os
import random
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import pytest

from kindex import correction_references as references
from kindex.config import Config
from kindex.store import Store


AT = "2030-04-01T08:00:00.000001Z"
VERIFIED = "2030-03-01T08:00:00Z"
TITLE = "Greenhouse watering schedule"
MATCHING = ("codex", " CoDeX ")
INVALID = ("unknown-garden-client", "claude", " ", "", "\t\n", "\u2003", "codex\u200b")


def _contexts(graph, project, session, actor):
    scope = dict(graph_id=graph, profile="", session_id=session, current_project=project,
                 partitions=[dict(partition_id="current", kind="repo", project_path=project,
                                  kinbase=None)])
    policy = dict(policy_id="plant-policy", allowed_actor_ids=[actor])
    raw = json.dumps(scope | policy, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    policy["policy_sha256"] = hashlib.sha256(raw.encode()).hexdigest()
    reader = references.ReadContext(**scope, client="codex", correction_policy=policy)
    writer = references.WriteContext(**reader.to_dict(), actor_id=actor, recorded_at=AT,
                                     explicit_action=True)
    return reader, writer


def _replacement(new, old, refs, bodies):
    def spans(key):
        body = bodies[key]
        return [dict(start_byte=0, end_byte=len(body.encode()), literal=body)]

    return dict(schema="correction-assertion/1", subject_key="basil", claim_key="water",
                from_ref=refs[new], to_ref=refs[old], from_spans=spans(new), to_spans=spans(old),
                effect="replace", condition="unconditional", effective_from=None, effective_until=None)


def _requests(context, first):
    exact = dict(evaluation_time=AT, entry_refs=[first], query="", mode="none", optional_limit=0)
    scope = dict(graph_id=context.graph_id, profile="", project_path=context.current_project,
                 session_id=context.session_id, client="codex")
    return {
        "expand": dict(**exact, schema="expand-request/1", base_budget_bytes=65536,
                       optional_budget_bytes=0, include_history=True),
        "reference": dict(**exact, schema="reference-request/1", reference_budget_bytes=16384),
        "organize": dict(scope=scope, evaluation_time=AT, query="basil", top_k=10,
                         protected_node_ids=[], total_max_bytes=16384, order="native"),
    }


@pytest.fixture
def garden(seed, tmp_path):
    project = str(tmp_path.resolve())
    session = f"garden-session-{seed}"
    environment = os.environ.copy()
    for name in ("KIN_CLIENT", "CLAUDE_SESSION_ID", "KIN_LOG_TIMESTAMPS"):
        environment.pop(name, None)
    environment["KIN_SESSION_ID"] = session
    environment["CODEX_THREAD_ID"] = "00000000-0000-4000-8000-000000000001"
    # Tied native retrieval scores follow set iteration order. Vary only the client.
    environment["PYTHONHASHSEED"] = str(seed)
    config = Config(data_dir=str(tmp_path / "store"), user="gardener", project_dirs=[],
                    llm={"enabled": False}, sim={"enabled": False}, attention={"enabled": False})
    config._stamp_on_open = False
    config_path = tmp_path / "config.json"
    config_path.write_text(config.model_dump_json(exclude_unset=True), encoding="utf-8")
    request_path = tmp_path / "request.json"

    def invoke(action, payload, clients):
        request_path.write_text(json.dumps(payload), encoding="utf-8")
        argv = [sys.executable, "-m", "kindex.cli", "practical-memory", action,
                "--request-json", str(request_path), "--config", str(config_path),
                "--data-dir", config.data_dir, "--project-path", project, "--json"]

        def read(client):
            env = environment.copy()
            if client is not None:
                env["KIN_CLIENT"] = client
            return subprocess.run(argv, env=env, capture_output=True, text=True, timeout=10)

        # These are read-only. Finish every child before reusing the request file or writing.
        with ThreadPoolExecutor(max_workers=len(clients)) as pool:
            return dict(zip(clients, pool.map(read, clients)))

    with closing(Store(config, manage_project_storage=False)) as store:
        store.add_node(session, node_type="session", node_id=session, domains=[], audience="private",
                       extra={"project_path": project}, queue_embedding=False)
        reader, writer = _contexts(store.graph_id, project, session, config.user)
        yield store, reader, writer, invoke


def _add_note(store, context, node_id, body):
    store.add_node(TITLE, body, node_id=node_id, extra={"project_path": context.current_project},
                   domains=[], audience="private", queue_embedding=False, prov_when=VERIFIED)
    store.verify_node(node_id, verified_by=store.config.user, prov_method="invented-input",
                      verified_at=VERIFIED)
    with closing(Store(store.config, read_only=True, migrate=False, manage_project_storage=False)) as ro:
        return references.capture_reference(
            ro, node_id, context=context, evaluation_time=AT)["reference"]


def _success(result):
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert not result.stderr
    return json.loads(result.stdout)


def _check_controls(action, results, refs, bodies):
    out = _success(results[None])
    assert refs["other"]["node_id"] not in results[None].stdout
    assert bodies["other"] not in results[None].stdout
    if action == "reference":
        assert out["priority_refs"][0] == refs["C"]
        assert len(out["assertions"]) == 2
    elif action == "expand":
        sources = json.loads(out["base_text"])["sources"]
        assert sources[0]["reference"] == refs["C"]
        assert {row["reference"]["node_id"]: row["body"] for row in sources} == {
            refs[key]["node_id"]: bodies[key] for key in "ABC"}
    else:
        assert set(out["admitted_ids"]) == {refs[key]["node_id"] for key in "ABC"}
        for key in "ABC":
            assert bodies[key] in out["organizer"]["model_text"]
    for client in MATCHING:
        assert _success(results[client]) == out, (action, client)


def _check_refusals(refusals, refs, bodies):
    unexpected = [(action, client, result.returncode) for action, client, result in refusals
                  if result.returncode != 2]
    assert unexpected == []
    for action, client, result in refusals:
        stdout = result.stdout
        error = json.loads(stdout)
        assert set(error) == {"error"}, (action, client)
        assert set(error["error"]) == {"code", "message"}
        expected = "scope_mismatch" if action == "organize" else "invalid_context"
        assert error["error"]["code"] == expected, (action, client)
        assert not result.stderr
        message = error["error"]["message"]
        assert isinstance(message, str)
        assert TITLE not in stdout and TITLE not in message
        for key, ref in refs.items():
            for value in (bodies[key], ref["graph_id"], ref["node_id"],
                          ref["body_sha256"], ref["metadata_sha256"]):
                assert value not in stdout and value not in message


@pytest.mark.parametrize("seed", range(10), ids=lambda seed: f"seed-{seed}")
def test_plant_history_client(seed, garden):
    store, reader, writer, invoke = garden
    rng = random.Random(seed)
    amounts = rng.sample(range(20, 200), 3)
    bodies = {key: f"Give basil {ml} ml per day." for key, ml in zip("ABC", amounts)}
    bodies["other"] = "Mist the fern weekly."
    refs = {"A": _add_note(store, reader, f"plant-{seed}-A", bodies["A"])}
    requests = _requests(reader, refs["A"])
    before = tuple(store.conn.iterdump())
    # Reproduce the one-note report before any correction registry exists.
    initial = invoke("expand", requests["expand"], (None, " "))
    assert _success(initial[None])["included_refs"] == [refs["A"]]
    assert tuple(store.conn.iterdump()) == before

    remaining = ["B", "C", "other"]
    rng.shuffle(remaining)
    for key in remaining:
        refs[key] = _add_note(store, reader, f"plant-{seed}-{key}", bodies[key])
    order = [("B", "A"), ("C", "B")]
    if seed % 2:
        order.reverse()
    batch = bool((seed // 2) % 2)
    if batch:
        store.conn.execute("BEGIN")
    for index, (new, old) in enumerate(order):
        receipt = references.record_correction(
            store, _replacement(new, old, refs, bodies), context=writer)
        assert receipt["inserted"]
        assert receipt["transaction_state"] == ("pending_caller" if batch else "committed")
        if not batch and index == 0:
            before = tuple(store.conn.iterdump())
            staged = invoke("reference", requests["reference"], ("codex",))
            assert _success(staged["codex"])["priority_refs"][0] == refs["B" if old == "A" else "A"]
            assert tuple(store.conn.iterdump()) == before
    if batch:
        store.conn.commit()

    before = tuple(store.conn.iterdump())
    refusals = [("initial expand", " ", initial[" "])]
    for action, payload in requests.items():
        results = invoke(action, payload, (None, *MATCHING, *INVALID))
        _check_controls(action, results, refs, bodies)
        refusals.extend((action, client, results[client]) for client in INVALID)
        assert tuple(store.conn.iterdump()) == before
    _check_refusals(refusals, refs, bodies)
