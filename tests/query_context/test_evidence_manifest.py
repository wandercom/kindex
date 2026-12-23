"""Exact commitments over synthetic native captures, with no retrieval or training."""
import datetime
import hashlib
import json
from uuid import uuid4

import pytest

from kindex import evidence, evidence_manifest, query_context, secret_mask

AT = "2030-01-02T12:00:00.123456Z"
CLIENT = query_context.resolve_client_scope(explicit="codex")


def canonical(value):
    return json.dumps(value, ensure_ascii=True, allow_nan=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def check_manifest(result, count, entries):
    payload = dict(result)
    assert payload.pop("manifest_sha256") == digest(canonical(payload))
    assert payload == {
        "schema": "kindex.selected_evidence_manifest/1",
        "status": "complete" if entries else "incomplete",
        "evaluated_at": AT,
        "requested_count": count,
        "entries": entries,
    }


def prepare(env, ids, *, store=None, **overrides):
    arguments = {"evidence_session_id": env.session, "evidence_ids": ids,
                 "project_path": env.project, "client_scope": CLIENT}
    arguments.update(overrides)
    return evidence_manifest.prepare_evidence_manifest(store or env.ro(), **arguments)


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    calls = []

    class Clock(datetime.datetime):
        @classmethod
        def now(cls, tz):
            calls.append(tz)
            return cls(2030, 1, 2, 12, 0, 0, 123456, tzinfo=tz)

    monkeypatch.setattr(evidence_manifest, "datetime", Clock)
    return calls


def test_exact_entries_sorted_without_search_or_other_sources(env, clock, monkeypatch):
    literal = "雪🙂 e\u0301"
    body = "unrelated\r\n" + literal + " / " + literal
    nid = env.source(body, audience="team", tags=["agent:codex"], node_id="native-Ω<&>")
    other = env.source("unselected history", audience="private")
    env.pin(other, "history")
    ids = [env.pin(nid, literal), env.pin(nid, literal, start=body.encode().rindex(literal.encode()))]
    snapshot = evidence.source_snapshot(env.rw, nid, project_path=env.project)
    expected = [{
        "evidence_id": eid, "node_id": nid, "source_sha256": digest(body.encode()),
        "metadata_sha256": snapshot["metadata_sha256"], "span_sha256": digest(literal.encode()),
        "start_byte": env.records[eid]["start_byte"], "end_byte": env.records[eid]["end_byte"],
    } for eid in sorted(ids)]
    before = tuple(env.rw.conn.iterdump())
    store = env.ro()
    statements = []
    store.conn.set_trace_callback(statements.append)
    monkeypatch.setattr("kindex.retrieve.hybrid_search", lambda *a, **kw: pytest.fail("search"))
    result = prepare(env, sorted(ids, reverse=True), store=store)
    check_manifest(result, 2, expected)
    assert clock == [datetime.timezone.utc]
    assert not store.conn.in_transaction
    sql = "\n".join(statements).lower()
    assert sql.count("begin") == sql.count("rollback") == 1
    assert all(word not in sql for word in (other, "fts", "vectors", "update ", "insert ", "delete "))
    assert prepare(env, sorted(ids)) == result
    size = len(canonical(result))
    assert prepare(env, ids, manifest_max_bytes=size) == result
    check_manifest(prepare(env, ids, manifest_max_bytes=size - 1), 2, [])
    assert tuple(env.rw.conn.iterdump()) == before


def test_full_capacity_no_backfill_and_minimum_frame(env):
    node = env.source("one source, twelve distinct captures", audience="public")
    ids = [env.pin(node, "twelve") for _ in range(12)]
    result = prepare(env, ids, manifest_max_bytes=8192)
    assert [item["evidence_id"] for item in result["entries"]] == sorted(ids)
    assert len(canonical(result)) <= 8192
    small = prepare(env, ids, manifest_max_bytes=512)
    check_manifest(small, 12, [])
    assert len(canonical(small)) <= 512
    assert prepare(env, ids) == small
    assert prepare(env, ids[:1])["status"] == "complete"
    check_manifest(prepare(env, ids[:1], manifest_max_bytes=512), 1, [])


def test_borrowed_snapshot_does_not_follow_concurrent_source_change(env):
    node = env.source("a stable span and a suffix", audience="public")
    eid = env.pin(node, "stable span")
    store = env.ro()
    store.conn.execute("BEGIN")
    original = prepare(env, [eid], store=store)
    assert original["status"] == "complete"
    env.rw.update_node(node, content="a stable span and a different suffix")
    assert prepare(env, [eid], store=store) == original
    assert store.conn.in_transaction
    store.conn.rollback()
    check_manifest(prepare(env, [eid], store=store), 1, [])
    assert not store.conn.in_transaction


@pytest.mark.parametrize("change", [
    "unknown", "other_session", "copied_register", "archived_owner", "title",
    "owner_client", "source_client", "malformed_client",
    "source_project", "archive", "metadata", "unverified", "contradiction", "private", "unknown_audience",
    "receipt", "missing_receipt_status", "missing_record_version", "record", "duplicate", "wrong_occurrence",
    "coerced_version", "coerced_register", "foreign_graph", "foreign_locator",
])
def test_all_negative_results_match_missing_even_for_mixed_selections(env, change):
    first = env.source("first current source", audience="public")
    second = env.source("second current source", audience="team")
    ids = [env.pin(first, "first"), env.pin(second, "second")]
    missing = prepare(env, [ids[0], str(uuid4())])
    check_manifest(missing, 2, [])
    assert prepare(env, ids)["status"] == "complete"
    options = {}
    if change == "unknown":
        ids[0] = str(uuid4())
    elif change in ("other_session", "copied_register"):
        from kindex.sessions import start_tag
        other = start_tag(env.rw, "other", project_path=env.project)
        options["evidence_session_id"] = other
        if change == "copied_register":
            extra = env.rw.peek_node(other)["extra"]
            extra[evidence.STORAGE_KEY] = env.rw.peek_node(env.session)["extra"][evidence.STORAGE_KEY]
            env.rw.update_node(other, extra=extra)
    elif change == "archived_owner":
        env.rw.update_node(env.session, status="archived")
    elif change == "title":
        options["evidence_session_id"] = env.rw.peek_node(env.session)["title"]
    elif change in ("owner_client", "source_client"):
        env.rw.update_node(env.session if change == "owner_client" else second, domains=["client:claude"])
    elif change == "malformed_client":
        env.rw.conn.execute("UPDATE nodes SET domains='false' WHERE id=?", (second,))
        env.rw.conn.commit()
    elif change == "source_project":
        env.rw.update_node(second, extra={"project_path": env.project + "/nested"})
    elif change == "foreign_graph":
        env.rw.set_meta("graph_id", str(uuid4()))
    elif change == "archive":
        env.rw.update_node(second, status="archived")
    elif change == "metadata":
        env.rw.update_node(second, prov_activity="different transcription")
    elif change == "unverified":
        env.rw.conn.execute("UPDATE nodes SET verified_at=NULL WHERE id=?", (second,))
        env.rw.conn.commit()
    elif change == "contradiction":
        env.rw.add_edge(second, first, "contradicts")
    elif change in ("private", "unknown_audience"):
        env.rw.update_node(second, audience=change)
    else:
        extra = env.rw.peek_node(env.session)["extra"]
        register = extra[evidence.STORAGE_KEY]
        record = register["records"][1]
        receipt = register["receipts"][record["operation_id"]]
        if change == "receipt":
            receipt["evidence_id"] = str(uuid4())
        elif change == "missing_receipt_status":
            del receipt["status"]
        elif change == "missing_record_version":
            del record["version"]
        elif change == "coerced_version":
            record["version"] = 2.0
        elif change == "coerced_register":
            register["version"] = 2.0
        elif change == "foreign_locator":
            record["source_ref"]["db_path"] = str(env.root / "absent.db")
        elif change == "record":
            record["cue"] = "different cue"
        elif change == "duplicate":
            register["records"].append(record)
        elif change == "wrong_occurrence":
            # Internally consistent retained bytes cannot replace the actual current slice.
            record["text"] = "forged"
            record["span_sha256"] = digest(b"forged")
            del record["record_sha256"]
            record["record_sha256"] = evidence._hash(record)
            receipt["record_sha256"] = record["record_sha256"]
        env.rw.update_node(env.session, extra=extra)
    before = tuple(env.rw.conn.iterdump())
    assert prepare(env, ids, **options) == missing
    assert tuple(env.rw.conn.iterdump()) == before


@pytest.mark.parametrize("fields", [
    {"verified": False}, {"project_scope": False}, {"status": "pending"},
    {"extra": {"kinbase": {}}}, {"extra": {"kinbase": False}},
    {"extra": {"referent_stale": True}}, {"extra": {"expires": "2030-01-01"}},
    {"extra": {"expires": "unknown"}}, {"extra": {"superseded_by": "replacement"}},
    {"extra": {"capture_candidate_id": "not-accepted"}}, {"tags": ["agent:unknown"]},
])
def test_ineligible_at_capture_never_projected(env, fields):
    node = env.source("withheld data", audience="team", **fields)
    check_manifest(prepare(env, [env.pin(node, "data")]), 1, [])


def test_only_a_matching_accepted_candidate_can_back_a_promoted_source(env):
    body = "promoted literal"
    candidate = env.rw.add_capture_candidate(
        title="review fixture", content=body, source_digest=digest(body.encode()), now=AT)
    impostor = env.source(body, audience="public", extra={"capture_candidate_id": candidate})
    other = env.pin(impostor, body)
    before = tuple(env.rw.conn.iterdump())
    check_manifest(prepare(env, [other]), 1, [])
    assert tuple(env.rw.conn.iterdump()) == before
    receipt = env.rw.accept_capture_candidate(
        candidate, review_token=env.rw.candidate_review_token(candidate),
        reviewed_by="fixture reviewer", prov_method="fixture comparison", now=AT)
    node = receipt["created_node_id"]
    extra = env.rw.peek_node(node)["extra"]
    env.rw.update_node(node, audience="team", extra={**extra, "project_path": env.project})
    env.source_data[node] = body
    eid = env.pin(node, body)
    before = tuple(env.rw.conn.iterdump())
    assert prepare(env, [eid])["status"] == "complete"
    check_manifest(prepare(env, [other]), 1, [])
    assert tuple(env.rw.conn.iterdump()) == before


@pytest.mark.parametrize("interval, expected", [
    ({"valid_at": AT}, "complete"),
    ({"valid_at": "2030-01-02T12:00:00.123457Z"}, "incomplete"),
    ({"invalid_at": AT}, "incomplete"),
])
def test_one_evaluation_instant_bounds_native_trust(env, clock, interval, expected):
    node = env.source("valid-time interval", audience="public", verified=False)
    env.rw.verify_node(node, verified_by="fixture reviewer", prov_method="literal comparison",
                       verified_at="2025-01-01T00:00:00Z", **interval)
    ids = [env.pin(node, "valid-time"), env.pin(node, "interval")]
    result = prepare(env, ids)
    assert result["status"] == expected and result["evaluated_at"] == AT
    assert clock == [datetime.timezone.utc]


def test_prerequisites_stay_separate_and_legacy_projection_is_unchanged(env):
    node = env.source("same-day rule", audience="team", extra={"expires": "2030-01-02"})
    ordinary = env.pin(node, "rule")
    prerequisite = env.pin(node, "rule", kind="prerequisite_context", action="deploy")
    args = {"session_id": env.session, "project_path": env.project, "evaluation_time": AT,
            "action": "deploy", "max_aux_bytes": 16384}
    before = evidence.project_evidence(env.ro(), **args)
    assert before["included_ids"] == [prerequisite, ordinary]
    assert prepare(env, [ordinary])["status"] == "complete"
    check_manifest(prepare(env, [ordinary, prerequisite]), 2, [])
    assert evidence.project_evidence(env.ro(), **args) == before


@pytest.mark.parametrize("restricted", ["unselected suffix", "invented cue", "fixture transcription",
                                         "node", "manifest_digest"])
def test_native_privacy_withholds_even_nonrendered_commitments(env, monkeypatch, restricted):
    node = env.source("safe span and unselected suffix", audience="public")
    eid = env.pin(node, "safe span")
    original = prepare(env, [eid])
    assert original["status"] == "complete"
    masked = {"node": node, "manifest_digest": original["manifest_sha256"]}.get(restricted, restricted)
    path = env.root / "synthetic.mask"
    path.write_text(f"FIXTURE_SECRET={masked}\n")
    monkeypatch.setattr(secret_mask, "_active", secret_mask.SecretMask([path]))
    before = tuple(env.rw.conn.iterdump())
    check_manifest(prepare(env, [eid]), 1, [])
    assert tuple(env.rw.conn.iterdump()) == before


@pytest.mark.parametrize("overrides", [
    {"evidence_session_id": ""}, {"evidence_session_id": " \t"}, {"evidence_session_id": "é" * 129},
    {"evidence_session_id": 1}, {"evidence_ids": []}, {"evidence_ids": [str(uuid4()) for _ in range(13)]},
    {"evidence_ids": ["a" * 32]}, {"evidence_ids": ["AAAAAAAA-AAAA-AAAA-AAAA-AAAAAAAAAAAA"]},
    {"evidence_ids": [str(uuid4())] * 2}, {"evidence_ids": [1]}, {"evidence_ids": "[]"},
    {"manifest_max_bytes": 511}, {"manifest_max_bytes": 8193}, {"manifest_max_bytes": True},
    {"manifest_max_bytes": 4096.0}, {"manifest_max_bytes": "4096"}, {"evaluation_time": AT},
    {"client_scope": {"mode": "client", "client": "codex"}},
])
def test_malformed_library_request_never_opens_store(env, overrides):
    store = env.ro()
    with pytest.raises((ValueError, TypeError)):
        prepare(env, [str(uuid4())], store=store, **overrides)
    assert store._conn is None


def test_graph_and_scope_refusals_precede_snapshot(env):
    ids = [str(uuid4())]
    with pytest.raises(ValueError):
        prepare(env, ids, store=env.rw)
    with pytest.raises(ValueError):
        prepare(env, ids, project_path=env.project + "/other")
    env.rw.conn.execute("DELETE FROM meta WHERE key='graph_id'")
    env.rw.conn.commit()
    before = tuple(env.rw.conn.iterdump())
    with pytest.raises(ValueError):
        prepare(env, ids)
    assert tuple(env.rw.conn.iterdump()) == before


def test_open_connection_rechecks_schema_without_repair(env):
    store = env.ro()
    assert store.conn.execute("PRAGMA query_only").fetchone()[0] == 1
    env.rw.set_meta("schema_version", "1")
    before = tuple(env.rw.conn.iterdump())
    with pytest.raises(ValueError):
        prepare(env, [str(uuid4())], store=store)
    assert not store.conn.in_transaction
    assert tuple(env.rw.conn.iterdump()) == before


def test_denied_sqlite_read_is_host_unavailability_not_an_incomplete_selection(env):
    import sqlite3

    pin = env.pin(env.source("ordinary synthetic source", audience="team"), "ordinary")
    store = env.ro()
    assert prepare(env, [pin], store=store)["status"] == "complete"
    before = tuple(env.rw.conn.iterdump())

    def deny_nodes_read(action, table, *_):
        if action == sqlite3.SQLITE_READ and table == "nodes":
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    store.conn.set_authorizer(deny_nodes_read)
    with pytest.raises((sqlite3.Error, ValueError)):
        prepare(env, [pin], store=store)
    assert tuple(env.rw.conn.iterdump()) == before


@pytest.mark.parametrize("invalid_at", ["", None])
def test_exact_capture_does_not_make_invalid_boundary_admissible(env, invalid_at):
    node = env.source("native validity control", audience="team")
    # Exercise the persisted shape rather than the writer, which refuses empty values.
    env.rw.conn.execute("UPDATE nodes SET invalid_at=? WHERE id=?", (invalid_at, node))
    env.rw.conn.commit()
    pin = env.pin(node, "native validity")
    before = tuple(env.rw.conn.iterdump())
    result = prepare(env, [pin])
    if invalid_at is None:
        assert result["status"] == "complete"
    else:
        check_manifest(result, 1, [])
    assert tuple(env.rw.conn.iterdump()) == before


def test_selected_owner_provenance_requires_local_origin_without_optional_marker(env):
    node = env.source("stable native evidence", audience="team")
    pin = env.pin(node, "stable native")
    assert prepare(env, [pin])["status"] == "complete"
    assert "kinbase" not in env.rw.peek_node(env.session)["extra"]
    env.rw.update_node(env.session, prov_source="kinbase:synthetic-retained-owner")
    before = tuple(env.rw.conn.iterdump())
    check_manifest(prepare(env, [pin]), 1, [])
    assert tuple(env.rw.conn.iterdump()) == before
