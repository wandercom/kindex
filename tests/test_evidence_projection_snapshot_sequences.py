"""A writer commits between two evidence reads on independent WAL connections."""
import hashlib
import json
import random
from contextlib import closing

import pytest

from kindex.config import Config, bound_root
from kindex.evidence import project_evidence, retain_evidence, source_snapshot
from kindex.sessions import start_tag
from kindex.store import Store

COMPOSED = "☁ gelé rain rain"
DECOMPOSED = "☁ gele\u0301 rain rain"


def digest(data):
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def stores(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    cfg = Config(data_dir=str(tmp_path / "store"))
    cfg._project_path = project
    with bound_root(tmp_path), closing(Store(cfg)) as writer:
        session = start_tag(writer, "weather", focus="forecast", project_path=str(project))
        with closing(Store(cfg, read_only=True)) as reader, closing(
            Store(cfg, read_only=True)
        ) as borrowed:
            yield writer, reader, borrowed, dict(session_id=session, project_path=str(project.resolve()))


def exercise(stores, monkeypatch, before, after, split, labels):
    writer, reader, borrowed, scope = stores
    node = writer.add_node(
        "forecast", content=before, extra={"project_path": scope["project_path"]},
        prov_who=["observer"], prov_activity="observation", prov_source="fixture://cloud",
        prov_when="2026-01-01T00:00:00Z", queue_embedding=False,
    )
    writer.verify_node(node, verified_by="reviewer", prov_method="comparison",
                       verified_at="2026-01-02T00:00:00Z")
    ledger = {}

    def capture(version, label):
        body = version.encode("utf-8")
        # Locate by token position so the two identical labels remain distinct.
        words = body.split(b" ")
        start = sum(len(word) + 1 for word in words[:label])
        literal = words[label]
        end = start + len(literal)
        snap = source_snapshot(writer, node, project_path=scope["project_path"])
        record = retain_evidence(
            writer, **scope, source_ref=snap["source_ref"],
            expected_source_sha256=digest(body), expected_metadata_sha256=snap["metadata_sha256"],
            start_byte=start, end_byte=end, operation_id=f"capture-{len(ledger)}",
        )["record"]
        ledger[record["evidence_id"]] = (
            digest(body), literal.decode(), dict(start_byte=start, end_byte=end, sha256=digest(literal))
        )

    def project(store):
        return project_evidence(store, **scope, max_aux_bytes=65536,
                                evaluation_time="2026-10-19T12:00:00Z")

    def check(result, version):
        expected = [key for key, row in ledger.items() if row[0] == digest(version.encode())]
        assert result["included_ids"] == expected
        assert result["omissions"] == [
            {"evidence_id": key, "reason": "source_changed"} for key in ledger if key not in expected
        ]
        entries = json.loads(result["text"])["entries"] if expected else []
        if not expected:
            assert result["text"] == ""
        assert [entry["evidence_id"] for entry in entries] == expected
        for entry in entries:
            assert entry["source"]["node_id"] == node
            assert (entry["source"]["source_sha256"], entry["text"], entry["span"]) == ledger[
                entry["evidence_id"]
            ]

    capture(before, labels[0])
    check(project(reader), before)
    writer.update_node(node, content=after)
    check(project(reader), after)
    if not split:
        writer.update_node(node, content=before)
    capture(after if split else before, labels[1])
    assert len(ledger) == 2
    if split:
        writer.update_node(node, content=before)

    borrowed.conn.execute("BEGIN")
    check(project(borrowed), before)
    assert borrowed.conn.in_transaction
    assert not reader.conn.in_transaction
    peek = reader.peek_node
    reads = []

    def interleave(node_id):
        row = peek(node_id)
        if node_id == node:
            reads.append(row["content"])
            if len(reads) == 1:
                writer.update_node(node, content=after)
        return row

    with monkeypatch.context() as patch:
        patch.setattr(reader, "peek_node", interleave)
        result = project(reader)
    assert reads[0] == before
    check(result, before)
    assert not reader.conn.in_transaction
    check(project(reader), after)
    check(project(borrowed), before)
    assert borrowed.conn.in_transaction
    borrowed.conn.rollback()
    check(project(borrowed), after)


@pytest.mark.parametrize("split", [False, True])
def test_minimal_interleaving(stores, monkeypatch, split):
    # Composed byte ranges [4, 9) and [15, 19), the latter on the second rain.
    exercise(stores, monkeypatch, COMPOSED, DECOMPOSED, split, (1, 3))


@pytest.mark.parametrize("seed", range(10))
def test_seeded_projection_sequence(stores, monkeypatch, seed):
    rng = random.Random(seed)
    before, after = rng.sample([COMPOSED, DECOMPOSED], 2)
    exercise(stores, monkeypatch, before, after, seed % 2 == 1, rng.sample([1, 2, 3], 2))


def test_autocommit_reader_refreshes_after_projection(stores, monkeypatch):
    _, reader, _, _ = stores
    if hasattr(reader.conn, "autocommit"):
        reader.conn.autocommit = True
    else:  # Python 3.10 and 3.11
        reader.conn.isolation_level = None
    exercise(stores, monkeypatch, COMPOSED, DECOMPOSED, False, (1, 3))


def test_interrupted_begin_releases_snapshot(stores, monkeypatch):
    _, reader, _, scope = stores
    conn = reader.conn

    class InterruptedConnection:
        def __getattr__(self, name):
            return getattr(conn, name)

        def execute(self, sql, *args):
            cursor = conn.execute(sql, *args)
            if sql == "BEGIN":
                assert conn.in_transaction
                raise KeyboardInterrupt("after BEGIN")
            return cursor

    with monkeypatch.context() as patch:
        patch.setattr(reader, "_conn", InterruptedConnection())
        with pytest.raises(KeyboardInterrupt, match="after BEGIN"):
            project_evidence(reader, **scope)
    assert not conn.in_transaction
    project_evidence(reader, **scope)
    assert not conn.in_transaction


def test_interrupted_inspection_preserves_borrowed_transaction(stores, monkeypatch):
    _, _, reader, scope = stores
    conn = reader.conn
    conn.execute("SAVEPOINT caller")

    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt("during inspection")

    monkeypatch.setattr("kindex.evidence.inspect_evidence", interrupt)
    with pytest.raises(KeyboardInterrupt, match="during inspection"):
        project_evidence(reader, **scope)
    assert conn.in_transaction
    conn.execute("RELEASE caller")


@pytest.mark.parametrize("read_only", [False, True])
def test_blank_project_rejected_before_opening_store(tmp_path, read_only):
    cfg = Config(data_dir=str(tmp_path / "store"))
    with bound_root(tmp_path), closing(Store(cfg, read_only=read_only)) as store:
        assert not store.db_path.exists()
        with pytest.raises(ValueError, match="^An explicit project path is required$"):
            project_evidence(
                store, session_id="missing", project_path="   ",
                evaluation_time="2026-10-19T07:00:00-05:00", max_aux_bytes=0,
            )
        assert not store.db_path.exists()
