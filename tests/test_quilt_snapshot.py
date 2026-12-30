"""Inspection must see one revision even if a decision is replaced mid-read."""
import random
from contextlib import closing

import pytest

from kindex.config import Config, bound_root
from kindex.evidence import inspect_evidence, project_evidence, retain_evidence, source_snapshot
from kindex.sessions import start_tag
from kindex.store import Store


def test_interrupted_snapshot_preserves_caller_savepoint(tmp_path, monkeypatch):
    cfg = Config(data_dir=str(tmp_path / "store"))
    project = str(tmp_path.resolve())

    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt("inside snapshot")

    with bound_root(tmp_path), closing(Store(cfg)) as writer:
        session = start_tag(writer, "quilt", focus="patterns", project_path=project)
        with closing(Store(cfg, read_only=True)) as reader:
            conn = reader.conn
            conn.execute("SAVEPOINT caller")
            monkeypatch.setattr("kindex.evidence._inspect_snapshot", interrupt)
            with pytest.raises(KeyboardInterrupt, match="inside snapshot"):
                project_evidence(reader, session_id=session, project_path=project)
            assert conn.in_transaction
            conn.execute("RELEASE caller")


@pytest.mark.parametrize("seed", range(10))
def test_supersession_during_inspection(tmp_path, monkeypatch, seed):
    rng = random.Random(seed)
    project = tmp_path / "project"
    project.mkdir()
    cfg = Config(data_dir=str(tmp_path / "store"))
    cfg._project_path = project
    path = str(project.resolve())
    with bound_root(tmp_path), closing(Store(cfg)) as writer:
        session = start_tag(writer, "quilt", focus="patterns", project_path=path)
        scope = dict(session_id=session, project_path=path)
        text = "Star diagonal"
        original = writer.add_node(
            text, content=text, node_type="decision", extra={"project_path": path},
            prov_who=["designer"], prov_activity="design", prov_source="fixture://pattern",
            prov_when="2026-01-01T00:00:00Z", queue_embedding=False,
        )
        writer.verify_node(original, verified_by="reviewer", prov_method="comparison",
                           verified_at="2026-01-02T00:00:00Z")
        snap = source_snapshot(writer, original, project_path=path)
        captures = [
            retain_evidence(
                writer, **scope, source_ref=snap["source_ref"],
                expected_source_sha256=snap["source_sha256"],
                expected_metadata_sha256=snap["metadata_sha256"],
                start_byte=0, end_byte=len(text.encode()), operation_id=f"capture-{op}",
            )
            for op in rng.sample(range(1000), 2)
        ]
        assert len({c["record"]["evidence_id"] for c in captures}) == 2

        def check(result, successor=None):
            entries = result["entries"]
            assert len(entries) == 2
            for entry, capture in zip(entries, captures):
                assert entry["record"] == capture["record"]
                assert entry["record"]["text"] == text
                assert entry["receipt"] == capture["receipt"]
                assert entry["retained_span"] == "verified"
                assert entry["current_admission"] == ("denied" if successor else "eligible")
                assert entry.get("superseded_by") == successor

        with closing(Store(cfg, read_only=True)) as reader, closing(
            Store(cfg, read_only=True)
        ) as borrowed:
            borrowed.conn.execute("BEGIN")
            check(inspect_evidence(borrowed, **scope))
            peek = reader.peek_node
            replacement = None

            def interleave(node_id):
                nonlocal replacement
                row = peek(node_id)
                if node_id == original and replacement is None:
                    replacement = writer.supersede_node(original, "Star parallel")["id"]
                return row

            with monkeypatch.context() as patch:
                patch.setattr(reader, "peek_node", interleave)
                check(inspect_evidence(reader, **scope))
            assert replacement is not None
            assert not reader.conn.in_transaction
            check(inspect_evidence(reader, **scope), replacement)
            writer.add_node("Unrelated pattern", queue_embedding=False)
            third = writer.supersede_node(replacement, "Star radial")["id"]
            check(inspect_evidence(borrowed, **scope))
            assert borrowed.conn.in_transaction
            borrowed.conn.execute("ROLLBACK")
            check(inspect_evidence(borrowed, **scope), replacement)

        with closing(Store(cfg, read_only=True)) as reopened:
            for _ in range(rng.randint(2, 5)):
                check(inspect_evidence(reopened, **scope), replacement)
            assert {r["id"] for r in reopened.fts_search("Star")} == {third}
            history = reopened.fts_search("Star", include_archived=True)
            assert {r["id"] for r in history} == {original, replacement, third}
