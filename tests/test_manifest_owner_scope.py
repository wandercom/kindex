"""A retained evidence owner must be identifiable independently of the reader's cwd."""

import json
import random
from pathlib import Path

import pytest

from kindex.evidence_manifest import prepare_evidence_manifest
from kindex.query_context import resolve_client_scope
from query_context.conftest import env, isolated  # noqa: F401


@pytest.mark.parametrize("seed", [4, 6, 12, 17, 28, 37, 39, 41, 42, 49])
def test_manifest_owner_scope(env, monkeypatch, seed):
    project = Path(env.project)
    reader = env.ro()
    rng = random.Random(seed)

    def retain(label, source_project=env.project):
        node = env.source(label, audience="team", extra={"project_path": source_project})
        return env.pin(node, label)

    def set_owner(path):
        # Change only the stored field, leaving the original register and receipts intact.
        env.rw.conn.execute(
            "UPDATE nodes SET extra = json_set(extra, '$.project_path', ?) WHERE id = ?",
            (path, env.session),
        )
        env.rw.conn.commit()

    def check(ids, status, budget=8192):
        borrowed = reader.conn.in_transaction
        result = prepare_evidence_manifest(
            reader, evidence_session_id=env.session, evidence_ids=ids, project_path=env.project,
            client_scope=resolve_client_scope(), manifest_max_bytes=budget,
        )
        assert reader.conn.in_transaction == borrowed
        assert result["requested_count"] == len(ids)
        assert result["status"] == status
        expected = sorted(ids) if status == "complete" else []
        assert [entry["evidence_id"] for entry in result["entries"]] == expected
        assert len(json.dumps(result, separators=(",", ":")).encode()) <= budget
        return result["entries"]

    def check_blob_owner(evidence_id, status):
        # Store.update_node can persist the same session JSON as a SQLite BLOB.
        select_extra = "SELECT extra FROM nodes WHERE id = ?"
        original = env.rw.conn.execute(select_extra, (env.session,)).fetchone()[0]
        expected = check([evidence_id], status)
        blob = original.encode("utf-8")
        env.rw.update_node(env.session, extra=blob)
        for cwd in (project.parent, project):
            monkeypatch.chdir(cwd)
            assert check([evidence_id], status) == expected
        assert env.rw.conn.execute(select_extra, (env.session,)).fetchone()[0] == blob
        env.rw.update_node(env.session, extra=original)

    stem = retain("Stem diagram")
    check_blob_owner(stem, "complete")
    set_owner(".")
    reader.conn.execute("BEGIN")
    for cwd in (project, project.parent, project):
        monkeypatch.chdir(cwd)
        check([stem], "incomplete")
    reader.conn.rollback()
    check_blob_owner(stem, "incomplete")

    set_owner(env.project)
    valid = [stem, retain("Root drawing"), retain("Leaf study"), retain("Flower sketch")]
    selected = rng.sample(valid, rng.randint(1, len(valid) - 1))
    relative_source = retain("Bud sketch", source_project=".")
    check([relative_source], "incomplete")
    check([*selected, relative_source], "incomplete")
    check(selected, "complete")
    check(selected, "incomplete", budget=512)

    # A cap that fits one entry must never return a prefix of the full selection.
    cap = rng.randint(640, 840)
    check([stem], "complete", budget=cap)
    check(valid, "complete")
    check(valid, "incomplete", budget=cap)

    relative = rng.choice(("./", f"../{project.name}", f"./../{project.name}/."))
    for owner in (str(project.parent), seed, relative):  # seed is a JSON number
        set_owner(owner)
        check(selected, "incomplete")

    # A borrowed snapshot keeps the equivalent absolute owner until the caller releases it.
    set_owner(str(project / ".." / project.name))
    monkeypatch.chdir(project.parent)
    reader.conn.execute("BEGIN")
    check(selected, "complete")
    set_owner(project.name)
    check(selected, "complete")
    reader.conn.rollback()
    check(selected, "incomplete")

    # Invalid JSON and invalid UTF-8 must yield the same empty result.
    for damaged in (b"{", b"\xff"):
        env.rw.update_node(env.session, extra=damaged)
        check(selected, "incomplete")
