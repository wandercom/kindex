"""Extractor attribution belongs to the first live proposal, independent of review."""

import json
import os
import random
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path
from threading import Barrier

import pytest
from pydantic import BaseModel

from kindex import extractors
from kindex.config import Config
from kindex.retrieve import hybrid_search
from kindex.store import SchemaMigrationError, Store


# Existing unversioned reference for Plot A. Versioned references stay opaque.
LEGACY_SOURCE = "c74be91a256e1939694c5fe3662d6f9c071fcbfc820dbdbb779a7225a4a9be79"


class Claim(BaseModel, frozen=True):
    title: str = "Plot A"
    content: str = "bloom rosé bud"
    engine: str | None = "keyword"
    engine_version: str = "1"
    reviewer: str = "reviewer"
    method: str = "field comparison"

    @property
    def origin(self):
        return None if self.engine is None else (self.engine, self.engine_version)

    def extraction(self):
        assert self.engine is not None
        return extractors.ExtractionResult(
            concepts=[{"title": self.title, "content": self.content}],
            engine=self.engine,
            engine_version=self.engine_version,
        )


class Entry(BaseModel):
    """Only opaque identifiers, digests and tokens come from the store."""

    claim: Claim
    candidate_id: str
    source_digest: str
    payload_digest: str
    token: str | None = None
    node_id: str | None = None

    @property
    def status(self):
        return "pending" if self.node_id is None else "accepted"


def _store(path):
    return Store(Config(data_dir=str(path)))


def _stage(store, claim):
    ids = extractors.stage_candidates(store, claim.extraction())
    assert isinstance(ids, list) and len(ids) == 1
    return _pending_entry(store, claim, ids[0])


def _pending_entry(store, claim, candidate_id):
    assert isinstance(candidate_id, str) and candidate_id
    shown = store.get_capture_candidate(candidate_id)
    assert shown["id"] == candidate_id and shown["status"] == "pending"
    assert (shown["title"], shown["content"]) == (claim.title, claim.content)
    assert shown["source_digest"] and shown["payload_digest"]
    return Entry(
        claim=claim, candidate_id=candidate_id,
        source_digest=shown["source_digest"], payload_digest=shown["payload_digest"],
    )


def _candidate_origin(candidate):
    # Older manual records can lack both keys. Upgraded stores may return nulls.
    pair = candidate.get("engine"), candidate.get("engine_version")
    return None if pair == (None, None) else pair


def _check_review(shown, entry):
    assert shown["id"] == entry.candidate_id and shown["status"] == "pending"
    assert (shown["title"], shown["content"]) == (entry.claim.title, entry.claim.content)
    assert shown["source_digest"] == entry.source_digest
    assert shown["payload_digest"] == entry.payload_digest
    assert entry.token and shown["review_token"] == entry.token
    assert _candidate_origin(shown) == entry.claim.origin


def _record_acceptance(entry, receipt):
    assert receipt["status"] == "accepted"
    assert receipt["id"] == entry.candidate_id
    assert receipt["source_digest"] == entry.source_digest
    assert receipt["payload_digest"] == entry.payload_digest
    assert receipt["reviewed_by"] == entry.claim.reviewer
    assert receipt["review_method"] == entry.claim.method
    assert receipt["reviewed_at"]
    for key in ("title", "content", "node_type", "domains", "connections"):
        assert receipt[key] is None
    entry.node_id = receipt["created_node_id"]
    assert isinstance(entry.node_id, str) and entry.node_id


def _accept(store, entry):
    assert entry.token
    receipt = store.accept_capture_candidate(
        entry.candidate_id, review_token=entry.token,
        reviewed_by=entry.claim.reviewer, prov_method=entry.claim.method,
    )
    _record_acceptance(entry, receipt)


def _lookup(store, digest, candidate_id=None):
    # Finish all 50 actions on the old build and report every lost boundary.
    if not hasattr(extractors, "get_extractor_origin"):
        return "missing get_extractor_origin"
    if candidate_id is None:
        origin = extractors.get_extractor_origin(store, digest)
    else:
        origin = extractors.get_extractor_origin(store, digest, candidate_id=candidate_id)
    return None if origin is None else (origin.engine, origin.engine_version)


def _check_single_source(store, entry):
    """For an unambiguous source both lookup forms must agree with the proposal."""
    claim = entry.claim
    assert _candidate_origin(store.get_capture_candidate(entry.candidate_id)) == claim.origin
    assert _lookup(store, entry.source_digest, entry.candidate_id) == claim.origin
    origin = extractors.get_extractor_origin(store, entry.source_digest)
    assert origin is not None
    assert (origin.engine, origin.engine_version) == claim.origin
    assert origin.source_digest(claim.title, claim.content) == entry.source_digest


def _node_origin(node):
    origin = node["extra"].get("extractor_origin")
    return None if origin is None else (origin["engine"], origin["engine_version"])


def _proposing_agents(node, claim):
    """Compare agent identities without assuming their spelling or ordering."""
    agents = node["prov_who"]
    assert isinstance(agents, list)
    assert all(isinstance(agent, str) and agent for agent in agents)
    return sorted(agent for agent in agents if agent != claim.reviewer)


def _check_node(node, entry):
    assert node["id"] == entry.node_id
    assert (node["title"], node["content"]) == (entry.claim.title, entry.claim.content)
    assert node["prov_source"] == entry.source_digest
    assert node["verified_by"] == entry.claim.reviewer
    assert node["prov_method"] == entry.claim.method
    assert node["extra"]["capture_candidate_id"] == entry.candidate_id
    assert node["extra"]["payload_digest"] == entry.payload_digest
    assert node["extra"]["redaction_policy"]


def _review_and_promote(store, entry):
    entry.token = store.candidate_review_token(entry.candidate_id)
    _accept(store, entry)
    node = store.get_node(entry.node_id)
    _check_node(node, entry)
    assert _node_origin(node) == entry.claim.origin
    return node


def _cli(data, *args, payload=None, expected_exit=0):
    result = subprocess.run(
        [sys.executable, "-m", "kindex.cli", *args, "--data-dir", str(data)],
        cwd=data.parent, capture_output=True, encoding="utf-8", timeout=10,
        input=json.dumps(payload, ensure_ascii=False) if payload is not None else "",
        env={
            "PATH": os.environ["PATH"],
            "HOME": str(data.parent),
            "XDG_STATE_HOME": os.environ["XDG_STATE_HOME"],
            "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src"),
            "PYTHONSAFEPATH": "1",
            "KIN_NO_SCHEDULER_WRITES": "1",
        },
    )
    assert result.returncode == expected_exit, (args, result.stdout, result.stderr)
    return result


def _cli_json(data, *args, payload=None):
    return json.loads(_cli(data, *args, "--json", payload=payload).stdout)


def _cli_review(data, entry):
    shown = _cli_json(data, "candidate", "show", entry.candidate_id)
    entry.token = shown["review_token"]
    with closing(_store(data)) as store:
        assert entry.token and entry.token == store.candidate_review_token(entry.candidate_id)
    return shown


def _cli_accept(data, entry):
    accepted = _cli_json(
        data, "candidate", "accept", entry.candidate_id, "--review-token", entry.token,
        "--by", entry.claim.reviewer, "--method", entry.claim.method,
    )
    _record_acceptance(entry, accepted)
    with closing(_store(data)) as store:
        receipt = store.get_capture_candidate(entry.candidate_id)
        assert receipt["status"] == "accepted"
        assert receipt["created_node_id"] == entry.node_id
        assert receipt["reviewed_at"] == accepted["reviewed_at"]
        node = store.get_node(entry.node_id)
        _check_node(node, entry)
        return node


def test_clean_stores_distinguish_engine_and_version(tmp_path):
    claims = [
        Claim(), Claim(engine_version="2"), Claim(engine="deterministic"),
        Claim(method="manual inspection"),
    ]
    entries = []
    for index, claim in enumerate(claims):
        with closing(_store(tmp_path / str(index))) as store:
            entries.append(_stage(store, claim))

    first, second, other, repeat = (entry.source_digest for entry in entries)
    assert first != second
    assert len({first, second, other, LEGACY_SOURCE}) == 4
    assert first == repeat
    assert len({entry.payload_digest for entry in entries}) == 1
    for index, entry in enumerate(entries):
        with closing(_store(tmp_path / str(index))) as store:
            _check_single_source(store, entry)
            _review_and_promote(store, entry)


def test_unversioned_capture_keeps_its_existing_source_reference(tmp_path):
    claim = Claim(engine_version="")
    result = extractors.ExtractionResult(
        concepts=[{"title": claim.title, "content": claim.content}], engine=claim.engine,
    )
    with closing(_store(tmp_path)) as store:
        (candidate_id,) = extractors.stage_candidates(store, result)
        entry = _pending_entry(store, claim, candidate_id)
        assert entry.source_digest == LEGACY_SOURCE
        assert extractors.stage_candidates(store, Claim().extraction()) == [candidate_id]
        assert store.get_capture_candidate(candidate_id)["source_digest"] == LEGACY_SOURCE

    with closing(_store(tmp_path)) as store:
        _check_single_source(store, entry)
        _review_and_promote(store, entry)
        assert _lookup(store, LEGACY_SOURCE, candidate_id) == claim.origin


def test_failed_and_duplicate_inserts_leave_no_orphan_origin(tmp_path):
    rival = Claim(engine="deterministic", engine_version="2")
    with closing(_store(tmp_path / "control")) as store:
        rival_digest = _stage(store, rival).source_digest

    data = tmp_path / "graph"
    with closing(_store(data)) as store:
        assert extractors.stage_candidates(store, rival.extraction(), ttl_days=0) == []
        assert store.list_capture_candidates(limit=10) == []
        assert _lookup(store, rival_digest) is None

        first = _stage(store, Claim())
        assert first.source_digest != rival_digest
        assert extractors.stage_candidates(store, rival.extraction()) == [first.candidate_id]
        assert _lookup(store, first.source_digest) == first.claim.origin
        assert _lookup(store, rival_digest) is None

        # A rejected receipt and a new proposal can still share a source.
        rejected = store.reject_capture_candidate(
            first.candidate_id, reviewed_by="reviewer", disposition_code="not_supported",
        )
        assert rejected["status"] == "rejected"
        retry = _stage(store, first.claim)
        assert retry.candidate_id != first.candidate_id
        assert retry.source_digest == first.source_digest

    with closing(_store(data)) as store:
        assert store.erase_capture_candidate(first.candidate_id) is True
        assert _lookup(store, first.source_digest, first.candidate_id) is None
        assert _lookup(store, retry.source_digest, retry.candidate_id) == first.claim.origin
        assert store.erase_capture_candidate(retry.candidate_id) is True

    with closing(_store(data)) as store:
        assert _lookup(store, first.source_digest) is None
        replacement = _stage(store, rival)
        assert replacement.candidate_id != first.candidate_id
        assert replacement.source_digest == rival_digest
        assert _lookup(store, rival_digest) == rival.origin


def test_mixed_batch_preserves_the_first_proposer_of_each_item(tmp_path):
    concept = Claim(
        title="Plot B", content="bloom lilás stem", engine="deterministic", engine_version="2",
    )
    decision = concept.model_copy(update={"title": "Plot C", "content": "Count each bloom"})
    question = concept.model_copy(update={"title": "Plot D?", "content": "First bloom date"})
    with closing(_store(tmp_path)) as store:
        first = _stage(store, Claim())
        batch = extractors.ExtractionResult(
            concepts=[{"title": c.title, "content": c.content} for c in (concept, first.claim)],
            decisions=[{"title": decision.title, "content": decision.content}],
            questions=[{"question": question.title, "context": question.content}],
            engine=concept.engine, engine_version=concept.engine_version,
        )
        ids = extractors.stage_candidates(store, batch, source="field notes")
        assert len(ids) == len(set(ids)) == 4
        assert first.candidate_id in ids

    with closing(_store(tmp_path)) as store:
        expected = {
            first.claim.title: (first.claim, "concept"),
            concept.title: (concept, "concept"),
            decision.title: (decision, "decision"),
            question.title: (question, "question"),
        }
        candidates = [store.get_capture_candidate(cid) for cid in ids]
        assert {c["title"] for c in candidates} == set(expected)
        assert store.fts_search("bloom") == []
        for candidate in candidates:
            cid, digest = candidate["id"], candidate["source_digest"]
            claim, kind = expected[candidate["title"]]
            entry = _pending_entry(store, claim, cid)
            assert candidate["node_type"] == kind
            assert _candidate_origin(candidate) == claim.origin
            assert _lookup(store, digest, cid) == claim.origin
            if cid != first.candidate_id:
                assert digest != first.source_digest
                assert _lookup(store, first.source_digest, cid) is None
                assert _lookup(store, digest, first.candidate_id) is None
            node = _review_and_promote(store, entry)
            assert node["type"] == kind


@pytest.mark.parametrize("engine, version", [("keyword", "1"), ("keyword", "2"), ("llm", "1")])
@pytest.mark.parametrize("method", ["field comparison", "manual inspection"])
def test_cli_promotes_exact_claim_independently_of_method(tmp_path, engine, version, method):
    data = tmp_path / "graph"
    claim = Claim(engine=engine, engine_version=version, method=method)
    with closing(_store(data)) as store:
        entry = _stage(store, claim)
        assert extractors.stage_candidates(store, claim.extraction()) == [entry.candidate_id]
        assert store.fts_search("bloom") == []

    shown = _cli_review(data, entry)
    # A second engine cannot take over the proposal between show and accept.
    rival = claim.model_copy(update={"engine": "deterministic", "engine_version": "3.5"})
    with closing(_store(data)) as store:
        assert extractors.stage_candidates(store, rival.extraction()) == [entry.candidate_id]
        assert store.fts_search("bloom") == []
    promoted = _cli_accept(data, entry)
    node = _cli_json(data, "show", entry.node_id)
    _check_node(node, entry)
    hits = _cli_json(data, "search", "bloom")
    assert [(row["id"], row["title"], row["content_preview"]) for row in hits] == [
        (entry.node_id, claim.title, claim.content)
    ]
    _check_review(shown, entry)
    assert _node_origin(promoted) == claim.origin
    assert _node_origin(node) == claim.origin
    assert _proposing_agents(promoted, claim)
    assert _proposing_agents(node, claim) == _proposing_agents(promoted, claim)
    with closing(_store(data)) as store:
        assert _lookup(store, entry.source_digest, entry.candidate_id) == claim.origin
        assert _lookup(store, entry.source_digest) == claim.origin


@pytest.mark.parametrize("manual_first", [True, False], ids=["manual-first", "extracted-first"])
def test_cli_shared_digest_does_not_attribute_an_unrelated_proposal(tmp_path, manual_first):
    data = tmp_path / "graph"
    with closing(_store(data)) as store:
        extracted = _stage(store, Claim(title="Carre\u0301 A", content="bloom rose\u0301 bud"))
    digest = extracted.source_digest
    manual = Claim(title="Carré B", content="bloom lilás stem", engine=None, engine_version="")
    created = _cli_json(data, "candidate", "create", payload={
        "title": manual.title, "content": manual.content, "source_digest": digest,
    })
    assert created["status"] == "pending" and created["id"] != extracted.candidate_id
    assert created["payload_digest"] != extracted.payload_digest
    unrelated = Entry(
        claim=manual, candidate_id=created["id"], source_digest=digest,
        payload_digest=created["payload_digest"],
    )
    order = (unrelated, extracted) if manual_first else (extracted, unrelated)
    with closing(_store(data)) as store:
        pending = [_lookup(store, digest, entry.candidate_id) for entry in order]
        assert store.fts_search("bloom") == []

    # Hold both reviews before accepting either, then vary only the order.
    reviews = {e.candidate_id: _cli_review(data, e) for e in (extracted, unrelated)}
    promoted = {e.candidate_id: _cli_accept(data, e) for e in order}
    hits = _cli_json(data, "search", "bloom")
    assert sorted((row["id"], row["title"], row["content_preview"]) for row in hits) == sorted(
        (entry.node_id, entry.claim.title, entry.claim.content) for entry in order
    )
    for entry in order:
        _check_review(reviews[entry.candidate_id], entry)
        assert _node_origin(promoted[entry.candidate_id]) == entry.claim.origin
    assert not _proposing_agents(promoted[unrelated.candidate_id], manual)
    assert pending == [entry.claim.origin for entry in order]
    with closing(_store(data)) as store:
        for entry in order:
            assert _lookup(store, digest, entry.candidate_id) == entry.claim.origin
            assert _node_origin(store.get_node(entry.node_id)) == entry.claim.origin
        assert store.erase_capture_candidate(unrelated.candidate_id) is True
        assert _lookup(store, digest, extracted.candidate_id) == extracted.claim.origin


def test_mcp_candidate_show_returns_the_same_proposal_and_review_token(tmp_path, monkeypatch):
    pytest.importorskip("mcp", reason="The MCP extra is installed in CI")
    from kindex import mcp_server

    data = tmp_path / "graph"
    with closing(_store(data)) as store:
        entry = _stage(store, Claim(engine_version="2", reviewer="observer"))
    cli_review = _cli_review(data, entry)
    _check_review(cli_review, entry)
    with closing(_store(data)) as store:
        monkeypatch.setattr(mcp_server, "_store", store)
        monkeypatch.setattr(mcp_server, "_config", store.config)
        shown = mcp_server.candidate_show(entry.candidate_id)
        if isinstance(shown, str):
            shown = json.loads(shown)
        _check_review(shown, entry)
        assert store.fts_search("bloom") == []
        receipt = mcp_server.candidate_accept(
            entry.candidate_id, review_token=shown["review_token"],
            reviewed_by=entry.claim.reviewer, prov_method=entry.claim.method,
        )
        if isinstance(receipt, str):
            receipt = json.loads(receipt)
        _record_acceptance(entry, receipt)
        node = store.get_node(entry.node_id)
        _check_node(node, entry)
        assert _node_origin(node) == entry.claim.origin
        assert [row["id"] for row in store.fts_search("bloom")] == [entry.node_id]


def test_plain_review_keeps_the_existing_display_and_token(tmp_path):
    data = tmp_path / "graph"
    claim = Claim(title="Carré A", content="bloom rose\u0301 bud", engine_version="trial-7")
    with closing(_store(data)) as store:
        entry = _stage(store, claim)
        token = store.candidate_review_token(entry.candidate_id)
    lines = _cli(data, "candidate", "show", entry.candidate_id).stdout.splitlines()
    assert f"Title: {claim.title}" in lines
    assert claim.content in lines
    assert f"Source digest: {entry.source_digest}" in lines
    assert f"Review token: {token}" in lines
    assert not any(
        line.lower().startswith(("engine:", "engine version:", "engine_version:"))
        for line in lines
    )


def test_compact_hook_still_quarantines_transcript_claims_without_inferred_origin(tmp_path):
    data = tmp_path / "graph"
    with closing(_store(data)) as store:
        staged = _stage(store, Claim())
    transcript = tmp_path / "transcript.jsonl"
    observation = "the violet seed tray needs a second layer of shade during the afternoon"
    transcript.write_text(json.dumps({
        "type": "assistant",
        "message": {"role": "assistant", "content": [
            {"type": "text", "text": f"We learned that {observation}."},
        ]},
    }) + "\n", encoding="utf-8")
    _cli(data, "compact-hook", payload={
        "session_id": "garden-check", "cwd": str(tmp_path), "hook_event_name": "PreCompact",
        "trigger": "auto", "transcript_path": str(transcript),
    })
    with closing(_store(data)) as store:
        pending = store.list_capture_candidates(status="pending", limit=10)
        assert staged.candidate_id in [row["id"] for row in pending]
        (hook_id,) = [row["id"] for row in pending if row["id"] != staged.candidate_id]
        candidate = store.get_capture_candidate(hook_id)
        assert "violet seed tray" in candidate["title"]
        assert candidate["content"] == observation
        assert _candidate_origin(candidate) is None
        assert store.all_nodes(limit=10) == []
        assert store.fts_search("violet") == []


def test_manual_resubmission_after_rejection_cannot_inherit_the_old_origin(tmp_path):
    """Even the same source and payload can describe two different proposals."""
    with closing(_store(tmp_path)) as store:
        original = _stage(store, Claim())
        rejected = store.reject_capture_candidate(
            original.candidate_id, reviewed_by="reviewer", disposition_code="not_supported",
        )
        assert rejected["status"] == "rejected"
        manual = original.claim.model_copy(update={"engine": None, "engine_version": ""})
        new_id = store.add_capture_candidate(
            title=manual.title, content=manual.content, source_digest=original.source_digest,
        )
        assert new_id != original.candidate_id
        entry = _pending_entry(store, manual, new_id)
        assert entry.payload_digest == original.payload_digest
        assert entry.source_digest == original.source_digest
        assert _candidate_origin(store.get_capture_candidate(new_id)) is None
        assert _lookup(store, entry.source_digest, new_id) is None
    with closing(_store(tmp_path)) as store:
        _review_and_promote(store, entry)
        assert _lookup(store, entry.source_digest, new_id) is None


def _migration_snapshots():
    state = Path(os.environ["XDG_STATE_HOME"])
    return set(state.glob("kindex/snapshots/*/migrations/*.sqlite3"))


def test_zero_day_ttl_rejected_before_any_capture_or_snapshot(tmp_path):
    data = tmp_path / "graph"
    claim = Claim()
    with closing(_store(data)) as store:
        schema = store.get_meta("schema_version")
        assert extractors.stage_candidates(store, claim.extraction(), ttl_days=0) == []
        assert store.list_capture_candidates(limit=10) == []
    result = _cli(data, "candidate", "create", "--json", expected_exit=2, payload={
        "title": claim.title, "content": claim.content, "source_digest": LEGACY_SOURCE,
        "ttl_days": 0,
    })
    assert "invalid_input" in result.stderr
    with closing(_store(data)) as store:
        assert store.list_capture_candidates(limit=10) == []
        assert store.all_nodes(limit=10) == []
        assert store.get_meta("schema_version") == schema
    assert not _migration_snapshots()


def test_first_new_extraction_takes_one_recoverable_pre_change_snapshot(tmp_path):
    data = tmp_path / "graph"
    claim = Claim()
    with closing(_store(data)) as store:
        schema = store.get_meta("schema_version")
        db_name = store.db_path.name
        old_node = store.add_node("Trellis", content="Prior observation")
        manual_id = store.add_capture_candidate(
            title=claim.title, content=claim.content, source_digest=LEGACY_SOURCE,
        )
        before = store.get_capture_candidate(manual_id)
        invalid = Claim(title="Empty tray", content="bloom unopened")
        assert extractors.stage_candidates(store, invalid.extraction(), ttl_days=0) == []
        assert extractors.stage_candidates(store, claim.extraction()) == [manual_id]
        assert store.get_capture_candidate(manual_id) == before
        assert not _migration_snapshots()

    with closing(_store(data)) as store:
        fresh = _stage(store, Claim(title="Plot B", content="bloom lilás stem"))
        snapshots = _migration_snapshots()
        assert len(snapshots) == 1
        upgraded_schema = store.get_meta("schema_version")
        assert store.get_node(old_node)["content"] == "Prior observation"
        manual = store.get_capture_candidate(manual_id)
        assert {key: manual[key] for key in before} == before
        assert _candidate_origin(manual) is None
        assert _lookup(store, LEGACY_SOURCE, manual_id) is None
        assert _lookup(store, fresh.source_digest, fresh.candidate_id) == fresh.claim.origin

    with closing(_store(data)) as store:
        assert extractors.stage_candidates(store, fresh.claim.extraction()) == [fresh.candidate_id]
        _stage(store, Claim(title="Plot C", content="bloom violet leaf"))
        assert store.get_meta("schema_version") == upgraded_schema
        assert _candidate_origin(store.get_capture_candidate(manual_id)) is None
        reopened = store.get_capture_candidate(fresh.candidate_id)
        assert _candidate_origin(reopened) == fresh.claim.origin
    assert _migration_snapshots() == snapshots

    # Exercise the documented recovery path without touching the live database.
    restored = tmp_path / "restored"
    restored.mkdir()
    (snapshot,) = snapshots
    shutil.copyfile(snapshot, restored / db_name)
    with closing(_store(restored)) as store:
        assert store.get_meta("schema_version") == schema
        assert store.get_node(old_node)["content"] == "Prior observation"
        assert store.get_capture_candidate(manual_id) == before
        assert store.get_capture_candidate(fresh.candidate_id) is None
        # A pre-migration copy must still perform its own first migration.
        assert _migration_snapshots() == snapshots
        retry = _stage(store, fresh.claim)
        assert retry.source_digest == fresh.source_digest
        assert len(_migration_snapshots() - snapshots) == 1


def test_unavailable_snapshot_leaves_proposal_unstaged_and_retryable(tmp_path, monkeypatch):
    data = tmp_path / "graph"
    blocked = tmp_path / "not-a-directory"
    blocked.write_text("occupied", encoding="utf-8")
    claim = Claim()
    with closing(_store(data)) as store:
        schema = store.get_meta("schema_version")
        old_node = store.add_node("Seed tray", content="Prior observation")
    with monkeypatch.context() as patch:
        patch.setenv("XDG_STATE_HOME", str(blocked))
        with closing(_store(data)) as store:
            assert store.get_node(old_node)["content"] == "Prior observation"
            try:
                ids = extractors.stage_candidates(store, claim.extraction())
            except (SchemaMigrationError, OSError):
                # A refusal may surface directly or as an empty batch.
                pass
            else:
                assert ids == []
            assert store.list_capture_candidates(limit=10) == []
            assert store.fts_search("bloom") == []
    with closing(_store(data)) as store:
        assert store.get_meta("schema_version") == schema
        assert store.get_node(old_node)["content"] == "Prior observation"
        assert store.list_capture_candidates(limit=10) == []
        entry = _stage(store, claim)
        assert len(_migration_snapshots()) == 1
        assert _lookup(store, entry.source_digest, entry.candidate_id) == claim.origin


def test_concurrent_first_submissions_keep_one_coherent_proposal(tmp_path):
    data = tmp_path / "graph"
    with closing(_store(data)) as store:
        assert store.list_capture_candidates(limit=10) == []

    # The retained TTL identifies the winning submission independently of its origin.
    proposals = {2: Claim(), 5: Claim(engine="deterministic", engine_version="2")}
    ready = Barrier(2)

    def submit(days):
        with closing(_store(data)) as store:
            assert store.list_capture_candidates(limit=10) == []
            ready.wait(timeout=10)
            return extractors.stage_candidates(store, proposals[days].extraction(), ttl_days=days)

    with ThreadPoolExecutor(max_workers=2) as pool:
        left, right = pool.map(submit, proposals)
    assert left == right and len(left) == 1
    with closing(_store(data)) as store:
        (candidate,) = store.list_capture_candidates(status="pending", limit=10)
        assert candidate["id"] == left[0]
        start = datetime.fromisoformat(candidate["created_at"].replace("Z", "+00:00"))
        end = datetime.fromisoformat(candidate["expires_at"].replace("Z", "+00:00"))
        (winner,) = [
            claim for days, claim in proposals.items() if end - start == timedelta(days=days)
        ]
        entry = _pending_entry(store, winner, left[0])
        _check_single_source(store, entry)
        _review_and_promote(store, entry)
        assert [row["id"] for row in store.fts_search("bloom")] == [entry.node_id]
    assert len(_migration_snapshots()) == 1


def _promote_and_erase(source, claim):
    with closing(_store(source)) as store:
        entry = _stage(store, claim)
        entry.token = store.candidate_review_token(entry.candidate_id)
        _accept(store, entry)
        assert store.erase_capture_candidate(entry.candidate_id) is True
    return entry


@pytest.mark.parametrize("claim, edit_reason", [
    pytest.param(Claim(engine="deterministic", engine_version="2"), False, id="original-reason"),
    pytest.param(Claim(engine_version="1"), True, id="edited-keyword-1"),
    pytest.param(Claim(engine_version="2"), True, id="edited-keyword-2"),
])
def test_private_transfer_preserves_origin_without_receipt(tmp_path, claim, edit_reason):
    source, target = tmp_path / "source", tmp_path / "target"
    promoted = _promote_and_erase(source, claim)
    with closing(_store(source)) as store:
        assert store.get_capture_candidate(promoted.candidate_id) is None
        original = store.get_node(promoted.node_id)
        _check_node(original, promoted)
        proposers = _proposing_agents(original, claim)
        reason = original["prov_why"]
        if edit_reason:
            reason = "Second field check"
            store.update_node(promoted.node_id, prov_why=reason)
        edited = store.get_node(promoted.node_id)
        assert edited["prov_why"] == reason
        assert _proposing_agents(edited, claim) == proposers
        after_edit = _lookup(store, promoted.source_digest)

    with closing(_store(target)) as store:
        before_import = _lookup(store, promoted.source_digest)
        assert store.fts_search("bloom") == []

    transfer = tmp_path / "graph.json"
    raw = _cli(source, "export", "--audience", "private", "--format", "json").stdout
    transfer.write_text(raw, encoding="utf-8")
    (exported,) = [row for row in json.loads(raw) if row["id"] == promoted.node_id]
    _cli(target, "import", str(transfer))
    with closing(_store(target)) as store:
        assert store.get_capture_candidate(promoted.candidate_id) is None
        imported = store.get_node(promoted.node_id)
        for node in (exported, imported):
            assert (node["title"], node["content"]) == (claim.title, claim.content)
            assert node["prov_source"] == promoted.source_digest
            assert node["prov_why"] == reason
            assert _proposing_agents(node, claim) == proposers
        for rows in (
            store.fts_search("bloom"),
            hybrid_search(store, "bloom", use_vectors=False, expand_graph=False),
        ):
            assert [(r["id"], r["title"], r["content"]) for r in rows] == [
                (promoted.node_id, claim.title, claim.content)
            ]
        assert proposers, "private transfer retained only the reviewer"
        assert _node_origin(edited) == claim.origin
        assert after_edit == claim.origin
        assert before_import is None
        assert _lookup(store, promoted.source_digest) == claim.origin


def test_origin_survives_reason_edits_and_notes_without_receipt(tmp_path):
    source = tmp_path / "source"
    promoted = _promote_and_erase(source, Claim(engine="deterministic", engine_version="2"))
    with closing(_store(source)) as store:
        assert store.get_capture_candidate(promoted.candidate_id) is None
        store.update_node(promoted.node_id, prov_why="Second field check")
        after_edit = _lookup(store, promoted.source_digest)
        store.edit_node(promoted.node_id, append="New bud observed")
    with closing(_store(source)) as store:
        node = store.get_node(promoted.node_id)
        assert "Second field check" in node["prov_why"]
        assert "New bud observed" in node["content"]
        assert _node_origin(node) == promoted.claim.origin
        assert after_edit == promoted.claim.origin
        assert _lookup(store, promoted.source_digest) == promoted.claim.origin


def _actions(rng, seed):
    """Five pairs, ten actions each. Hold the first review across unrelated writes."""
    for pair in range(5):
        left, right = 2 * pair, 2 * pair + 1
        yield "stage", left
        yield "review", left
        yield "stage", right
        middle = [("repeat", right), ("compete", left), ("review", right), ("reopen", None)]
        if pair:
            rng.shuffle(middle)
        yield from middle
        if (seed + pair) % 2:
            left, right = right, left
        yield "accept", left
        yield "accept", right
        yield "reopen", None


def _check_ledger(store, ledger, step, mismatches):
    for status in ("pending", "accepted"):
        expected_ids = sorted(e.candidate_id for e in ledger.values() if e.status == status)
        receipts = store.list_capture_candidates(status=status, limit=50)
        assert sorted(row["id"] for row in receipts) == expected_ids
    # Keep multiplicity and ignore ranking. Some accepted claims are distractors.
    accepted = sorted(
        (e.node_id, e.claim.title, e.claim.content) for e in ledger.values() if e.node_id
    )
    nodes = store.all_nodes(limit=50)
    assert sorted((r["id"], r["title"], r["content"]) for r in nodes) == accepted
    for term in ("bloom", "sprout"):
        expected = [row for row in accepted if term in row[2].split()]
        for rows in (
            store.fts_search(term, limit=50),
            hybrid_search(store, term, top_k=50, use_vectors=False, expand_graph=False),
        ):
            assert sorted((r["id"], r["title"], r["content"]) for r in rows) == expected

    for entry in ledger.values():
        claim = entry.claim
        receipt = store.get_capture_candidate(entry.candidate_id)
        assert receipt["status"] == entry.status
        assert receipt["source_digest"] == entry.source_digest
        assert receipt["payload_digest"] == entry.payload_digest
        assert receipt["created_node_id"] == entry.node_id
        if entry.node_id is None:
            assert (receipt["title"], receipt["content"]) == (claim.title, claim.content)
            observed = _candidate_origin(receipt)
            if observed != claim.origin:
                mismatches.setdefault("candidate", (step, claim.origin, observed))
        else:
            assert receipt["reviewed_by"] == claim.reviewer
            assert receipt["review_method"] == claim.method
            assert receipt["title"] is None and receipt["content"] is None
            node = store.get_node(entry.node_id)
            _check_node(node, entry)
            observed = _node_origin(node)
            if observed != claim.origin:
                mismatches.setdefault("node", (step, claim.origin, observed))
        observed = _lookup(store, entry.source_digest, entry.candidate_id)
        if observed != claim.origin:
            mismatches.setdefault(entry.status, (step, claim.origin, observed))
        by_source = _lookup(store, entry.source_digest)
        if by_source != claim.origin:
            mismatches.setdefault("source", (step, claim.origin, by_source))


@pytest.mark.parametrize("seed", range(10))
def test_capture_review_sequence(tmp_path, seed):
    rng = random.Random(seed)
    # The same opening pair is accepted in both orders across independent stores.
    claims = [Claim(), Claim(title="Plot B", content="bloom lilás stem", engine_version="2")]
    for index in range(2, 10):
        term = "sprout" if index % 3 == 2 else "bloom"
        word = rng.choice(["rosé", "pétale", "café", "rose\u0301"])
        claims.append(Claim(
            title=f"Carré {index}",
            content=f"{term} {word} bud {index}",
            engine=rng.choice(["keyword", "deterministic", "llm"]),
            engine_version=rng.choice(["1", "2", "3.5"]),
            reviewer=rng.choice(["reviewer", "observer"]),
            method=rng.choice(["manual inspection", "field comparison"]),
        ))
    ledger = {}
    mismatches = {}
    store = _store(tmp_path)
    try:
        for step, (action, index) in enumerate(_actions(rng, seed), 1):
            if action == "stage":
                ledger[index] = _stage(store, claims[index])
            elif action == "review":
                entry = ledger[index]
                entry.token = store.candidate_review_token(entry.candidate_id)
                assert entry.token
            elif action in ("repeat", "compete"):
                claim = claims[index]
                if action == "compete":
                    rival_version = "2" if claim.engine_version == "1" else "1"
                    claim = claim.model_copy(update={"engine_version": rival_version})
                assert extractors.stage_candidates(store, claim.extraction()) == [
                    ledger[index].candidate_id
                ]
            elif action == "accept":
                _accept(store, ledger[index])
            elif action == "reopen":
                store.close()
                store = _store(tmp_path)
            else:
                pytest.fail(f"Unexpected action {action}")
            _check_ledger(store, ledger, step, mismatches)
    finally:
        store.close()
    assert step == 50
    assert len(ledger) == 10 and all(entry.node_id for entry in ledger.values())
    # Report the first loss at each boundary, even if they all lose attribution.
    assert not mismatches
