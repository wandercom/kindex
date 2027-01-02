"""Extractor attribution belongs to the first live proposal, independent of review."""

import hashlib
import json
import logging
import os
import random
import shutil
import sqlite3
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
from kindex.proposal_replay import replay_proposal
from kindex.query_context import open_query_store
from kindex.retrieve import hybrid_search
from kindex.store import SchemaMigrationError, Store


# An input for manual capture only. Extractor references are always opaque.
MANUAL_SOURCE = hashlib.sha256(b"Independent seed tray notes").hexdigest()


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
    """The claim comes from the test. Keep the first receipt and review binding."""

    claim: Claim
    candidate_id: str
    source_digest: str
    payload_digest: str
    created_at: str
    expires_at: str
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


def _stage_manual(store, claim, source_digest=MANUAL_SOURCE):
    manual = claim.model_copy(update={"engine": None, "engine_version": ""})
    candidate_id = store.add_capture_candidate(
        title=manual.title, content=manual.content, source_digest=source_digest,
    )
    entry = _pending_entry(store, manual, candidate_id)
    assert entry.source_digest == source_digest
    return entry


def _pending_entry(store, claim, candidate_id):
    assert isinstance(candidate_id, str) and candidate_id
    shown = store.get_capture_candidate(candidate_id)
    assert shown["id"] == candidate_id and shown["status"] == "pending"
    assert (shown["title"], shown["content"]) == (claim.title, claim.content)
    assert shown["source_digest"] and shown["payload_digest"]
    return Entry(
        claim=claim, candidate_id=candidate_id,
        source_digest=shown["source_digest"], payload_digest=shown["payload_digest"],
        created_at=shown["created_at"], expires_at=shown["expires_at"],
    )


def _candidate_origin(candidate):
    """Read the public display fields independently of the decoder."""
    pair = candidate.get("engine"), candidate.get("engine_version")
    return None if pair == (None, None) else pair


def _check_evidence(candidate, entry):
    assert _candidate_origin(candidate) == entry.claim.origin
    origin = extractors.ExtractorOrigin.from_candidate(candidate)
    if entry.claim.engine is None:
        assert origin is None
    else:
        assert origin is not None
        assert (origin.engine, origin.engine_version) == entry.claim.origin
        assert origin.source_digest(entry.claim.title, entry.claim.content) == entry.source_digest


def _check_review(shown, entry):
    assert shown["id"] == entry.candidate_id and shown["status"] == "pending"
    assert (shown["title"], shown["content"]) == (entry.claim.title, entry.claim.content)
    assert shown["source_digest"] == entry.source_digest
    assert shown["payload_digest"] == entry.payload_digest
    assert (shown["created_at"], shown["expires_at"]) == (entry.created_at, entry.expires_at)
    assert entry.token and shown["review_token"] == entry.token
    assert _candidate_origin(shown) == entry.claim.origin


def _record_acceptance(entry, receipt):
    assert receipt["status"] == "accepted"
    assert receipt["id"] == entry.candidate_id
    assert receipt["source_digest"] == entry.source_digest
    assert receipt["payload_digest"] == entry.payload_digest
    assert (receipt["created_at"], receipt["expires_at"]) == (entry.created_at, entry.expires_at)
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
    candidate = store.get_capture_candidate(entry.candidate_id)
    _check_evidence(candidate, entry)
    assert _lookup(store, entry.source_digest, entry.candidate_id) == claim.origin
    origin = extractors.get_extractor_origin(store, entry.source_digest)
    assert origin is not None
    assert (origin.engine, origin.engine_version) == claim.origin
    assert origin.source_digest(claim.title, claim.content) == entry.source_digest
    return origin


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
    assert len(_proposing_agents(node, entry.claim)) == (0 if entry.claim.engine is None else 1)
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


def _cli_json(data, *args):
    return json.loads(_cli(data, *args, "--json").stdout)


def _check_cli_quarantine(data):
    result = _cli(data, "search", "bloom", "--json")
    if result.stdout.strip():
        assert json.loads(result.stdout) == []
    else:
        # The CLI also reports an empty search on stderr with success status.
        assert result.stderr.strip() == "No results."


def _cli_review(data, entry):
    shown = _cli_json(data, "candidate", "show", entry.candidate_id)
    entry.token = shown["review_token"]
    assert entry.token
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
        Claim(reviewer="observer", method="manual inspection"), Claim(engine_version=""),
    ]
    entries = []
    for index, claim in enumerate(claims):
        with closing(_store(tmp_path / str(index))) as store:
            entries.append(_stage(store, claim))

    first, second, other, repeat, unversioned = (entry.source_digest for entry in entries)
    assert first != second
    assert len({first, second, other, unversioned}) == 4
    assert first == repeat
    assert len({entry.payload_digest for entry in entries}) == 1
    for index, entry in enumerate(entries):
        with closing(_store(tmp_path / str(index))) as store:
            origin = _check_single_source(store, entry)
            node = _review_and_promote(store, entry)
            assert _proposing_agents(node, entry.claim) == [origin.actor()]
            assert [row["id"] for row in store.fts_search("bloom")] == [entry.node_id]


def test_omitted_and_empty_versions_keep_the_same_source_reference(tmp_path):
    claim = Claim(engine_version="")
    with closing(_store(tmp_path / "explicit")) as store:
        reference = _stage(store, claim).source_digest
    result = extractors.ExtractionResult(
        concepts=[{"title": claim.title, "content": claim.content}], engine=claim.engine,
    )
    data = tmp_path / "implicit"
    with closing(_store(data)) as store:
        (candidate_id,) = extractors.stage_candidates(store, result)
        entry = _pending_entry(store, claim, candidate_id)
        assert entry.source_digest == reference
        assert extractors.stage_candidates(store, Claim().extraction()) == [candidate_id]
        assert store.get_capture_candidate(candidate_id)["source_digest"] == reference

    with closing(_store(data)) as store:
        _check_single_source(store, entry)
        _review_and_promote(store, entry)
        assert _lookup(store, reference, candidate_id) == claim.origin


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


@pytest.mark.parametrize("claim", [
    pytest.param(Claim(), id="keyword-1"),
    pytest.param(Claim(engine_version="2"), id="keyword-2"),
    pytest.param(Claim(engine="llm", method="manual inspection"), id="llm-1"),
    pytest.param(Claim(
        title="Carré C", content="bloom rose\u0301 bud 🌱", engine="llm",
        engine_version="trial-β.2", reviewer="observer", method="keyword",
    ), id="independent-review-method"),
])
def test_cli_promotes_exact_claim_with_the_original_engine_and_version(tmp_path, claim):
    data = tmp_path / "graph"
    with closing(_store(data)) as store:
        entry = _stage(store, claim)
        assert extractors.stage_candidates(store, claim.extraction()) == [entry.candidate_id]
        assert store.fts_search("bloom") == []

    _check_cli_quarantine(data)
    shown = _cli_review(data, entry)
    # A second engine cannot take over the proposal between show and accept.
    rival = claim.model_copy(update={"engine": "deterministic", "engine_version": "3.5"})
    with closing(_store(data)) as store:
        assert extractors.stage_candidates(store, rival.extraction()) == [entry.candidate_id]
        assert entry.token == store.candidate_review_token(entry.candidate_id)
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
    assert len(_proposing_agents(promoted, claim)) == 1
    assert _proposing_agents(node, claim) == _proposing_agents(promoted, claim)
    with closing(_store(data)) as store:
        assert _lookup(store, entry.source_digest, entry.candidate_id) == claim.origin
        assert _lookup(store, entry.source_digest) == claim.origin


def test_cli_manual_capture_stays_unattributed_in_a_mixed_queue(tmp_path):
    data = tmp_path / "graph"
    claim = Claim(engine=None, engine_version="", reviewer="observer", method="keyword")
    created = json.loads(_cli(data, "candidate", "create", "--json", payload={
        "title": claim.title, "content": claim.content, "source_digest": MANUAL_SOURCE,
        "ttl_days": 5,
    }).stdout)
    assert set(created) == {"id", "status", "payload_digest", "created_at", "expires_at"}
    assert created["status"] == "pending"
    with closing(_store(data)) as store:
        manual = _pending_entry(store, claim, created["id"])
        assert manual.source_digest == MANUAL_SOURCE
        assert created["payload_digest"] == manual.payload_digest
        assert created["created_at"] == manual.created_at
        assert created["expires_at"] == manual.expires_at
    _check_review(_cli_review(data, manual), manual)

    # The reviewer will use an engine name as the method. The first proposal
    # must remain manual even after an extractor submits that same payload.
    with closing(_store(data)) as store:
        rival = claim.model_copy(update={"engine": "keyword", "engine_version": "1"})
        assert extractors.stage_candidates(store, rival.extraction(), ttl_days=1) == [
            manual.candidate_id
        ]
        other = _stage(store, Claim(
            title="Plot B", content="sprout lilás stem", engine_version="2",
        ))
        assert store.candidate_review_token(manual.candidate_id) == manual.token
        assert store.all_nodes(limit=10) == []
    _check_review(_cli_json(data, "candidate", "show", manual.candidate_id), manual)
    promoted = _cli_accept(data, manual)
    displayed = _cli_json(data, "show", manual.node_id)
    for node in (promoted, displayed):
        _check_node(node, manual)
        assert _node_origin(node) is None
        assert not _proposing_agents(node, claim)
    assert [row["id"] for row in _cli_json(data, "search", "bloom")] == [manual.node_id]
    _check_review(_cli_review(data, other), other)
    with closing(_store(data)) as store:
        assert _lookup(store, MANUAL_SOURCE, manual.candidate_id) is None
        _check_single_source(store, other)


def test_cli_stale_review_keeps_the_proposal_for_a_fresh_review(tmp_path):
    data = tmp_path / "graph"
    claim = Claim(engine_version="2", reviewer="observer", method="second inspection")
    with closing(_store(data)) as store:
        existing = store.add_node(claim.title, content="Unopened tray")
        entry = _stage(store, claim)
        before = store.get_capture_candidate(entry.candidate_id)
        entry.token = store.candidate_review_token(entry.candidate_id)
        assert entry.token
        # Removing the collision makes promotion possible but invalidates the held review.
        store.update_node(existing, title="Earlier tray")
        assert store.candidate_review_token(entry.candidate_id) != entry.token
    stale = _cli(
        data, "candidate", "accept", entry.candidate_id, "--review-token", entry.token,
        "--by", claim.reviewer, "--method", claim.method, "--json", expected_exit=0,
    )
    assert "Error: stale_review:" in stale.stderr
    assert not stale.stdout.strip()
    with closing(_store(data)) as store:
        assert store.get_capture_candidate(entry.candidate_id) == before
        assert [row["id"] for row in store.all_nodes(limit=10)] == [existing]
        assert store.fts_search("bloom") == []
        entry.token = store.candidate_review_token(entry.candidate_id)

    promoted = _cli_accept(data, entry)
    assert _candidate_origin(before) == claim.origin
    assert _node_origin(promoted) == claim.origin


@pytest.mark.parametrize("manual_first", [True, False], ids=["manual-first", "extracted-first"])
def test_shared_digest_does_not_attribute_an_unrelated_proposal(tmp_path, manual_first):
    data = tmp_path / "graph"
    with closing(_store(data)) as store:
        extracted = _stage(store, Claim(
            title="Carre\u0301 A", content="bloom rose\u0301 bud", engine="llm",
        ))
        digest = extracted.source_digest
        manual = Claim(title="Carré B", content="bloom lilás stem")
        unrelated = _stage_manual(store, manual, digest)
        assert unrelated.candidate_id != extracted.candidate_id
        assert unrelated.payload_digest != extracted.payload_digest
        order = (unrelated, extracted) if manual_first else (extracted, unrelated)
        # Hold both reviews before accepting either, then vary only the order.
        for entry in (extracted, unrelated):
            entry.token = store.candidate_review_token(entry.candidate_id)
        reviews = [store.get_capture_candidate(e.candidate_id) for e in order]
        pending = [_lookup(store, digest, entry.candidate_id) for entry in order]
        assert store.fts_search("bloom") == []

    with closing(_store(data)) as store:
        for entry in order:
            _accept(store, entry)
    hits = _cli_json(data, "search", "bloom")
    assert sorted((row["id"], row["title"], row["content_preview"]) for row in hits) == sorted(
        (entry.node_id, entry.claim.title, entry.claim.content) for entry in order
    )
    with closing(_store(data)) as store:
        for shown, entry in zip(reviews, order, strict=True):
            node = store.get_node(entry.node_id)
            _check_node(node, entry)
            assert _candidate_origin(shown) == entry.claim.origin
            assert _node_origin(node) == entry.claim.origin
            assert bool(_proposing_agents(node, entry.claim)) == (entry is extracted)
            assert _lookup(store, digest, entry.candidate_id) == entry.claim.origin
            _check_evidence(shown, entry)
        assert pending == [entry.claim.origin for entry in order]
        assert store.erase_capture_candidate(unrelated.candidate_id) is True
        assert _lookup(store, digest, extracted.candidate_id) == extracted.claim.origin


def test_identical_payload_and_source_stay_local_to_the_selected_profile(tmp_path):
    indoor = Config(data_dir=str(tmp_path / "graph-a"), active_profile="indoor")
    outdoor = Config(data_dir=str(tmp_path / "graph-b"), active_profile="outdoor")
    with closing(Store(indoor)) as first, closing(Store(outdoor)) as second:
        extracted = _stage(first, Claim(engine_version="2"))
        manual = _stage_manual(second, extracted.claim, extracted.source_digest)
        assert manual.payload_digest == extracted.payload_digest
        for store, entry in ((first, extracted), (second, manual)):
            entry.token = store.candidate_review_token(entry.candidate_id)
            assert store.fts_search("bloom") == []

    for config, entry in ((outdoor, manual), (indoor, extracted)):
        with closing(Store(config)) as store:
            assert store.get_meta("kin_profile") == config.active_profile
            assert store.db_path.parent == Path(config.data_dir)
            (pending,) = store.list_capture_candidates(limit=10)
            assert pending["id"] == entry.candidate_id
            assert _lookup(store, entry.source_digest) == entry.claim.origin
            _check_evidence(store.get_capture_candidate(entry.candidate_id), entry)
            _accept(store, entry)
        with closing(Store(config)) as store:
            node = store.get_node(entry.node_id)
            _check_node(node, entry)
            assert _node_origin(node) == entry.claim.origin
            assert _lookup(store, entry.source_digest) == entry.claim.origin
            assert [r["id"] for r in store.fts_search("bloom")] == [entry.node_id]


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
        entry = _stage_manual(store, original.claim, original.source_digest)
        assert entry.candidate_id != original.candidate_id
        assert entry.payload_digest == original.payload_digest
        shown = store.get_capture_candidate(entry.candidate_id)
        assert _candidate_origin(shown) is None
        assert _lookup(store, entry.source_digest, entry.candidate_id) is None
        _check_evidence(shown, entry)
    with closing(_store(tmp_path)) as store:
        _review_and_promote(store, entry)
        assert _lookup(store, entry.source_digest, entry.candidate_id) is None


def test_unattributed_duplicate_warns_without_guessing_a_version(tmp_path, caplog, recwarn):
    claim = Claim(engine_version="2")
    with closing(_store(tmp_path / "control")) as store:
        unversioned = _stage(store, Claim(engine_version="")).source_digest

    data = tmp_path / "graph"
    with closing(_store(data)) as store:
        _stage(store, Claim(title="Earlier tray", content="Unopened bud"))
        # A writer without origin support can still submit this same payload.
        entry = _stage_manual(store, claim, unversioned)
        entry.token = store.candidate_review_token(entry.candidate_id)
        before = store.get_capture_candidate(entry.candidate_id)

    with closing(_store(data)) as store:
        caplog.clear()
        recwarn.clear()
        with caplog.at_level(logging.WARNING):
            assert extractors.stage_candidates(store, claim.extraction()) == [entry.candidate_id]
        assert recwarn or any(
            record.levelno >= logging.WARNING and record.getMessage().strip()
            for record in caplog.records
        ), "Restaging an unattributed proposal must warn about the missing origin"
        assert store.get_capture_candidate(entry.candidate_id) == before
        assert store.candidate_review_token(entry.candidate_id) == entry.token
        _check_evidence(before, entry)
        assert _lookup(store, unversioned, entry.candidate_id) is None
        _accept(store, entry)
    with closing(_store(data)) as store:
        node = store.get_node(entry.node_id)
        _check_node(node, entry)
        assert _node_origin(node) is None
        assert not _proposing_agents(node, entry.claim)
        assert [r["id"] for r in store.fts_search("bloom")] == [entry.node_id]


def _prepare_replay(store, entry):
    at = store.get_capture_candidate(entry.candidate_id)["created_at"]
    for node_id, content in (("baseline", "Unopened bud"), ("evidence", entry.claim.content)):
        store.add_node(node_id, content, node_id=node_id, queue_embedding=False)
        store.verify_node(
            node_id, verified_by="observer", prov_method="inspection", verified_at=at,
        )
    return at


def _replay(store, entry, at, **options):
    with closing(open_query_store(store.config)) as reader:
        return replay_proposal(
            reader, candidate_id=entry.candidate_id, target_node_id="baseline",
            evidence_node_ids=["evidence"], evaluation_time=at, replay_id="tray-comparison",
            **options,
        )


def _check_replay(result, entry):
    assert result["outcome"] == "changed"
    assert result["proposed"]["id"] == entry.candidate_id
    assert result["proposed"]["status"] == "pending"
    assert result["proposed"]["matching_evidence_ids"] == ["evidence"]
    assert result["receipt"]
    assert result["receipt"]["source_digest"] == entry.source_digest
    assert result["receipt"]["payload_digest"] == entry.payload_digest
    assert result["receipt"]["sha256"]


@pytest.mark.parametrize("projected", [False, True], ids=["plain", "generated-fields"])
def test_first_extraction_preserves_an_existing_manual_replay_receipt(tmp_path, projected):
    with closing(_store(tmp_path)) as store:
        manual = _stage_manual(store, Claim())
        at = _prepare_replay(store, manual)
        database = store.db_path
        config = store.config

    if projected:
        # Reproduce the older display layout for a manual row. Its virtual
        # columns have no values. No historical origin encoding is needed.
        with closing(sqlite3.connect(database)) as fixture:
            fixture.executescript("""
                ALTER TABLE capture_candidates ADD COLUMN engine TEXT AS (NULL) VIRTUAL;
                ALTER TABLE capture_candidates ADD COLUMN engine_version TEXT AS (NULL) VIRTUAL;
            """)

    # Obtain a receipt on each original layout before the next writer opens.
    with closing(open_query_store(config)) as reader:
        original = reader.get_capture_candidate(manual.candidate_id)
        assert _candidate_origin(original) is None
        token = reader.candidate_review_token(manual.candidate_id)
        replay = _replay(reader, manual, at)
        _check_replay(replay, manual)
    with closing(_store(tmp_path)) as store:
        fresh = _stage(store, Claim(
            title="Plot B", content="bloom lilás stem", engine_version="2",
        ))

    with closing(_store(tmp_path)) as store:
        assert store.get_capture_candidate(manual.candidate_id) == original
        assert store.candidate_review_token(manual.candidate_id) == token
        assert _replay(store, manual, at) == replay
        signature = replay["receipt"]["sha256"]
        assert _replay(store, manual, at, expected_receipt_sha256=signature) == replay
        assert store.get_capture_candidate(fresh.candidate_id)["status"] == "pending"
        assert [r["id"] for r in store.fts_search("bloom")] == ["evidence"]


@pytest.mark.parametrize("first, rival", [("1", "2"), ("2", "1")])
def test_competing_version_cannot_replace_a_reviewed_proposal(tmp_path, first, rival):
    with closing(_store(tmp_path)) as store:
        entry = _stage(store, Claim(engine_version=first))
        at = _prepare_replay(store, entry)
        before = store.get_capture_candidate(entry.candidate_id)
        issued = _replay(store, entry, at)
        _check_replay(issued, entry)
        entry.token = store.candidate_review_token(entry.candidate_id)

    with closing(_store(tmp_path)) as store:
        other = Claim(engine_version=rival)
        assert extractors.stage_candidates(store, other.extraction(), ttl_days=3) == [
            entry.candidate_id
        ]
        assert store.get_capture_candidate(entry.candidate_id) == before
        assert store.candidate_review_token(entry.candidate_id) == entry.token
        assert _replay(store, entry, at) == issued
        signature = issued["receipt"]["sha256"]
        assert _replay(store, entry, at, expected_receipt_sha256=signature) == issued
        _accept(store, entry)

    with closing(_store(tmp_path)) as store:
        assert store.list_capture_candidates(status="pending", limit=10) == []
        node = store.get_node(entry.node_id)
        _check_node(node, entry)
        # The only other match is the independent evidence supplied to replay.
        assert sorted(r["id"] for r in store.fts_search("bloom")) == sorted(
            ["evidence", entry.node_id]
        )
        assert _node_origin(node) == entry.claim.origin
        assert _candidate_origin(before) == entry.claim.origin
        assert _lookup(store, entry.source_digest, entry.candidate_id) == entry.claim.origin


@pytest.mark.parametrize("size", [2, 131_072], ids=["small-version", "oversized-version"])
def test_replay_counts_version_bytes_without_promoting_the_candidate(tmp_path, size):
    with closing(_store(tmp_path)) as store:
        entry = _stage(store, Claim(engine_version="β" * size))
        at = _prepare_replay(store, entry)
        before = store.get_capture_candidate(entry.candidate_id)

    with closing(_store(tmp_path)) as store:
        result = _replay(store, entry, at)
        if size == 131_072:
            # The version alone consumes 256 KiB of UTF-8, before any display text.
            assert result["reason"] == "candidate_limit"
            assert result["receipt"] is None
        else:
            _check_replay(result, entry)
        assert store.get_capture_candidate(entry.candidate_id) == before
        assert [r["id"] for r in store.fts_search("bloom")] == ["evidence"]
        assert _candidate_origin(before) == entry.claim.origin
        _check_evidence(before, entry)


def _migration_snapshots():
    state = Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local" / "state"))
    return set(state.glob("kindex/snapshots/*/migrations/*.sqlite3"))


def _restore_snapshot(snapshot, directory, db_name):
    """Open a standalone recovery copy without the live database or its sidecars."""
    with closing(sqlite3.connect(snapshot.as_uri() + "?mode=ro", uri=True)) as reader:
        assert reader.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
    directory.mkdir()
    shutil.copyfile(snapshot, directory / db_name)
    return _store(directory)


def _schema_revision(database):
    """Check the actual v16 file, including generated columns invisible to table_info."""
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as reader:
        assert reader.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        columns = reader.execute("PRAGMA table_xinfo(capture_candidates)").fetchall()
        assert {row[1] for row in columns} == {
            "id", "title", "content", "node_type", "domains", "connections",
            "source_digest", "payload_digest", "status", "created_at", "updated_at",
            "expires_at", "reviewed_at", "reviewed_by", "review_method",
            "disposition_code", "conflict_ids", "conflict_codes", "created_node_id",
        }
        assert reader.execute(
            "SELECT name FROM sqlite_schema WHERE type='trigger' AND tbl_name='capture_candidates'"
        ).fetchall() == []
        # SQLite increments this on DDL, separately from Kindex's application version.
        return reader.execute("PRAGMA schema_version").fetchone()[0]


@pytest.mark.parametrize("migrate", [True, False], ids=["enabled", "disabled"])
def test_attributed_capture_preserves_the_current_schema(tmp_path, migrate):
    config = Config(data_dir=str(tmp_path / "graph"))
    with closing(Store(config)) as initial:
        assert initial.get_meta("schema_version") == "16"
        database = initial.db_path
    revision = _schema_revision(database)
    assert not _migration_snapshots()

    with (
        closing(Store(config, migrate=migrate)) as writer,
        closing(open_query_store(config)) as reader,
    ):
        # Open the read connection before staging, so reopening cannot mask a
        # connection-dependent display or a missing commit.
        assert reader.list_capture_candidates(limit=10) == []
        entry = _stage(writer, Claim(engine_version="2"))
        original = writer.get_capture_candidate(entry.candidate_id)
        assert reader.get_capture_candidate(entry.candidate_id, strict=True) == original
        entry.token = reader.candidate_review_token(entry.candidate_id)
        pending_origin = _lookup(reader, entry.source_digest, entry.candidate_id)
        assert reader.fts_search("bloom") == []
        assert writer.get_meta("schema_version") == "16"
        assert config.active_profile is None and writer.get_meta("kin_profile") is None
        assert _schema_revision(database) == revision
        snapshots = _migration_snapshots()
        assert len(snapshots) == int(migrate)

    with closing(Store(config, migrate=migrate)) as writer:
        assert writer.get_capture_candidate(entry.candidate_id) == original
        assert writer.candidate_review_token(entry.candidate_id) == entry.token
        _accept(writer, entry)
    with closing(open_query_store(config)) as reader:
        assert reader.get_meta("schema_version") == "16"
        assert _schema_revision(database) == revision
        assert _migration_snapshots() == snapshots
        node = reader.peek_node(entry.node_id)
        _check_node(node, entry)
        assert [r["id"] for r in reader.fts_search("bloom")] == [entry.node_id]
        _check_evidence(original, entry)
        assert pending_origin == entry.claim.origin
        assert _node_origin(node) == entry.claim.origin
        assert _lookup(reader, entry.source_digest, entry.candidate_id) == entry.claim.origin


def test_first_enabled_write_protects_an_earlier_migration_disabled_capture(tmp_path):
    config = Config(data_dir=str(tmp_path / "graph"))
    with closing(Store(config)) as initial:
        assert initial.list_capture_candidates(limit=10) == []
        db_name = initial.db_path.name
    with closing(Store(config, migrate=False)) as writer:
        held = _stage(writer, Claim(engine_version="2"))
        before = writer.get_capture_candidate(held.candidate_id)
        held.token = writer.candidate_review_token(held.candidate_id)
    assert not _migration_snapshots()

    with closing(Store(config)) as writer:
        assert extractors.stage_candidates(writer, Claim().extraction()) == [held.candidate_id]
        assert writer.get_capture_candidate(held.candidate_id) == before
        assert not _migration_snapshots()
        fresh = _stage(writer, Claim(title="Plot B", content="sprout vert"))
        snapshots = _migration_snapshots()
        assert len(snapshots) == 1, "The first new capture with migrations enabled needs a backup"
        assert writer.candidate_review_token(held.candidate_id) == held.token
        _accept(writer, held)

    with closing(Store(config)) as reader:
        _check_single_source(reader, fresh)
        node = reader.get_node(held.node_id)
        _check_node(node, held)
        assert _node_origin(node) == held.claim.origin
        assert [row["id"] for row in reader.fts_search("bloom")] == [held.node_id]
        assert reader.fts_search("sprout") == []

    (snapshot,) = snapshots
    with closing(_restore_snapshot(snapshot, tmp_path / "restored", db_name)) as restored:
        assert restored.get_capture_candidate(held.candidate_id) == before
        assert restored.get_capture_candidate(fresh.candidate_id) is None
        assert restored.fts_search("bloom") == []
        _check_single_source(restored, held)


def test_zero_day_ttl_rejected_before_any_capture_or_snapshot(tmp_path):
    data = tmp_path / "graph"
    claim = Claim()
    with closing(_store(data)) as store:
        schema = store.get_meta("schema_version")
        assert extractors.stage_candidates(store, claim.extraction(), ttl_days=0) == []
        assert store.list_capture_candidates(limit=10) == []
    result = _cli(data, "candidate", "create", "--json", expected_exit=2, payload={
        "title": claim.title, "content": claim.content, "source_digest": MANUAL_SOURCE,
        "ttl_days": 0,
    })
    assert "Error: invalid_input:" in result.stderr
    assert not result.stdout.strip()
    with closing(_store(data)) as store:
        assert store.list_capture_candidates(limit=10) == []
        assert store.all_nodes(limit=10) == []
        assert store.get_meta("schema_version") == schema
    assert not _migration_snapshots()


@pytest.mark.parametrize("state_home", ["xdg", "default"])
def test_first_new_extraction_takes_one_recoverable_pre_change_snapshot(
    tmp_path, monkeypatch, state_home,
):
    if state_home == "default":
        monkeypatch.setenv("HOME", str(tmp_path / "home"))
        monkeypatch.delenv("XDG_STATE_HOME")
    data = tmp_path / "graph"
    claim = Claim()
    with closing(_store(data)) as store:
        schema = store.get_meta("schema_version")
        db_name = store.db_path.name
        old_node = store.add_node("Trellis", content="Prior observation")
        manual_id = store.add_capture_candidate(
            title=claim.title, content=claim.content, source_digest=MANUAL_SOURCE,
        )
        before = store.get_capture_candidate(manual_id)
        invalid = Claim(title="Empty tray", content="bloom unopened")
        assert extractors.stage_candidates(store, invalid.extraction(), ttl_days=0) == []
        assert extractors.stage_candidates(store, Claim(title="").extraction()) == []
        assert extractors.stage_candidates(store, claim.extraction()) == [manual_id]
        assert store.get_capture_candidate(manual_id) == before
        assert not _migration_snapshots()

    with closing(_store(data)) as store:
        fresh = _stage(store, Claim(title="Plot B", content="bloom lilás stem"))
        snapshots = _migration_snapshots()
        assert len(snapshots) == 1
        assert store.get_meta("schema_version") == schema
        assert store.get_node(old_node)["content"] == "Prior observation"
        manual = store.get_capture_candidate(manual_id)
        assert manual == before
        assert _candidate_origin(manual) is None
        assert _lookup(store, MANUAL_SOURCE, manual_id) is None
        first_read = store.get_capture_candidate(fresh.candidate_id)
        _check_single_source(store, fresh)

    with closing(_store(data)) as store:
        reopened = store.get_capture_candidate(fresh.candidate_id)
        assert reopened == first_read
        _check_evidence(reopened, fresh)
        assert extractors.stage_candidates(store, fresh.claim.extraction()) == [fresh.candidate_id]
        assert store.get_capture_candidate(fresh.candidate_id) == first_read
        unrelated = _stage(store, Claim(title="Plot C", content="bloom violet leaf", engine="llm"))
        _check_single_source(store, unrelated)
        assert store.get_meta("schema_version") == schema
        assert store.get_capture_candidate(manual_id) == before
        assert store.get_capture_candidate(fresh.candidate_id) == reopened
        _review_and_promote(store, fresh)
    assert _migration_snapshots() == snapshots

    (snapshot,) = snapshots
    with closing(_restore_snapshot(snapshot, tmp_path / "restored", db_name)) as store:
        assert store.get_meta("schema_version") == schema
        assert store.get_node(old_node)["content"] == "Prior observation"
        assert store.get_capture_candidate(manual_id) == before
        assert store.get_capture_candidate(fresh.candidate_id) is None
        # A restored copy must still protect its own first attributed capture.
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
        _check_single_source(store, entry)
        _review_and_promote(store, entry)
    with closing(_store(data)) as store:
        assert [row["id"] for row in store.fts_search("bloom")] == [entry.node_id]
        assert _node_origin(store.get_node(entry.node_id)) == claim.origin
        assert store.get_node(old_node)["content"] == "Prior observation"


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


def test_private_transfer_preserves_each_proposing_actor_without_receipts(tmp_path):
    source, target = tmp_path / "source", tmp_path / "target"
    claims = [
        Claim(), Claim(title="Plot B", engine_version="2"),
        Claim(title="Plot C", engine="deterministic", engine_version="2"),
    ]
    entries = [_promote_and_erase(source, claim) for claim in claims]
    originals = {}
    with closing(_store(source)) as store:
        for entry in entries:
            assert store.get_capture_candidate(entry.candidate_id) is None
            original = store.get_node(entry.node_id)
            _check_node(original, entry)
            reason = original["prov_why"]
            if entry.claim.engine == "keyword":
                reason = "Second field check"
                store.update_node(entry.node_id, prov_why=reason)
            current = store.get_node(entry.node_id)
            assert current["prov_why"] == reason
            actors = _proposing_agents(original, entry.claim)
            assert _proposing_agents(current, entry.claim) == actors
            originals[entry.node_id] = current
        after_edit = [_lookup(store, e.source_digest) for e in entries]

    with closing(_store(target)) as store:
        before_import = [_lookup(store, e.source_digest) for e in entries]
        assert store.fts_search("bloom") == []

    transfer = tmp_path / "graph.json"
    raw = _cli(source, "export", "--audience", "private", "--format", "json").stdout
    transfer.write_text(raw, encoding="utf-8")
    exported = json.loads(raw)
    assert sorted(r["id"] for r in exported) == sorted(originals)
    _cli(target, "import", str(transfer))
    with closing(_store(target)) as store:
        expected = sorted((e.node_id, e.claim.title, e.claim.content) for e in entries)
        for rows in (
            store.fts_search("bloom"),
            hybrid_search(store, "bloom", use_vectors=False, expand_graph=False),
        ):
            assert sorted((r["id"], r["title"], r["content"]) for r in rows) == expected
        for entry in entries:
            claim = entry.claim
            assert store.get_capture_candidate(entry.candidate_id) is None
            original = originals[entry.node_id]
            proposers = _proposing_agents(original, claim)
            (record,) = [r for r in exported if r["id"] == entry.node_id]
            imported = store.get_node(entry.node_id)
            assert imported["verified_by"] is None
            assert imported["extra"]["imported_verification"]["verified_by"] == claim.reviewer
            for node in (record, imported):
                assert (node["title"], node["content"]) == (claim.title, claim.content)
                assert node["prov_source"] == entry.source_digest
                assert node["prov_why"] == original["prov_why"]
                assert _proposing_agents(node, claim) == proposers
            assert proposers, "private transfer retained only the reviewer"
            assert _node_origin(original) == claim.origin
            assert _lookup(store, entry.source_digest) == claim.origin
        assert after_edit == [e.claim.origin for e in entries]
        assert before_import == [None] * len(entries)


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


def test_manual_node_cannot_inherit_origin_from_quoted_review_notes(tmp_path):
    source, target = tmp_path / "source", tmp_path / "target"
    claim = Claim(engine="deterministic", engine_version="2")
    promoted = _promote_and_erase(source, claim)
    with closing(_store(source)) as store:
        original = store.get_node(promoted.node_id)
        _check_node(original, promoted)
        reason = original["prov_why"]
        actors = _proposing_agents(original, claim)
        assert reason and actors
        assert _lookup(store, promoted.source_digest) == claim.origin

    # Use a separate graph so there is no genuine proposal for the quoted source.
    with closing(_store(target)) as store:
        unrelated = _stage(store, Claim(title="Tray C", content="Unopened bud"))
        manual_id = store.add_node(
            claim.title, content=claim.content, prov_source=promoted.source_digest,
            prov_who=[claim.reviewer], prov_why=reason,
        )

    # Even a verbatim copy of the proposing actor belongs to the notes here.
    for note in [reason, *actors]:
        with closing(_store(target)) as store:
            store.update_node(manual_id, prov_why=note)
        with closing(_store(target)) as store:
            manual = store.get_node(manual_id)
            assert manual["prov_why"] == note
            assert manual["prov_source"] == promoted.source_digest
            assert _node_origin(manual) is None
            assert not _proposing_agents(manual, claim)
            assert _lookup(store, promoted.source_digest) is None
            assert _lookup(store, promoted.source_digest, promoted.candidate_id) is None
            assert _lookup(store, unrelated.source_digest) == unrelated.claim.origin


def _actions(rng, seed):
    """Five pairs, ten actions each. Hold the first review across unrelated writes."""
    for pair in range(5):
        left, right = 2 * pair, 2 * pair + 1
        yield "stage", left
        yield "review", left
        yield "stage", right
        extra = ("other_engine", right) if pair % 2 else ("reopen", None)
        middle = [("repeat", right), ("compete", left), ("review", right), extra]
        if pair:
            rng.shuffle(middle)
        yield from middle
        if (seed + pair) % 2:
            left, right = right, left
        yield "accept", left
        yield "accept", right
        yield "reopen", None


def _check_ledger(store, ledger, step, action, mismatches):
    for status in ("pending", "accepted"):
        expected = sorted(
            (e.candidate_id, e.created_at, e.expires_at)
            for e in ledger.values() if e.status == status
        )
        receipts = store.list_capture_candidates(status=status, limit=50)
        assert sorted((r["id"], r["created_at"], r["expires_at"]) for r in receipts) == expected
        for receipt in receipts:
            assert {"title", "content", "node_type", "domains", "connections"}.isdisjoint(receipt)
    # Keep multiplicity and ignore ranking. Some accepted claims are distractors.
    accepted = sorted(
        (e.node_id, e.claim.title, e.claim.content) for e in ledger.values() if e.node_id
    )
    nodes = store.all_nodes(limit=50)
    assert sorted((r["id"], r["title"], r["content"]) for r in nodes) == accepted
    by_id = {node["id"]: node for node in nodes}
    for term in ("bloom", "sprout"):
        expected = [row for row in accepted if term in row[2].split()]
        rows = store.fts_search(term, limit=50)
        assert sorted((r["id"], r["title"], r["content"]) for r in rows) == expected
        if term == "bloom" or action in ("stage", "accept", "reopen"):
            rows = hybrid_search(store, term, top_k=50, use_vectors=False, expand_graph=False)
            assert sorted((r["id"], r["title"], r["content"]) for r in rows) == expected

    for entry in ledger.values():
        claim = entry.claim
        receipt = store.get_capture_candidate(entry.candidate_id)
        assert receipt["id"] == entry.candidate_id
        assert receipt["status"] == entry.status
        assert receipt["created_at"] == entry.created_at
        assert receipt["expires_at"] == entry.expires_at
        assert receipt["source_digest"] == entry.source_digest
        assert receipt["payload_digest"] == entry.payload_digest
        assert receipt["created_node_id"] == entry.node_id
        if entry.node_id is None:
            assert (receipt["title"], receipt["content"]) == (claim.title, claim.content)
            if entry.token is not None:
                assert store.candidate_review_token(entry.candidate_id) == entry.token
            observed = _candidate_origin(receipt)
            if observed != claim.origin:
                mismatches.setdefault("candidate", (step, claim.origin, observed))
        else:
            assert receipt["reviewed_by"] == claim.reviewer
            assert receipt["review_method"] == claim.method
            assert receipt["title"] is None and receipt["content"] is None
            node = by_id[entry.node_id]
            _check_node(node, entry)
            observed = _node_origin(node)
            if observed != claim.origin:
                mismatches.setdefault("node", (step, claim.origin, observed))
            proposers = _proposing_agents(node, claim)
            if len(proposers) != 1:
                mismatches.setdefault("proposers", (step, claim.origin, proposers))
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
            elif action in ("repeat", "compete", "other_engine"):
                claim = claims[index]
                if action == "compete":
                    rival_version = "2" if claim.engine_version == "1" else "1"
                    claim = claim.model_copy(update={"engine_version": rival_version})
                elif action == "other_engine":
                    rival = "llm" if claim.engine == "keyword" else "keyword"
                    claim = claim.model_copy(update={"engine": rival})
                assert extractors.stage_candidates(store, claim.extraction(), ttl_days=3) == [
                    ledger[index].candidate_id
                ]
            elif action == "accept":
                _accept(store, ledger[index])
            elif action == "reopen":
                store.close()
                store = _store(tmp_path)
            else:
                pytest.fail(f"Unexpected action {action}")
            _check_ledger(store, ledger, step, action, mismatches)
    finally:
        store.close()
    assert step == 50
    assert len(ledger) == 10 and all(entry.node_id for entry in ledger.values())
    # Report the first loss at each boundary, even if they all lose attribution.
    assert not mismatches
