"""Extractor attribution belongs to the first live proposal, independent of review."""

import json
import os
import random
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pytest
from pydantic import BaseModel

from kindex import extractors
from kindex.config import Config
from kindex.retrieve import hybrid_search
from kindex.store import Store


class Claim(BaseModel, frozen=True):
    title: str = "Plot A"
    content: str = "bloom rosé bud"
    engine: str = "keyword"
    engine_version: str = "1"
    method: str = "field comparison"

    @property
    def origin(self):
        return self.engine, self.engine_version

    def extraction(self):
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
    (candidate_id,) = extractors.stage_candidates(store, claim.extraction())
    assert candidate_id
    shown = store.get_capture_candidate(candidate_id)
    assert shown["id"] == candidate_id and shown["status"] == "pending"
    assert (shown["title"], shown["content"]) == (claim.title, claim.content)
    assert shown["source_digest"] and shown["payload_digest"]
    return Entry(
        claim=claim, candidate_id=candidate_id,
        source_digest=shown["source_digest"], payload_digest=shown["payload_digest"],
    )


def _accept(store, entry):
    assert entry.token
    receipt = store.accept_capture_candidate(
        entry.candidate_id, review_token=entry.token,
        reviewed_by="reviewer", prov_method=entry.claim.method,
    )
    assert receipt["status"] == "accepted"
    assert receipt["id"] == entry.candidate_id
    assert receipt["source_digest"] == entry.source_digest
    entry.node_id = receipt["created_node_id"]
    assert entry.node_id


def _lookup(store, digest):
    # Missing lookup is a failure even when the expected answer is None.
    if not hasattr(extractors, "get_extractor_origin"):
        return "missing get_extractor_origin"
    origin = extractors.get_extractor_origin(store, digest)
    return None if origin is None else (origin.engine, origin.engine_version)


def _node_origin(node):
    origin = node["extra"].get("extractor_origin")
    return None if origin is None else (origin["engine"], origin["engine_version"])


def _check_node(node, entry):
    assert node["id"] == entry.node_id
    assert (node["title"], node["content"]) == (entry.claim.title, entry.claim.content)
    assert node["verified_by"] == "reviewer"
    assert node["prov_method"] == entry.claim.method
    assert node["extra"]["capture_candidate_id"] == entry.candidate_id
    assert node["extra"]["payload_digest"] == entry.payload_digest
    assert node["extra"]["redaction_policy"]


def _cli(data, *args):
    result = subprocess.run(
        [sys.executable, "-m", "kindex.cli", *args, "--data-dir", str(data)],
        cwd=data.parent, capture_output=True, encoding="utf-8", timeout=10,
        env={
            "PATH": os.environ["PATH"],
            "HOME": str(data.parent),
            "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src"),
            "PYTHONSAFEPATH": "1",
            "KIN_NO_SCHEDULER_WRITES": "1",
        },
    )
    assert result.returncode == 0, (args, result.stdout, result.stderr)
    return result.stdout


def test_clean_stores_distinguish_engine_and_version(tmp_path):
    claims = [Claim(), Claim(engine_version="2"), Claim(engine="deterministic"), Claim()]
    entries = []
    for index, claim in enumerate(claims):
        with closing(_store(tmp_path / str(index))) as store:
            entries.append(_stage(store, claim))

    first, second, other, repeat = (entry.source_digest for entry in entries)
    assert first != second
    assert first != other
    assert first == repeat
    for index, entry in enumerate(entries):
        with closing(_store(tmp_path / str(index))) as store:
            claim = entry.claim
            origin = extractors.get_extractor_origin(store, entry.source_digest)
            assert origin is not None
            assert (origin.engine, origin.engine_version) == claim.origin
            assert origin.source_digest(claim.title, claim.content) == entry.source_digest


def test_failed_and_duplicate_inserts_leave_no_orphan_origin(tmp_path):
    class DigestSink:
        """Use the proposed source digest as the ID, without storing anything."""

        def add_capture_candidate(self, *, source_digest, **payload):
            return source_digest

    rival = Claim(engine="deterministic", engine_version="2")
    (rival_digest,) = extractors.stage_candidates(DigestSink(), rival.extraction())

    with closing(_store(tmp_path)) as store:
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
        assert retry.source_digest == first.source_digest
        assert store.erase_capture_candidate(first.candidate_id) is True
        assert _lookup(store, retry.source_digest) == first.claim.origin
        assert store.erase_capture_candidate(retry.candidate_id) is True

    with closing(_store(tmp_path)) as store:
        assert _lookup(store, first.source_digest) is None
        replacement = _stage(store, rival)
        assert replacement.candidate_id != first.candidate_id
        assert replacement.source_digest == rival_digest
        assert _lookup(store, rival_digest) == rival.origin


def test_mixed_batch_preserves_the_first_proposer_of_each_item(tmp_path):
    with closing(_store(tmp_path)) as store:
        first = _stage(store, Claim())
        batch = extractors.ExtractionResult(
            concepts=[{"title": "Plot B", "content": "bloom lilás stem"},
                      {"title": "Plot A", "content": "bloom rosé bud"}],
            decisions=[{"title": "Plot C", "content": "Count each bloom"}],
            questions=[{"question": "Plot D?", "context": "First bloom date"}],
            engine="deterministic", engine_version="2",
        )
        ids = extractors.stage_candidates(store, batch)
        assert len(ids) == len(set(ids)) == 4
        assert first.candidate_id in ids

    with closing(_store(tmp_path)) as store:
        expected = {
            "Plot A": ("keyword", "1"),
            "Plot B": ("deterministic", "2"),
            "Plot C": ("deterministic", "2"),
            "Plot D?": ("deterministic", "2"),
        }
        candidates = [store.get_capture_candidate(cid) for cid in ids]
        assert {c["title"]: _lookup(store, c["source_digest"]) for c in candidates} == expected
        assert store.fts_search("bloom") == []


@pytest.mark.parametrize("engine, version", [("keyword", "1"), ("keyword", "2"), ("llm", "1")])
@pytest.mark.parametrize("method", ["field comparison", "manual inspection"])
def test_cli_promotes_exact_claim_independently_of_method(tmp_path, engine, version, method):
    data = tmp_path / "graph"
    claim = Claim(engine=engine, engine_version=version, method=method)
    # Compare closed stores so transient SQLite journals don't count as new storage.
    with closing(_store(data)) as store:
        assert store.list_capture_candidates(limit=1) == []
    initial_files = {path for path in data.rglob("*") if path.is_file()}
    with closing(_store(data)) as store:
        entry = _stage(store, claim)
        token = store.candidate_review_token(entry.candidate_id)
        assert store.fts_search("bloom") == []

    shown = json.loads(_cli(data, "candidate", "show", entry.candidate_id, "--json"))
    assert shown["id"] == entry.candidate_id
    assert (shown["title"], shown["content"]) == (claim.title, claim.content)
    assert shown["source_digest"] == entry.source_digest
    assert token and shown["review_token"] == token
    accepted = json.loads(_cli(
        data, "candidate", "accept", entry.candidate_id, "--review-token", shown["review_token"],
        "--by", "reviewer", "--method", method, "--json",
    ))
    assert accepted["status"] == "accepted"
    assert accepted["id"] == entry.candidate_id
    assert accepted["source_digest"] == entry.source_digest
    entry.node_id = accepted["created_node_id"]
    assert entry.node_id
    assert {path for path in data.rglob("*") if path.is_file()} <= initial_files
    node = json.loads(_cli(data, "show", entry.node_id, "--json"))
    _check_node(node, entry)
    hits = json.loads(_cli(data, "search", "bloom", "--json"))
    assert [(row["id"], row["title"]) for row in hits] == [(entry.node_id, claim.title)]
    assert _node_origin(node) == claim.origin
    with closing(_store(data)) as store:
        assert _lookup(store, shown["source_digest"]) == claim.origin


@pytest.fixture
def promoted(tmp_path):
    claim = Claim(engine="deterministic", engine_version="2")
    with closing(_store(tmp_path / "source")) as store:
        entry = _stage(store, claim)
        entry.token = store.candidate_review_token(entry.candidate_id)
        _accept(store, entry)
        assert store.erase_capture_candidate(entry.candidate_id) is True
    return entry


def test_private_transfer_preserves_origin_without_receipt(tmp_path, promoted):
    source, target = tmp_path / "source", tmp_path / "target"
    with closing(_store(target)) as store:
        before_import = _lookup(store, promoted.source_digest)
    transfer = tmp_path / "graph.json"
    transfer.write_text(
        _cli(source, "export", "--audience", "private", "--format", "json"), encoding="utf-8",
    )
    _cli(target, "import", str(transfer))
    with closing(_store(target)) as store:
        assert store.get_capture_candidate(promoted.candidate_id) is None
        assert store.get_node(promoted.node_id)["content"] == promoted.claim.content
        assert _lookup(store, promoted.source_digest) == promoted.claim.origin
        assert before_import is None


def test_origin_survives_reason_edits_and_notes_without_receipt(tmp_path, promoted):
    source = tmp_path / "source"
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
        else:
            assert receipt["review_method"] == claim.method
            node = store.get_node(entry.node_id)
            _check_node(node, entry)
            observed = _node_origin(node)
            if observed != claim.origin:
                mismatches.setdefault("node", (step, claim.origin, observed))
        observed = _lookup(store, entry.source_digest)
        if observed != claim.origin:
            mismatches.setdefault(receipt["status"], (step, claim.origin, observed))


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
    # Report the first loss at each boundary, even if all three lose attribution.
    assert not mismatches
