"""Exact-ID replay across revisions of a fictional canal map."""
from contextlib import closing
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from random import Random

import pytest

from kindex.config import Config
from kindex.proposal_replay import replay_proposal
from kindex.query_context import open_query_store
from kindex.store import Store


START = datetime(2026, 8, 10, tzinfo=timezone.utc)
LEGENDS = (
    "Canal locks use circles",
    "Canal locks use squares",
    "Canal locks use triangles",
    "Canal locks use diamonds",
)
PROPOSAL = "Canal locks use stars"


def digest(text):
    return sha256(text.encode()).hexdigest()


def verify(store, node_id, at):
    store.verify_node(node_id, verified_by="cartographer", prov_method="map review",
                      verified_at=at)


@pytest.fixture
def canal(tmp_path):
    config = Config(data_dir=str(tmp_path))
    with closing(Store(config)) as store:
        original = store.add_node(
            "Canal legend", LEGENDS[0], node_type="decision",
            prov_source="survey sketch", queue_embedding=False,
        )
        verify(store, original, START.isoformat())
        candidate = store.add_capture_candidate(
            title="Legend correction", content=PROPOSAL, source_digest=digest(PROPOSAL),
            now=START.isoformat(), ttl_days=14,
        )
    return config, original, candidate


def revise(store, ids, at):
    successor = store.supersede_node(
        ids[-1], LEGENDS[len(ids)], actor="editor", reason="new survey",
    )
    verify(store, successor["id"], at)
    ids.append(successor["id"])


def compare(reader, candidate, target, at):
    return replay_proposal(
        reader, candidate_id=candidate, target_node_id=target,
        evidence_node_ids=[target], evaluation_time=at, replay_id="legend-review",
    )


def check_result(result, ids, target):
    current = target == ids[-1]
    assert result["outcome"] == ("changed" if current else "stale")
    assert result["proposed"]["status"] == "pending"
    assert result["proposed"]["body_sha256"] == digest(PROPOSAL)
    assert result["proposed"]["matching_evidence_ids"] == []
    (source,) = result["evidence"]
    for side in (result["baseline"], source):
        assert side["id"] == target
        assert side["body_sha256"] == digest(LEGENDS[ids.index(target)])
        assert side["status"] == ("current" if current else "stale")
    assert result["baseline"]["matching_evidence_ids"] == ([target] if current else [])


def test_replay_original_after_one_replacement(canal):
    config, original, candidate = canal
    ids = [original]
    at = (START + timedelta(days=1)).isoformat()
    with closing(Store(config)) as store:
        revise(store, ids, at)
        with closing(open_query_store(config)) as reader:
            check_result(compare(reader, candidate, original, at), ids, original)
            check_result(compare(reader, candidate, ids[-1], at), ids, ids[-1])


def check_history(store, ids, verified_at):
    assert len(set(ids)) == len(ids)
    for index, node_id in enumerate(ids):
        node = store.peek_node(node_id)
        assert node["content"] == LEGENDS[index]
        assert node["type"] == "decision"
        assert node["verified_by"] == "cartographer"
        assert node["verified_at"] == verified_at[node_id].replace("+00:00", "Z")
        assert node["prov_method"] == "map review"
        assert node["status"] == ("active" if node_id == ids[-1] else "superseded")
        if index:
            assert node["extra"]["supersedes"] == ids[index - 1]
            assert node["prov_source"] == ids[index - 1]
            assert node["prov_who"] == ["editor"]
            assert node["prov_why"] == "new survey"
        else:
            assert node["prov_source"] == "survey sketch"
        if node_id != ids[-1]:
            assert node["extra"]["superseded_by"] == ids[index + 1]
        else:
            assert "superseded_by" not in node["extra"]

    assert {row["id"] for row in store.fts_search("canal")} == {ids[-1]}
    history = store.fts_search("canal", include_archived=True)
    assert {row["id"] for row in history} == set(ids)


@pytest.mark.parametrize("seed", range(10))
def test_week_of_legend_reviews(canal, seed):
    config, original, candidate = canal
    ids = [original]
    verified_at = {original: START.isoformat()}
    rng = Random(seed)
    # Guarantee all transitions, including a reopen after the final revision.
    actions = ["revise"] * 2 + ["note", "reopen", "repeat"] * 3 + ["read"] * 36
    rng.shuffle(actions)
    actions = ["revise", *actions, "reopen", "repeat"]
    store = Store(config)
    try:
        for step, action in enumerate(actions, 1):
            at = (START + timedelta(days=7) * step / len(actions)).isoformat()
            if action == "revise":
                revise(store, ids, at)
                verified_at[ids[-1]] = at
            elif action == "note":
                note = store.add_node(f"Weather {step}", "Light rain", queue_embedding=False)
                assert store.peek_node(note)["content"] == "Light rain"
            elif action == "reopen":
                store.close()
                store = Store(config)
            else:
                target = original if step == len(actions) else rng.choice(ids)
                with closing(open_query_store(config)) as reader:
                    first = compare(reader, candidate, target, at)
                    check_result(first, ids, target)
                    if action == "repeat":
                        # Keep the first reply untouched while editing a later one.
                        expected = deepcopy(first)
                        second = compare(reader, candidate, target, at)
                        assert second == expected
                        second["baseline"]["matching_evidence_ids"].append("local")
                        assert second["proposed"]["matching_evidence_ids"] == []
                        assert first == expected
                        other = original if target == ids[-1] else ids[-1]
                        check_result(compare(reader, candidate, other, at), ids, other)
                        assert first == expected
                        assert compare(reader, candidate, target, at) == expected
                        assert first == expected
            check_history(store, ids, verified_at)
    finally:
        store.close()
