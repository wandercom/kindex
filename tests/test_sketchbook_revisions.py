"""Retained decision spans stay attached to the revision that supplied them."""

import random
from contextlib import closing

import pytest

from kindex.config import Config, bound_root
from kindex.evidence import inspect_evidence, project_evidence, retain_evidence, source_snapshot
from kindex.sessions import start_tag
from kindex.store import Store


@pytest.fixture
def sketchbook(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    config = Config(data_dir=str(tmp_path / "store"))
    config._project_path = project
    with bound_root(tmp_path), closing(Store(config)) as store:
        path = str(project.resolve())
        session = start_tag(store, "revisions", focus="drawing", project_path=path)
        original = store.add_node(
            "Palette", content="A swatch", node_type="decision", tags=["swatch"],
            queue_embedding=False,
        )
        yield store, dict(session_id=session, project_path=path), original


def capture(store, scope, node, letter):
    store.verify_node(node, verified_by="reader", prov_method="comparison")
    snap = source_snapshot(store, node, project_path=scope["project_path"])
    saved = retain_evidence(
        store, **scope, source_ref=snap["source_ref"],
        expected_source_sha256=snap["source_sha256"],
        expected_metadata_sha256=snap["metadata_sha256"],
        start_byte=0, end_byte=1, operation_id=f"capture-{letter}",
    )
    assert saved["record"]["text"].encode() == letter.encode()
    assert saved["record"]["source_ref"]["node_id"] == node
    return saved


@pytest.mark.parametrize("replace", [False, True], ids=["unchanged", "replaced"])
def test_one_byte_decision(sketchbook, replace):
    store, scope, original = sketchbook
    saved = capture(store, scope, original, "A")
    if replace:
        successor = store.supersede_node(original, "B swatch")["id"]

    entry, = inspect_evidence(store, **scope)["entries"]
    assert entry["record"] == saved["record"]
    assert entry["receipt"] == saved["receipt"]
    projected = project_evidence(store, **scope)["included_ids"]
    if replace:
        assert entry["superseded_by"] == successor
        assert entry["current_admission"] == "denied"
        assert projected == []
    else:
        assert "superseded_by" not in entry
        assert entry["current_admission"] == "eligible"
        assert projected == [saved["record"]["evidence_id"]]


@pytest.mark.parametrize("seed", range(10))
def test_revision_history(sketchbook, seed):
    store, scope, original = sketchbook
    rng = random.Random(seed)
    note_tokens = ["draftinit"]
    note = store.add_node("Notebook", content="swatch draftinit", tags=["swatch"],
                          queue_embedding=False)
    chain = [original]
    texts = {original: "A swatch"}
    texts[note] = "swatch draftinit"
    captures = {}
    # Leave room for a separate capture action after each replacement.
    replacements = {rng.randrange(start, start + 12) for start in (2, 18, 34)}
    for step in range(50):
        if step in replacements:
            letter = "ABCD"[len(chain)]
            text = f"{letter} swatch"
            chain.append(store.supersede_node(chain[-1], text)["id"])
            texts[chain[-1]] = text
        elif chain[-1] not in captures:
            captures[chain[-1]] = capture(store, scope, chain[-1], "ABCD"[len(chain) - 1])
        else:
            color = rng.choice(("red", "blue", "green"))
            note_tokens.append(f"draft{step:02d}")
            texts[note] = f"swatch {color} {note_tokens[-1]}"
            store.update_node(note, content=texts[note])

        for historical, expected in ((False, [chain[-1]]), (True, chain)):
            hits = store.fts_search("swatch", include_archived=historical)
            assert {hit["id"]: hit["content"] for hit in hits} == {
                node: texts[node] for node in [note, *expected]
            }, step
            for letter, node in zip("ABCD", chain):
                hits = store.fts_search(letter, include_archived=historical)
                assert [hit["id"] for hit in hits] == (
                    [node] if node in expected else []
                ), (step, letter, historical)

        # In-place edits retire the old terms without creating archived nodes.
        assert [hit["id"] for hit in store.fts_search(note_tokens[-1])] == [note], step
        for token in note_tokens[:-1]:
            assert not store.fts_search(token), (step, token)

        entries = inspect_evidence(store, **scope)["entries"]
        assert len(entries) == len(captures), step
        current = []
        for index, entry in enumerate(entries):
            saved = captures[chain[index]]
            assert entry["retained_span"] == "verified", step
            assert entry["record"] == saved["record"], step
            assert entry["receipt"] == saved["receipt"], step
            if index + 1 < len(chain):
                assert entry["superseded_by"] == chain[index + 1], step
                assert entry["current_admission"] == "denied", step
            else:
                assert "superseded_by" not in entry, step
                assert entry["current_admission"] == "eligible", step
                current.append(saved["record"]["evidence_id"])
        assert project_evidence(store, **scope)["included_ids"] == current, step
