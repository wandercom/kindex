"""File digest validation must preserve bindings across reads and sweeps."""

import hashlib
import random
from contextlib import closing

import pytest

from kindex.config import Config
from kindex.graph_transfer import export_record
from kindex.referent import ReferentError, stale_sweep
from kindex.store import Store


def _cue(store, path, label):
    path.write_bytes(b"flutter")
    binding = {
        "path": str(path),
        "digest_scope": "file",
        "content_digest": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    store.add_node(label, node_id=label, content="flutter", referent=binding)
    return binding


def test_trailing_lf_preserves_binding(tmp_path):
    with closing(Store(Config(data_dir=str(tmp_path / "data")))) as store:
        path = tmp_path / "source"
        binding = _cue(store, path, "cue")
        before = store.peek_node("cue")
        malformed = dict(binding, content_digest=binding["content_digest"] + "\n")
        with pytest.raises(ReferentError):
            store.bind_referent("cue", malformed)
        assert store.peek_node("cue") == before
        assert stale_sweep(store)["fresh"] == 1
        assert store.peek_node("cue") == before

        path.write_bytes(b"changed")
        assert stale_sweep(store)["stale"]
        marked = store.peek_node("cue")
        assert marked["extra"]["referent_stale"]
        with pytest.raises(ReferentError):
            store.bind_referent("cue", malformed)
        assert store.peek_node("cue") == marked


def _check_graph(store, expected):
    hits = store.fts_search("flutter")
    assert sorted(hit["id"] for hit in hits) == sorted(expected)
    for hit in hits:
        label = hit["id"]
        node = store.peek_node(label)
        assert node == expected[label]
        record = export_record(node, store.edges_from(label), set(expected), public=False)
        assert record == export_record(expected[label], [], set(expected), public=False)
        for key in ("title", "content", "referent", "asserted_at", "true_of"):
            assert hit[key] == record[key] == expected[label][key]
        assert "referent_stale" not in record["extra"]


@pytest.mark.parametrize("seed", range(10))
def test_digest_actions(tmp_path, seed):
    rng = random.Random(seed)
    with (
        closing(Store(Config(data_dir=str(tmp_path / "left")))) as left,
        closing(Store(Config(data_dir=str(tmp_path / "right")))) as right,
    ):
        stores = (left, right)
        labels = ("cue", "cue detail")
        expected = {}
        for index, store in enumerate(stores):
            for label in labels:
                _cue(store, tmp_path / f"{index}-{label}", label)
            expected[store] = {label: store.peek_node(label) for label in labels}

        for action in rng.choices(("lf", "short", "valid", "sweep"), weights=(4, 2, 2, 3), k=50):
            store = rng.choice(stores)
            label = rng.choice(labels)
            before = expected[store][label]
            binding = before["referent"]
            digest = binding["content_digest"]
            if action == "sweep":
                assert stale_sweep(store)["fresh"] == len(labels)
            elif action == "valid":
                updated = store.bind_referent(label, dict(binding, content_digest=digest.upper()))
                assert updated["referent"] == binding
                assert updated["asserted_at"] == before["asserted_at"]
                assert updated["true_of"]
                expected[store][label] = dict(
                    before, true_of=updated["true_of"], updated_at=updated["updated_at"]
                )
            else:
                bad = digest + "\n" if action == "lf" else digest[:-1]
                with pytest.raises(ReferentError):
                    store.bind_referent(label, dict(binding, content_digest=bad))
            for graph in stores:
                _check_graph(graph, expected[graph])
