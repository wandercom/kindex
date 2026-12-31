"""Inspection failures must leave both branches of an imported diamond intact."""

import errno
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from random import Random

import pytest

from kindex.config import Config
from kindex.graph_transfer import import_records
from kindex.referent import rebind, stale_sweep
from kindex.store import Store


GOLD = sha256(b"gold").hexdigest()


@pytest.fixture
def inspection_error(tmp_path, monkeypatch):
    blocked = tmp_path / "blocked"
    blocked.write_bytes(b"gold")
    original = Path.is_file
    calls = []

    def inspect(path):
        if path == blocked:
            calls.append(path)
            raise PermissionError(errno.EACCES, "inspection denied")
        return original(path)

    monkeypatch.setattr(Path, "is_file", inspect)
    return calls


def check_diamond(store):
    neighbors = {
        key: sorted(edge["to_id"] for edge in store.edges_from(key))
        for key in "abcz"
    }
    assert neighbors == {"a": ["b", "c"], "b": ["a", "z"],
                         "c": ["a", "z"], "z": ["b", "c"]}
    for start, end in (("a", "z"), ("z", "a")):
        assert [mid for mid in neighbors[start] if end in neighbors[mid]] == ["b", "c"]


@pytest.mark.parametrize("seed", range(10))
def test_sweep(tmp_path, seed, inspection_error):
    stem = "fresh"
    (tmp_path / stem).write_bytes(b"gold")
    check_sweep(tmp_path, Random(seed), stem, inspection_error)


@pytest.mark.parametrize("seed", range(10))
def test_sweep_long_filename(tmp_path, seed):
    rng = Random(seed)
    stem = rng.choice("abcdefghij") * 255
    try:
        (tmp_path / stem).write_bytes(b"gold")
    except OSError as exc:
        if exc.errno == errno.ENAMETOOLONG:
            pytest.skip("Temporary filesystem cannot create a 255-byte filename")
        raise
    check_sweep(tmp_path, rng, stem)


def check_sweep(tmp_path, rng, stem, inspection_error=None):
    changed = rng.randbytes(32)
    (tmp_path / "changed").write_bytes(changed)
    (tmp_path / "directory").mkdir()
    paths = {"a": "blocked", "b": "absent", "c": stem, "d": stem + "x",
             "e": "directory", "z": "changed"}
    links = {"a": "bc", "b": "z", "c": "z"}
    records = {
        key: {
            "id": key, "title": f"Sketch {key}", "content": f"Note {key}",
            "referent": {"path": path, "digest_scope": "file", "content_digest": GOLD},
            "edges": [{"to": target} for target in links.get(key, "")],
        }
        for key, path in paths.items()
    }
    for mode in ("staged", "batch"):
        config = Config(data_dir=str(tmp_path / mode))
        stages = ["z", "bcde", "a"] if mode == "staged" else ["abcdez"]
        for stage in stages:
            items = [records[key] for key in stage]
            rng.shuffle(items)
            with closing(Store(config)) as store:
                assert import_records(store, items)["created"] == len(items)

        with closing(Store(config)) as store:
            check_diamond(store)
            if inspection_error is not None:
                inspection_error.clear()
            report = stale_sweep(store, base_dir=tmp_path)
            if inspection_error is not None:
                assert inspection_error
            assert report["checked"] == 6
            assert report["fresh"] == 1
            assert [row["id"] for row in report["missing"]] == list("abde")
            assert [row["id"] for row in report["stale"]] == ["z"]
            with pytest.raises(OSError):
                rebind(store, "d", base_dir=tmp_path)

        with closing(Store(config)) as store:
            check_diamond(store)
            for key, path in paths.items():
                node = store.get_node(key)
                assert node["content"] == f"Note {key}"
                assert node["referent"]["path"] == path
                assert node["referent"]["content_digest"] == GOLD
                marker = node["extra"].get("referent_stale")
                if key == "c":
                    assert marker is None
                    continue
                assert marker["expected_digest"] == GOLD
                if key == "z":
                    assert marker["reason"] == "digest-mismatch"
                    assert marker["actual_digest"] == sha256(changed).hexdigest()
                else:
                    assert marker["reason"] == "referent-missing"
                    assert marker["actual_digest"] is None
