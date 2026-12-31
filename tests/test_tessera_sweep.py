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
    rng = Random(seed)
    stem = rng.choice("abcdefghij") * 255
    (tmp_path / stem).write_bytes(b"gold")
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
            inspection_error.clear()
            report = stale_sweep(store, base_dir=tmp_path)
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


@pytest.mark.parametrize("during", ["a", "z"])
def test_sweep_respects_concurrent_rebind(tmp_path, monkeypatch, during):
    config = Config(data_dir=str(tmp_path / "library"))
    paths = {"a": "x" * 256, "z": "changed"}
    (tmp_path / paths["z"]).write_bytes(b"changed")
    records = [
        {"id": key, "title": f"Sketch {key}", "content": f"Note {key}",
         "referent": {"path": path, "digest_scope": "file", "content_digest": GOLD}}
        for key, path in paths.items()
    ]
    original = Path.is_file
    rebound = False
    with closing(Store(config)) as store, closing(Store(config)) as writer:
        assert import_records(store, records)["created"] == 2

        def inspect(path):
            nonlocal rebound
            if path == tmp_path / paths[during] and not rebound:
                rebind(writer, "z", base_dir=tmp_path)
                rebound = True
            if path == tmp_path / paths["a"]:
                raise OSError(errno.ENAMETOOLONG, "filename too long")
            return original(path)

        monkeypatch.setattr(Path, "is_file", inspect)
        report = stale_sweep(store, base_dir=tmp_path)
        assert rebound

    with closing(Store(config)) as reopened:
        node = reopened.get_node("z")
        assert node["referent"]["content_digest"] == sha256(b"changed").hexdigest()
        assert "referent_stale" not in node["extra"]
        assert [row["id"] for row in report["missing"]] == ["a"]
        assert report["checked"] == 2
        assert report["fresh"] == 1
        assert report["stale"] == []


@pytest.mark.parametrize("race", ["same_digest", "delete", "second_rebind"])
def test_sweep_revalidates_retry(tmp_path, monkeypatch, race):
    from kindex import referent

    config = Config(data_dir=str(tmp_path / "library"))
    monkeypatch.setattr("kindex.store._utc_now", lambda: "2026-01-01T00:00:00Z")
    records = []
    for key in ("a", "z"):
        (tmp_path / key).write_bytes(b"changed")
        records.append({
            "id": key, "title": f"Sketch {key}", "content": f"Note {key}",
            "referent": {"path": key, "digest_scope": "file", "content_digest": GOLD},
        })

    with closing(Store(config)) as store, closing(Store(config)) as writer:
        assert import_records(store, records)["created"] == 2
        writer.bind_referent("a", records[0]["referent"])
        original = referent.check_node_referent
        checks = []

        def inspect(node, base):
            result = original(node, base)
            if node["id"] == "a":
                checks.append(result.status)
                if len(checks) == 1:
                    if race == "same_digest":
                        (tmp_path / "a").write_bytes(b"gold")
                    rebind(writer, "a", tmp_path)
                    if race == "delete":
                        (tmp_path / "a").write_bytes(b"newer")
                elif race == "delete":
                    writer.delete_node("a")
                elif race == "second_rebind":
                    writer.bind_referent("a", records[0]["referent"])
            return result

        monkeypatch.setattr(referent, "check_node_referent", inspect)
        report = stale_sweep(store, tmp_path)
        assert checks == ["stale", "stale" if race == "delete" else "fresh"]
        assert report["fresh"] == int(race == "same_digest")
        assert report["checked"] == 1 + report["fresh"]
        assert [entry["id"] for entry in report["stale"]] == ["z"]
        assert store.get_node("z")["extra"]["referent_stale"]["reason"] == "digest-mismatch"
        if race == "delete":
            assert store.get_node("a") is None
        else:
            assert "referent_stale" not in store.get_node("a")["extra"]


@pytest.mark.parametrize("same_connection", [False, True])
def test_sweep_rejects_observation_before_replacement(tmp_path, monkeypatch, same_connection):
    from kindex import referent

    config = Config(data_dir=str(tmp_path / "library"))
    path = tmp_path / "sketch"
    path.write_bytes(b"changed")
    binding = {"path": path.name, "digest_scope": "file", "content_digest": GOLD}
    monkeypatch.setattr("kindex.store._now", lambda: "2026-01-01T00:00:00")
    original = referent.check_node_referent
    observations = []
    with closing(Store(config)) as store, closing(Store(config)) as other:
        writer = store if same_connection else other

        def replace(content):
            writer.add_node("Sketch", content, node_id="a", referent=binding,
                            true_of="2026-01-01T00:00:00Z", queue_embedding=False)

        replace("Original")
        # The replacement commits before its best-effort activity log entry.
        monkeypatch.setattr(writer, "_log", lambda *args, **kwargs: None)

        def inspect(node, base):
            result = original(node, base)
            observations.append((node["content"], result.status))
            if len(observations) == 1:
                path.write_bytes(b"gold")
                replace("Replacement")
            return result

        monkeypatch.setattr(referent, "check_node_referent", inspect)
        report = stale_sweep(store, tmp_path)
        assert observations == [("Original", "stale"), ("Replacement", "fresh")]
        assert report["fresh"] == report["checked"] == 1
        assert report["stale"] == []
        assert "referent_stale" not in store.get_node("a")["extra"]


def test_sweep_keeps_missing_after_repeated_rebind(tmp_path, monkeypatch):
    config = Config(data_dir=str(tmp_path / "library"))
    sketch = tmp_path / "a"
    moved = tmp_path / "moved"
    sketch.write_bytes(b"gold")
    (tmp_path / "z").write_bytes(b"changed")
    original = Path.is_file
    inspections = []

    with closing(Store(config)) as store, closing(Store(config)) as writer:
        for key in ("a", "z"):
            store.add_node(
                f"Sketch {key}", f"Note {key}", node_id=key, queue_embedding=False,
                referent={"path": key, "digest_scope": "file", "content_digest": GOLD},
            )

        def inspect(path):
            if path == sketch and len(inspections) < 2:
                if inspections:
                    moved.rename(sketch)
                rebind(writer, "a", tmp_path)
                sketch.rename(moved)
                inspections.append(original(path))
                return inspections[-1]
            return original(path)

        monkeypatch.setattr(Path, "is_file", inspect)
        report = stale_sweep(store, tmp_path)
        assert inspections == [False, False]
        assert report["checked"] == 2
        assert [entry["id"] for entry in report["missing"]] == ["a"]
        assert [entry["id"] for entry in report["stale"]] == ["z"]

    with closing(Store(config)) as reopened:
        node = reopened.get_node("a")
        assert node["content"] == "Note a"
        assert node["referent"]["content_digest"] == GOLD
        assert node["extra"]["referent_stale"]["reason"] == "referent-missing"
        assert reopened.get_node("z")["extra"]["referent_stale"]["reason"] == "digest-mismatch"


def test_sweep_ignores_unrelated_writes(tmp_path, monkeypatch, inspection_error):
    config = Config(data_dir=str(tmp_path / "library"))
    changed = tmp_path / "changed"
    changed.write_bytes(b"changed")
    original = Path.is_file

    with closing(Store(config)) as store, closing(Store(config)) as writer:
        store.add_node("Other", "Unrelated note", node_id="other", queue_embedding=False)
        for key, path in (("a", "blocked"), ("z", changed.name)):
            store.add_node(
                f"Sketch {key}", f"Note {key}", node_id=key, queue_embedding=False,
                referent={"path": path, "digest_scope": "file", "content_digest": GOLD},
            )

        def inspect(path):
            if path == changed:
                writer.atomic_extra_update(
                    "other", lambda extra: extra.update(count=extra.get("count", 0) + 1)
                )
            return original(path)

        monkeypatch.setattr(Path, "is_file", inspect)
        report = stale_sweep(store, tmp_path)

    with closing(Store(config)) as reopened:
        assert inspection_error
        assert reopened.get_node("other")["extra"]["count"] >= 1
        assert reopened.get_node("z")["extra"]["referent_stale"]["reason"] == "digest-mismatch"
        assert report["checked"] == 2
        assert [entry["id"] for entry in report["missing"]] == ["a"]
        assert [entry["id"] for entry in report["stale"]] == ["z"]
