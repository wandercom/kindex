"""Inspection failures must leave both branches of an imported diamond intact."""

import errno
import json
import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from random import Random

import pytest

from kindex.config import Config
from kindex.graph_transfer import import_records
from kindex.referent import rebind, stale_sweep
from kindex.store import Store
from kindex.trust import node_trust_decision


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


@pytest.mark.parametrize("same_connection", [False, True], ids=["other", "same"])
@pytest.mark.parametrize("recreate", [False, True], ids=["upsert", "delete-recreate"])
@pytest.mark.parametrize("replace_at", [1, 2], ids=["initial", "retry"])
def test_sweep_rechecks_identical_replacement(
    tmp_path, monkeypatch, same_connection, recreate, replace_at
):
    from kindex import referent

    config = Config(data_dir=str(tmp_path / "library"))
    monkeypatch.setattr("kindex.store._now", lambda: "2026-01-01T00:00:00")
    monkeypatch.setattr("kindex.store._utc_now", lambda: "2026-01-01T00:00:00Z")
    original = referent.check_node_referent
    observations = []

    with closing(Store(config)) as store, closing(Store(config)) as other:
        writer = store if same_connection else other

        def add(key, extra):
            writer.add_node(
                f"Sketch {key}", f"Note {key}", node_id=key, extra=extra,
                queue_embedding=False,
                referent={"path": key, "digest_scope": "file", "content_digest": GOLD},
            )

        # Insert "a" last so SQLite can reuse its rowid after a delete.
        for key in ("z", "a"):
            (tmp_path / key).write_bytes(b"changed")
            add(key, {"color": "gold"})

        # Both Store operations commit before their best-effort activity logs.
        log = writer._log
        pending = []

        def delay_log(action, *args, **kwargs):
            if action in ("add_node", "delete_node"):
                pending.append((action, args, kwargs))
            else:
                log(action, *args, **kwargs)

        def inspect(node, base):
            result = original(node, base)
            if node["id"] == "a":
                observations.append(result.status)
                if len(observations) < replace_at:
                    writer.bind_referent("a", node["referent"])
                elif len(observations) == replace_at:
                    extra = writer.peek_node("a")["extra"]
                    (tmp_path / "a").write_bytes(b"gold")
                    if recreate:
                        writer.delete_node("a")
                    add("a", extra)
            return result

        monkeypatch.setattr(writer, "_log", delay_log)
        monkeypatch.setattr(referent, "check_node_referent", inspect)
        report = stale_sweep(store, tmp_path)
        for action, args, kwargs in pending:
            log(action, *args, **kwargs)

        assert observations == ["stale"] * replace_at + ["fresh"]
        assert report["checked"] == 2
        assert report["fresh"] == 1
        assert [entry["id"] for entry in report["stale"]] == ["z"]

    with closing(Store(config)) as reopened:
        assert reopened.get_node("a")["extra"] == {"color": "gold"}
        assert not reopened.conn.execute(
            "SELECT 1 FROM activity_log WHERE action = 'referent_stale' AND target_id = 'a'"
        ).fetchone()
        assert reopened.get_node("z")["extra"]["referent_stale"]["reason"] == "digest-mismatch"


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


def _library_state(store):
    return (
        store.peek_node("a"),
        dict(store.conn.execute("SELECT key, value FROM meta")),
        dict(store.conn.execute("SELECT name, sql FROM sqlite_master WHERE type = 'trigger'")),
    )


@pytest.mark.parametrize("interrupt", [False, True])
def test_sweep_retry_preserves_binding_and_cleans_up(tmp_path, monkeypatch, interrupt):
    from kindex import referent

    config = Config(data_dir=str(tmp_path / "library"))
    (tmp_path / "a").write_bytes(b"gold")
    binding = {"path": "a", "digest_scope": "file", "content_digest": GOLD}
    original = referent.check_node_referent
    observations = []
    monkeypatch.setattr("kindex.store._now", lambda: "2026-01-01T00:00:00")
    monkeypatch.setattr("kindex.store._utc_now", lambda: "2026-01-01T00:00:00Z")

    with closing(Store(config)) as store, closing(Store(config)) as writer:
        store.add_node("Sketch", node_id="a", referent=binding, queue_embedding=False)
        store.add_node("Other", node_id="other", queue_embedding=False)
        before = _library_state(store)

        def inspect(node, base):
            observations.append(node["id"])
            if len(observations) == 1:
                writer.bind_referent("a", binding)
            # Another client can still read and replay the original binding.
            assert writer.peek_node("a") == before[0]
            assert import_records(writer, [{"id": "a", "referent": binding}])["skipped"] == 1
            preview = [{"id": "a", "referent": dict(binding, path="preview")}]
            assert import_records(writer, preview, replace=True, dry_run=True)["updated"] == 1
            writer.atomic_extra_update("other", lambda extra: extra.update(count=len(observations)))
            if interrupt and len(observations) == 2:
                raise RuntimeError("interrupted check")
            return original(node, base)

        monkeypatch.setattr(referent, "check_node_referent", inspect)
        if interrupt:
            with pytest.raises(RuntimeError, match="interrupted check"):
                stale_sweep(store, tmp_path)
        else:
            assert stale_sweep(store, tmp_path)["fresh"] == 1
        assert observations == ["a", "a"]
        assert not store.conn.in_transaction

    with closing(Store(config)) as reopened:
        assert _library_state(reopened) == before


def test_next_sweep_recovers_after_exit_during_retry(tmp_path):
    config = Config(data_dir=str(tmp_path / "library"))
    (tmp_path / "a").write_bytes(b"gold")
    with closing(Store(config)) as store:
        record = {"id": "a", "title": "Sketch",
                  "referent": {"path": "a", "digest_scope": "file", "content_digest": GOLD}}
        assert import_records(store, [record])["created"] == 1
        before = _library_state(store)

    # End only the child process while its retry is inspecting the file.
    script = """
import os, sys
from kindex import referent
from kindex.config import Config
from kindex.graph_transfer import import_records
from kindex.store import Store
store = Store(Config(data_dir=sys.argv[1]))
original = referent.check_node_referent
def first(node, base):
    result = original(node, base)
    import_records(store, [
        {"id": "a", "referent": dict(node["referent"], path="temporary")},
        {"id": "a", "referent": node["referent"]},
    ], replace=True)
    store.add_node("Other", node_id="other", queue_embedding=False)
    referent.check_node_referent = lambda *args: os._exit(73)
    return result
referent.check_node_referent = first
referent.stale_sweep(store, sys.argv[2])
"""
    child = subprocess.run(
        [sys.executable, "-c", script, config.data_dir, str(tmp_path)],
        capture_output=True, text=True, timeout=10,
    )
    assert child.returncode == 73, child.stderr
    with closing(Store(config)) as reopened:
        assert stale_sweep(reopened, tmp_path)["fresh"] == 1
        assert _library_state(reopened) == before
        assert reopened.peek_node("other")["title"] == "Other"


def test_old_fresh_check_cannot_clear_marker_after_import(tmp_path, monkeypatch):
    from kindex import referent

    config = Config(data_dir=str(tmp_path / "library"))
    sketch = tmp_path / "a"
    binding = {"path": "a", "digest_scope": "file", "content_digest": GOLD}
    checks = []
    original = referent.check_node_referent
    with closing(Store(config)) as store, closing(Store(config)) as writer:
        store.add_node("Sketch", node_id="a", referent=binding, queue_embedding=False)
        assert [row["id"] for row in stale_sweep(store, tmp_path)["missing"]] == ["a"]
        sketch.write_bytes(b"gold")

        def inspect(node, base):
            result = original(node, base)
            checks.append(result.status)
            if len(checks) <= 2:
                # Two replacements can restore identical fields in one transaction.
                if len(checks) == 2:
                    sketch.write_bytes(b"changed")
                records = [
                    {"id": "a", "referent": dict(binding, path="temporary")},
                    {"id": "a", "referent": binding},
                ]
                assert import_records(writer, records, replace=True)["updated"] == 2
            return result

        monkeypatch.setattr(referent, "check_node_referent", inspect)
        report = stale_sweep(store, tmp_path)
        assert checks == ["fresh", "fresh", "stale"]
        assert report["checked"] == 1 and report["fresh"] == 0
        assert report["cleared"] == []
        assert [row["id"] for row in report["stale"]] == ["a"]
        assert store.get_node("a")["extra"]["referent_stale"]["reason"] == "digest-mismatch"
        assert not store.conn.execute(
            "SELECT 1 FROM activity_log WHERE action = 'referent_fresh'"
        ).fetchone()


def _add_sketch(store, key, path):
    store.add_node(
        f"Sketch {key}", f"Note {key}", node_id=key, queue_embedding=False,
        referent={"path": path.name, "digest_scope": "file", "content_digest": GOLD},
    )


@pytest.mark.parametrize("replacement", ["upsert", "delete-recreate", "new-path"])
@pytest.mark.parametrize("delayed", [False, True], ids=["logged", "before-log"])
def test_fresh_retry_rechecks_replacement(tmp_path, monkeypatch, replacement, delayed):
    from kindex import referent

    config = Config(data_dir=str(tmp_path / "library"))
    sketch = tmp_path / "sketch"
    sketch.write_bytes(b"gold")
    target = tmp_path / ("x" * 256) if replacement == "new-path" else sketch
    changed = tmp_path / "changed"
    changed.write_bytes(b"lead")
    monkeypatch.setattr("kindex.store._now", lambda: "2026-01-01T00:00:00")
    monkeypatch.setattr("kindex.store._utc_now", lambda: "2026-01-01T00:00:00Z")
    with closing(Store(config)) as store, closing(Store(config)) as writer:
        _add_sketch(store, "z", changed)
        _add_sketch(store, "a", sketch)  # SQLite can reuse the last rowid.
        expected = _library_state(store)
        expected[0]["referent"]["path"] = target.name
        is_file = Path.is_file
        hash_file = referent.hash_file
        reads = 0
        log = writer._log
        pending = []
        if delayed:
            monkeypatch.setattr(writer, "_log", lambda *args: pending.append(args))

        def inspect(path):
            if path == target == sketch and reads == 2:
                # A transient inspection error need not change the file's stat.
                raise OSError(errno.EIO, "inspection failed")
            return is_file(path)

        def replace_after_read(path):
            nonlocal reads
            digest = hash_file(path)
            if path == sketch:
                reads += 1
                if reads == 1:
                    writer.atomic_extra_update("z", lambda extra: extra.update(progress=True))
                elif reads == 2:
                    # The retry read the original file successfully. Both
                    # operations commit before their best-effort log entries.
                    if replacement == "delete-recreate":
                        writer.delete_node("a")
                    _add_sketch(writer, "a", target)
                    assert writer.peek_node("a") == expected[0]
            return digest

        monkeypatch.setattr(Path, "is_file", inspect)
        monkeypatch.setattr(referent, "hash_file", replace_after_read)
        report = stale_sweep(store, tmp_path)
        if delayed:
            actions = ["delete_node", "add_node"] if replacement == "delete-recreate" else ["add_node"]
            assert [args[0] for args in pending] == actions
        for args in pending:
            log(*args)
        assert reads == 2
        assert report["fresh"] == 0

    _check_contested_sweep(config, report, expected)


@pytest.mark.parametrize("replacement", ["upsert", "delete-recreate", "import"])
@pytest.mark.parametrize("during", ["inspection", "marker"])
@pytest.mark.parametrize("same_connection", [False, True], ids=["other", "same"])
@pytest.mark.parametrize("replace_at", [2, 3])
def test_retry_discards_inspection_error_after_identical_replacement(
    tmp_path, monkeypatch, replacement, during, same_connection, replace_at
):
    config = Config(data_dir=str(tmp_path / "library"))
    sketch = tmp_path / "sketch"
    sketch.write_bytes(b"gold")
    changed = tmp_path / "changed"
    changed.write_bytes(b"lead")
    monkeypatch.setattr("kindex.store._now", lambda: "2026-01-01T00:00:00")
    monkeypatch.setattr("kindex.store._utc_now", lambda: "2026-01-01T00:00:00Z")
    with closing(Store(config)) as store, closing(Store(config)) as other:
        writer = store if same_connection else other
        _add_sketch(store, "z", changed)
        # Insert last so the rowid can be reused. Queue this note as an import
        # would, so the entire metadata table can be compared after reopening.
        binding = {"path": sketch.name, "digest_scope": "file", "content_digest": GOLD}
        store.add_node("Sketch a", "Note a", node_id="a", referent=binding)
        before = _library_state(store)
        original = Path.is_file
        update = store.atomic_extra_update
        inspections = 0

        def interrupt():
            if inspections < replace_at:
                # An unrelated commit can keep interrupting the retry.
                writer.atomic_extra_update("z", lambda extra: extra.update(progress=1))
                return
            if replacement == "import":
                records = [
                    {"id": "a", "referent": dict(binding, path="temporary")},
                    {"id": "a", "referent": binding},
                ]
                assert import_records(writer, records, replace=True)["updated"] == 2
            else:
                # The replacement commits before its best-effort log entry.
                with monkeypatch.context() as delayed:
                    delayed.setattr(writer, "_log", lambda *args, **kwargs: None)
                    if replacement == "delete-recreate":
                        writer.delete_node("a")
                    _add_sketch(writer, "a", sketch)

        def inspect(path):
            nonlocal inspections
            if path == sketch:
                inspections += 1
                if inspections == 1:
                    writer.bind_referent("a", binding)
                elif inspections <= replace_at:
                    # A transient I/O failure need not change the file's stat.
                    if during == "inspection":
                        interrupt()
                    raise OSError(errno.EIO, "temporary inspection failure")
            return original(path)

        def mark(key, mutate):
            if key == "a" and during == "marker" and inspections <= replace_at:
                interrupt()
            return update(key, mutate)

        monkeypatch.setattr(Path, "is_file", inspect)
        monkeypatch.setattr(store, "atomic_extra_update", mark)
        report = stale_sweep(store, tmp_path)
        assert report["missing"] == []
        assert report["checked"] == 2 and report["fresh"] == 1
        assert [row["id"] for row in report["stale"]] == ["z"]
        assert inspections > replace_at

    with closing(Store(config)) as reopened:
        assert _library_state(reopened) == before
        assert not reopened.conn.execute(
            "SELECT 1 FROM activity_log WHERE action = 'referent_stale' AND target_id = 'a'"
        ).fetchone()
        assert reopened.peek_node("z")["extra"]["referent_stale"]["reason"] == "digest-mismatch"


@pytest.mark.parametrize("replacement", [
    "upsert", "delete-recreate", "content", "created_at", "asserted_at", "true_of",
])
@pytest.mark.parametrize("during", ["after-read", "before-mark"])
def test_contested_sweep_rechecks_replacement(tmp_path, monkeypatch, replacement, during):
    from kindex import referent

    config = Config(data_dir=str(tmp_path / "library"))
    sketch = tmp_path / "sketch"
    sketch.write_bytes(b"gold")
    changed = tmp_path / "changed"
    changed.write_bytes(b"lead")
    monkeypatch.setattr("kindex.store._now", lambda: "2026-01-01T00:00:00")
    monkeypatch.setattr("kindex.store._utc_now", lambda: "2026-01-01T00:00:00Z")
    with closing(Store(config)) as store, closing(Store(config)) as writer:
        _add_sketch(store, "z", changed)
        _add_sketch(store, "a", sketch)  # Last insert allows rowid reuse.
        original = store.peek_node("a")
        is_file = Path.is_file
        inspections = []
        replaced = False

        def inspect(path):
            if path == sketch:
                inspections.append("replacement" if replaced else "original")
                # Unrelated commits interrupt the first two observations.
                step = len(inspections)
                if step <= 2:
                    writer.atomic_extra_update("z", lambda extra: extra.update(step=step))
                if not replaced and (step <= 2 or during == "before-mark"):
                    raise OSError(errno.EIO, "temporary inspection failure")
            return is_file(path)

        def replace():
            nonlocal replaced
            if replacement in ("upsert", "delete-recreate"):
                if replacement == "delete-recreate":
                    writer.delete_node("a")
                _add_sketch(writer, "a", sketch)
            else:
                # Import omits an unchanged referent from the SQL update.
                # Two records can even restore the original binding clock.
                record = {"id": "a", "referent": original["referent"]}
                if replacement == "content":
                    records = [dict(record, content="Replacement claim")]
                else:
                    records = [
                        {**record, replacement: "2025-01-01T00:00:00Z"},
                        {**record, replacement: original[replacement]},
                    ]
                assert import_records(writer, records, replace=True)["updated"] == len(records)
            replaced = True

        monkeypatch.setattr(Path, "is_file", inspect)
        if during == "after-read":
            hash_file = referent.hash_file

            def replace_after_read(path):
                digest = hash_file(path)
                if path == sketch and not replaced:
                    replace()
                return digest

            monkeypatch.setattr(referent, "hash_file", replace_after_read)
        else:
            update = store.atomic_extra_update

            def replace_before_mark(key, mutate):
                if key == "a" and not replaced:
                    replace()
                return update(key, mutate)

            monkeypatch.setattr(store, "atomic_extra_update", replace_before_mark)
        report = stale_sweep(store, tmp_path)
        assert report["missing"] == []
        assert report["checked"] == 2 and report["fresh"] == 1
        assert [entry["id"] for entry in report["stale"]] == ["z"]
        assert inspections[0] == "original" and inspections[-1] == "replacement"

    with closing(Store(config)) as reopened:
        node = reopened.peek_node("a")
        for field in ("referent", "created_at", "asserted_at", "true_of"):
            assert node[field] == original[field]
        assert node["content"] == ("Replacement claim" if replacement == "content" else "Note a")
        assert "referent_stale" not in node["extra"]
        assert not reopened.conn.execute(
            "SELECT 1 FROM activity_log WHERE action = 'referent_stale' AND target_id = 'a'"
        ).fetchone()
        assert reopened.peek_node("z")["extra"]["referent_stale"]["reason"] == "digest-mismatch"


@pytest.mark.parametrize("interrupt", [False, True])
def test_contested_inspection_preserves_rolled_back_binding(tmp_path, monkeypatch, interrupt):
    config = Config(data_dir=str(tmp_path / "library"))
    # A migrated v7 library can retain its non-null metadata column.
    config.data_path.mkdir()
    with closing(sqlite3.connect(config.data_path / "kindex.db")) as conn:
        conn.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    sketch = tmp_path / "sketch"
    sketch.write_bytes(b"gold")
    with closing(Store(config)) as store, closing(Store(config)) as writer:
        _add_sketch(store, "a", sketch)
        store.add_node("Progress", node_id="other", queue_embedding=False)
        before = _library_state(store)
        preview = {"id": "a", "referent": dict(before[0]["referent"], path="preview")}
        original = Path.is_file
        inspections = 0

        def inspect(path):
            nonlocal inspections
            if path != sketch:
                return original(path)
            inspections += 1
            assert not store.conn.in_transaction
            assert import_records(writer, [preview], replace=True, dry_run=True)["updated"] == 1
            writer.atomic_extra_update("other", lambda extra: extra.update(count=inspections))
            if interrupt and inspections == 3:
                raise RuntimeError("interrupted inspection")
            raise OSError(errno.EIO, "inspection failed")

        monkeypatch.setattr(Path, "is_file", inspect)
        if interrupt:
            with pytest.raises(RuntimeError, match="interrupted inspection"):
                stale_sweep(store, tmp_path)
        else:
            report = stale_sweep(store, tmp_path)
            assert [row["id"] for row in report["missing"]] == ["a"]
        assert not store.conn.in_transaction

    with closing(Store(config)) as reopened:
        node, metadata, triggers = _library_state(reopened)
        assert (metadata, triggers) == before[1:]
        assert node["referent"] == before[0]["referent"]
        if interrupt:
            assert node == before[0]
        else:
            assert node["extra"]["referent_stale"]["reason"] == "referent-missing"


@pytest.mark.parametrize("lock_at", [2, 3], ids=["before-retry", "during-retry"])
def test_recovered_inspection_can_finish_while_writer_is_busy(tmp_path, monkeypatch, lock_at):
    config = Config(data_dir=str(tmp_path / "library"))
    sketch = tmp_path / "sketch"
    sketch.write_bytes(b"gold")
    with closing(Store(config, sqlite_timeout=0)) as store, closing(Store(config)) as writer:
        _add_sketch(store, "a", sketch)
        writer.add_node("Progress", node_id="other", queue_embedding=False)
        before = _library_state(store)
        original = Path.is_file
        inspections = 0

        def inspect(path):
            nonlocal inspections
            if path == sketch:
                inspections += 1
                if inspections <= 2:
                    writer.atomic_extra_update("other", lambda extra: extra.update(count=inspections))
                if inspections == lock_at:
                    writer.conn.execute("BEGIN IMMEDIATE")
                if inspections <= 2:
                    raise OSError(errno.EIO, "temporary inspection failure")
            return original(path)

        monkeypatch.setattr(Path, "is_file", inspect)
        try:
            report = stale_sweep(store, tmp_path)
            assert report["fresh"] == report["checked"] == 1
            assert writer.conn.in_transaction and not store.conn.in_transaction
        finally:
            writer.conn.rollback()

    with closing(Store(config)) as reopened:
        assert stale_sweep(reopened, tmp_path)["fresh"] == 1
        assert _library_state(reopened) == before


def test_next_sweep_recovers_after_exit_during_contested_inspection(tmp_path):
    config = Config(data_dir=str(tmp_path / "library"))
    sketch = tmp_path / "sketch"
    sketch.write_bytes(b"gold")
    with closing(Store(config)) as store:
        _add_sketch(store, "a", sketch)
        store.add_node("Progress", node_id="other", queue_embedding=False)
        before = _library_state(store)

    script = """
import os, sys
from pathlib import Path
from kindex.config import Config
from kindex.referent import stale_sweep
from kindex.store import Store
store = Store(Config(data_dir=sys.argv[1]))
original = Path.is_file
def inspect(path):
    if path != Path(sys.argv[2]):
        return original(path)
    count = store.peek_node("other")["extra"].get("count", 0)
    if count == 2:
        os._exit(73)
    store.atomic_extra_update("other", lambda extra: extra.update(count=count + 1))
    raise OSError("temporary inspection failure")
Path.is_file = inspect
stale_sweep(store, Path(sys.argv[2]).parent)
"""
    child = subprocess.run(
        [sys.executable, "-c", script, config.data_dir, str(sketch)],
        capture_output=True, text=True, timeout=10,
    )
    assert child.returncode == 73, child.stderr
    with closing(Store(config)) as reopened:
        assert stale_sweep(reopened, tmp_path)["fresh"] == 1
        assert reopened.peek_node("other")["extra"]["count"] == 2
        assert _library_state(reopened) == before


def test_inspection_recovers_without_rebinding(tmp_path, monkeypatch):
    config = Config(data_dir=str(tmp_path / "library"))
    sketch = tmp_path / "sketch"
    sketch.write_bytes(b"gold")
    original = Path.is_file

    def inspect(path):
        if path == sketch:
            raise PermissionError(errno.EACCES, "inspection denied")
        return original(path)

    with closing(Store(config)) as store:
        _add_sketch(store, "a", sketch)
        before = store.peek_node("a")
        with monkeypatch.context() as denied:
            denied.setattr(Path, "is_file", inspect)
            assert [row["id"] for row in stale_sweep(store, tmp_path)["missing"]] == ["a"]
        assert store.peek_node("a")["extra"]["referent_stale"]["reason"] == "referent-missing"

    with closing(Store(config)) as reopened:
        report = stale_sweep(reopened, tmp_path)
        assert report["checked"] == report["fresh"] == 1
        assert [row["id"] for row in report["cleared"]] == ["a"]
        after = reopened.peek_node("a")
        assert "referent_stale" not in after["extra"]
        for field in ("referent", "content", "asserted_at", "true_of"):
            assert after[field] == before[field]


@pytest.mark.parametrize("during", ["inspection", "marker"])
def test_sweep_marks_changed_file_during_title_edits(
    tmp_path, monkeypatch, inspection_error, during
):
    config = Config(data_dir=str(tmp_path / "library"))
    changed = tmp_path / "changed"
    changed.write_bytes(b"changed")
    edits = []

    with closing(Store(config)) as store, closing(Store(config)) as writer:
        _add_sketch(store, "a", tmp_path / "blocked")
        _add_sketch(store, "z", changed)

        def rename():
            if len(edits) < 3:
                edits.append(writer.edit_node("z", title=f"Revision {len(edits)}")["title"])

        if during == "inspection":
            original = Path.is_file

            def inspect(path):
                if path == changed:
                    rename()
                return original(path)

            monkeypatch.setattr(Path, "is_file", inspect)
        else:
            update = store.atomic_extra_update

            def mark(key, mutate):
                if key == "z":
                    rename()
                return update(key, mutate)

            monkeypatch.setattr(store, "atomic_extra_update", mark)
        report = stale_sweep(store, tmp_path)
        assert inspection_error and edits

    with closing(Store(config)) as reopened:
        node = reopened.peek_node("z")
        assert node["title"] == edits[-1]
        assert node["content"] == "Note z"
        assert node["referent"]["content_digest"] == GOLD
        marker = node["extra"]["referent_stale"]
        assert marker["reason"] == "digest-mismatch"
        assert marker["actual_digest"] == sha256(b"changed").hexdigest()
        assert report["checked"] == 2
        assert [row["id"] for row in report["missing"]] == ["a"]
        assert [row["id"] for row in report["stale"]] == ["z"]
        assert report["stale"][0]["title"] == node["title"]


def test_overlapping_sweep_counts_unchanged_binding(tmp_path, monkeypatch):
    config = Config(data_dir=str(tmp_path / "library"))
    sketch = tmp_path / "sketch"
    sketch.write_bytes(b"gold")
    original = Path.is_file
    inspections = []
    nested = []

    with closing(Store(config)) as store, closing(Store(config)) as other:
        _add_sketch(store, "a", sketch)

        def inspect(path):
            if path == sketch:
                inspections.append(path)
                if len(inspections) == 1:
                    rebind(other, "a", tmp_path)
                elif len(inspections) == 2:
                    nested.append(stale_sweep(other, tmp_path))
            return original(path)

        monkeypatch.setattr(Path, "is_file", inspect)
        report = stale_sweep(store, tmp_path)
        assert len(nested) == 1
        assert nested[0]["checked"] == nested[0]["fresh"] == 1
        assert report == nested[0]
        assert "referent_stale" not in store.peek_node("a")["extra"]


@pytest.mark.parametrize("edited,fields", [
    ("other", {"intent": "Review"}),
    ("a", {"intent": "Review"}),
    ("a", {"title": "Renamed"}),
], ids=["other-note", "same-note", "rename"])
@pytest.mark.parametrize("replace_at", [1, 2], ids=["initial", "retry"])
def test_sweep_rechecks_replacement_after_an_edit(
    tmp_path, monkeypatch, edited, fields, replace_at
):
    config = Config(data_dir=str(tmp_path / "library"))
    sketch = tmp_path / "sketch"
    sketch.write_bytes(b"changed")
    monkeypatch.setattr("kindex.store._now", lambda: "2026-01-01T00:00:00")
    monkeypatch.setattr("kindex.store._utc_now", lambda: "2026-01-01T00:00:00Z")
    with closing(Store(config)) as store, closing(Store(config)) as writer:
        _add_sketch(store, "a", sketch)
        writer.add_node("Other", node_id="other", queue_embedding=False)
        update = store.atomic_extra_update
        attempts = 0
        # add_node commits the upsert before its best-effort activity log.
        monkeypatch.setattr(writer, "_log", lambda *args, **kwargs: None)

        def replace_before_write(key, mutate):
            nonlocal attempts
            attempts += 1
            if attempts < replace_at:
                writer.bind_referent(key, writer.peek_node(key)["referent"])
                return update(key, mutate)
            writer.edit_node(edited, **fields)
            node = writer.peek_node("a")
            sketch.write_bytes(b"gold")
            writer.add_node(
                node["title"], node["content"], node_id="a", referent=node["referent"],
                aka=node["aka"], queue_embedding=False,
            )
            return update(key, mutate)

        monkeypatch.setattr(store, "atomic_extra_update", replace_before_write)
        report = stale_sweep(store, tmp_path)
        assert attempts == replace_at
        assert sketch.read_bytes() == b"gold"
        assert report["checked"] == report["fresh"] == 1
        assert report["stale"] == []
        assert "referent_stale" not in store.peek_node("a")["extra"]
        assert not store.conn.execute(
            "SELECT 1 FROM activity_log WHERE action = 'referent_stale' AND target_id = 'a'"
        ).fetchone()


def test_sweep_distinguishes_an_upsert_from_an_imported_date_correction(tmp_path, monkeypatch):
    config = Config(data_dir=str(tmp_path / "library"))
    sketch = tmp_path / "sketch"
    sketch.write_bytes(b"gold")
    original = Path.is_file
    with closing(Store(config)) as store, closing(Store(config)) as writer:
        _add_sketch(store, "a", sketch)
        binding = store.peek_node("a")["referent"]
        update = store.atomic_extra_update
        inspections = 0

        def inspect(path):
            nonlocal inspections
            if path == sketch:
                inspections += 1
                if inspections == 1:
                    writer.edit_node("a", intent="Review")
                elif inspections == 2:
                    raise PermissionError(errno.EACCES, "temporary inspection failure")
            return original(path)

        def replace_before_mark(key, mutate):
            # add_node commits before its best-effort log. The replacement
            # keeps the same rowid and referent, but has a new observation.
            writer.add_node("Replacement", node_id=key, referent=binding,
                            true_of="2025-01-01T00:00:00Z", queue_embedding=False)
            return update(key, mutate)

        monkeypatch.setattr(writer, "_log", lambda *args, **kwargs: None)
        monkeypatch.setattr(Path, "is_file", inspect)
        monkeypatch.setattr(store, "atomic_extra_update", replace_before_mark)
        report = stale_sweep(store, tmp_path)
        assert store.peek_node("a")["title"] == "Replacement"
        assert report["checked"] == report["fresh"] == 1
        assert not report["missing"]
        assert "referent_stale" not in store.peek_node("a")["extra"]


@pytest.mark.parametrize("filename", ["x" * 256, "bad\0name"], ids=["long", "nul"])
def test_inaccessible_path_during_retry(tmp_path, monkeypatch, filename):
    config = Config(data_dir=str(tmp_path / "library"))
    inaccessible = tmp_path / filename
    changed = tmp_path / "changed"
    changed.write_bytes(b"changed")
    original = Path.is_file
    with closing(Store(config)) as store, closing(Store(config)) as writer:
        _add_sketch(store, "a", inaccessible)
        _add_sketch(store, "z", changed)

        def inspect(path):
            if path == inaccessible:
                writer.edit_node("a", title="Renamed")
            return original(path)

        monkeypatch.setattr(Path, "is_file", inspect)
        report = stale_sweep(store, tmp_path)
        assert [row["id"] for row in report["missing"]] == ["a"]
        assert [row["id"] for row in report["stale"]] == ["z"]
        assert store.peek_node("a")["extra"]["referent_stale"]["reason"] == "referent-missing"
        assert store.peek_node("z")["extra"]["referent_stale"]["reason"] == "digest-mismatch"


def test_sketch_moves_between_inspection_and_read(tmp_path, monkeypatch):
    config = Config(data_dir=str(tmp_path / "library"))
    sketch = tmp_path / "sketch"
    sketch.write_bytes(b"gold")
    changed = tmp_path / "changed"
    changed.write_bytes(b"changed")
    original = Path.is_file

    def inspect(path):
        exists = original(path)
        if path == sketch and exists:
            path.rename(tmp_path / "moved")
        return exists

    with closing(Store(config)) as store:
        _add_sketch(store, "a", sketch)
        _add_sketch(store, "z", changed)
        monkeypatch.setattr(Path, "is_file", inspect)
        report = stale_sweep(store, tmp_path)
        assert [row["id"] for row in report["missing"]] == ["a"]
        assert [row["id"] for row in report["stale"]] == ["z"]
        with pytest.raises(FileNotFoundError):
            rebind(store, "a", tmp_path)

    with closing(Store(config)) as reopened:
        node = reopened.peek_node("a")
        assert node["referent"]["content_digest"] == GOLD
        assert node["content"] == "Note a"
        assert node["extra"]["referent_stale"]["reason"] == "referent-missing"
        assert reopened.peek_node("z")["extra"]["referent_stale"]["reason"] == "digest-mismatch"


def test_fresh_check_between_unrelated_writes(tmp_path, monkeypatch):
    config = Config(data_dir=str(tmp_path / "library"))
    sketch = tmp_path / "sketch"
    sketch.write_bytes(b"gold")
    original = Path.is_file

    with closing(Store(config, sqlite_timeout=0)) as store, closing(Store(config)) as writer:
        _add_sketch(store, "a", sketch)
        writer.add_node("Other", node_id="other", queue_embedding=False)
        changes = store.conn.total_changes
        after_edit = None

        def inspect(path):
            nonlocal after_edit
            if path == sketch and not writer.conn.in_transaction:
                writer.edit_node("other", title="Renamed")
                # The edit also enqueues the renamed note for embedding.
                after_edit = _library_state(writer)
                writer.conn.execute("BEGIN IMMEDIATE")
            return original(path)

        monkeypatch.setattr(Path, "is_file", inspect)
        try:
            report = stale_sweep(store, tmp_path)
            assert writer.conn.in_transaction
            assert report["fresh"] == report["checked"] == 1
            assert not store.conn.in_transaction
            assert store.conn.total_changes == changes
            assert _library_state(store) == after_edit
        finally:
            writer.conn.rollback()


@pytest.mark.parametrize("mode", ["staged", "batch"])
@pytest.mark.parametrize("target", ["a", "z"], ids=["inaccessible", "changed"])
@pytest.mark.parametrize("replace", [False, True], ids=["merge", "correct-dates"])
def test_sweep_during_metadata_imports(
    tmp_path, monkeypatch, inspection_error, mode, target, replace
):
    config = Config(data_dir=str(tmp_path / "library"))
    paths = {"a": tmp_path / "blocked", "z": tmp_path / "changed"}
    paths["z"].write_bytes(b"changed")
    if replace:
        # Correct three populated dates without changing the file binding.
        metadata = {
            "created_at": "2025-01-03T00:00:00Z",
            "asserted_at": "2025-01-02T00:00:00Z",
            "true_of": "2025-01-01T00:00:00Z",
        }
    else:
        metadata = {"intent": "Review", "domains": ["drawing"], "aka": ["Draft"]}
    records = [{"id": target, key: value} for key, value in metadata.items()]
    stages = [[record] for record in records] if mode == "staged" else [records]
    original = Path.is_file

    with closing(Store(config)) as store, closing(Store(config)) as writer:
        for key, path in paths.items():
            _add_sketch(store, key, path)
        update = store.atomic_extra_update

        def import_next():
            batch = stages.pop(0)
            assert import_records(writer, batch, replace=replace)["updated"] == len(batch)

        def inspect(path):
            # Commit one partial update per inspection, including any retries.
            if path == paths[target] and stages:
                import_next()
            return original(path)

        def mark(key, mutate):
            # Finish the remaining imports before the marker write even if
            # the sweep can reuse a check without another inspection.
            if key == target:
                while stages:
                    import_next()
            return update(key, mutate)

        monkeypatch.setattr(Path, "is_file", inspect)
        monkeypatch.setattr(store, "atomic_extra_update", mark)
        report = stale_sweep(store, base_dir=tmp_path)
        assert inspection_error and not stages
        assert report["checked"] == 2
        assert [entry["id"] for entry in report["missing"]] == ["a"]
        assert [entry["id"] for entry in report["stale"]] == ["z"]

    with closing(Store(config)) as reopened:
        for key, path in paths.items():
            node = reopened.peek_node(key)
            if key == target:
                assert {field: node[field] for field in metadata} == metadata
            assert node["content"] == f"Note {key}"
            assert node["referent"] == {
                "path": path.name, "digest_scope": "file", "content_digest": GOLD,
            }
            marker = node["extra"]["referent_stale"]
            assert marker["expected_digest"] == GOLD
            if key == "a":
                assert marker["reason"] == "referent-missing"
                assert marker["actual_digest"] is None
            else:
                assert marker["reason"] == "digest-mismatch"
                assert marker["actual_digest"] == sha256(b"changed").hexdigest()


@pytest.mark.parametrize("data", [b"gold", b"changed"], ids=["same-binding", "new-digest"])
def test_fresh_retry_clears_concurrently_imported_marker(tmp_path, monkeypatch, data):
    config = Config(data_dir=str(tmp_path / "library"))
    sketch = tmp_path / "sketch"
    sketch.write_bytes(data)
    digest = sha256(data).hexdigest()
    stages = [{"id": "a", "intent": "Review"}]
    if digest != GOLD:
        # A real digest replacement must invalidate the retry even though
        # the file itself never changes during the sweep.
        binding = {"path": sketch.name, "digest_scope": "file", "content_digest": digest}
        stages.append({"id": "a", "referent": binding})
    stages.append({"id": "a", "extra": {"referent_stale": {"reason": "upstream-stale"}}})
    original = Path.is_file
    with closing(Store(config)) as store, closing(Store(config)) as writer:
        _add_sketch(store, "a", sketch)

        def inspect(path):
            if path == sketch and stages:
                record = stages.pop(0)
                result = import_records(writer, [record], replace="referent" in record)
                assert result["updated"] == 1
            return original(path)

        monkeypatch.setattr(Path, "is_file", inspect)
        report = stale_sweep(store, tmp_path)
        assert not stages
        assert report["checked"] == report["fresh"] == 1
        assert [entry["id"] for entry in report["cleared"]] == ["a"]

    with closing(Store(config)) as reopened:
        node = reopened.peek_node("a")
        assert node["intent"] == "Review"
        assert node["referent"]["content_digest"] == digest
        assert "referent_stale" not in node["extra"]


@pytest.mark.parametrize("mode", ["staged", "batch"])
@pytest.mark.parametrize("target", ["a", "z"], ids=["inaccessible", "changed"])
def test_sweep_while_import_fills_missing_clocks(tmp_path, monkeypatch, mode, target):
    config = Config(data_dir=str(tmp_path / "library"))
    paths = {"a": "x" * 256, "z": "changed"}
    (tmp_path / paths["z"]).write_bytes(b"changed")
    sketches = [
        {"id": key, "title": f"Sketch {key}", "content": f"Note {key}",
         "referent": {"path": path, "digest_scope": "file", "content_digest": GOLD}}
        for key, path in paths.items()
    ]
    fields = {
        "intent": "Review",
        "asserted_at": "2026-01-02T00:00:00Z",
        "true_of": "2026-01-01T00:00:00Z",
    }
    updates = [{"id": target, field: value} for field, value in fields.items()]
    stages = [[record] for record in updates] if mode == "staged" else [updates]

    with closing(Store(config)) as store, closing(Store(config)) as writer:
        # Import the initial sketches because add_node would supply both clocks.
        assert import_records(store, sketches)["created"] == 2
        before = store.peek_node(target)
        assert before["asserted_at"] is None
        assert before["true_of"] is None
        original = Path.is_file
        update = store.atomic_extra_update

        def import_next():
            batch = stages.pop(0)
            assert import_records(writer, batch)["updated"] == len(batch)

        def inspect(path):
            if path == tmp_path / paths[target] and stages:
                import_next()
            return original(path)

        def mark(key, mutate):
            # A retry can reuse its observation before all three inspections.
            # Deliver any remaining fields just before it takes the write lock.
            if key == target:
                while stages:
                    import_next()
            return update(key, mutate)

        monkeypatch.setattr(Path, "is_file", inspect)
        monkeypatch.setattr(store, "atomic_extra_update", mark)
        report = stale_sweep(store, base_dir=tmp_path)
        assert not stages
        assert report["checked"] == 2
        assert [entry["id"] for entry in report["missing"]] == ["a"]
        assert [entry["id"] for entry in report["stale"]] == ["z"]

    with closing(Store(config)) as reopened:
        updated = reopened.peek_node(target)
        assert {field: updated[field] for field in fields} == fields
        for sketch in sketches:
            node = reopened.peek_node(sketch["id"])
            assert node["status"] == "active"
            assert node["content"] == sketch["content"]
            assert node["referent"] == sketch["referent"]
            marker = node["extra"]["referent_stale"]
            assert marker["expected_digest"] == GOLD
            if sketch["id"] == "a":
                assert marker["reason"] == "referent-missing"
                assert marker["actual_digest"] is None
            else:
                assert marker["reason"] == "digest-mismatch"
                assert marker["actual_digest"] == sha256(b"changed").hexdigest()


@pytest.mark.parametrize("clock", ["asserted_at", "true_of"])
def test_fresh_retry_counts_a_partially_dated_sketch(tmp_path, monkeypatch, clock):
    # A fresh file with no marker has no write to trigger another retry.
    config = Config(data_dir=str(tmp_path / "library"))
    path = tmp_path / ("x" * 255)
    path.write_bytes(b"gold")
    clocks = {"asserted_at": "2026-01-02T00:00:00Z", "true_of": "2026-01-01T00:00:00Z"}
    sketch = {"id": "a", "referent": {"path": path.name, "content_digest": GOLD}, **clocks}
    del sketch[clock]
    stages = [{"id": "a", "intent": "Review"}, {"id": "a", clock: clocks[clock]}]
    original = Path.is_file
    with closing(Store(config)) as store, closing(Store(config)) as writer:
        assert import_records(store, [sketch])["created"] == 1
        assert store.peek_node("a")[clock] is None

        def inspect(candidate):
            if candidate == path and stages:
                assert import_records(writer, [stages.pop(0)])["updated"] == 1
            return original(candidate)

        monkeypatch.setattr(Path, "is_file", inspect)
        report = stale_sweep(store, base_dir=tmp_path)
        assert not stages
        assert report["checked"] == report["fresh"] == 1
        node = store.peek_node("a")
        assert {key: node[key] for key in clocks} == clocks
        assert "referent_stale" not in node["extra"]


@pytest.mark.parametrize("during,initial,replacement", [
    ("inspection", b"lead", None),
    ("marker", b"lead", None),
    ("inspection", b"lead", b"gold"),
    ("marker", b"lead", b"gold"),
    ("inspection", b"lead", b"iron"),
    ("marker", b"lead", b"iron"),
    ("inspection", b"gold", b"silver"),
])
def test_sweep_rechecks_bytes_across_timestamp_changes(
    tmp_path, monkeypatch, inspection_error, during, initial, replacement
):
    from kindex import referent

    config = Config(data_dir=str(tmp_path / "library"))
    sketch = tmp_path / "changed"
    sketch.write_bytes(initial)
    edits = 0
    with closing(Store(config)) as store, closing(Store(config)) as writer:
        _add_sketch(store, "a", tmp_path / "blocked")
        _add_sketch(store, "z", sketch)
        writer.add_node("Other", node_id="other", queue_embedding=False)
        check = referent.check_node_referent
        update = store.atomic_extra_update

        def refresh():
            nonlocal edits
            edits += 1
            # A touch and a same-size rewrite look alike to stat(). Keep
            # touching the file on every retry, changing its bytes at most once.
            if replacement is not None and edits == 2:
                sketch.write_bytes(replacement)
            info = sketch.stat()
            os.utime(sketch, ns=(info.st_atime_ns, info.st_mtime_ns + 1_000_000_000))
            writer.edit_node("other", intent=f"Revision {edits}")

        def inspect(node, base):
            assert not store.conn.in_transaction
            result = check(node, base)
            if during == "inspection" and node["id"] == "z":
                refresh()
            return result

        def mark(key, mutate):
            if during == "marker" and key == "z":
                refresh()
            return update(key, mutate)

        monkeypatch.setattr(referent, "check_node_referent", inspect)
        monkeypatch.setattr(store, "atomic_extra_update", mark)
        report = stale_sweep(store, tmp_path)
        assert inspection_error and edits >= 2
        assert report["checked"] == 2
        assert [entry["id"] for entry in report["missing"]] == ["a"]

    with closing(Store(config)) as reopened:
        node = reopened.peek_node("z")
        assert node["referent"]["content_digest"] == GOLD
        assert node["content"] == "Note z"
        assert reopened.peek_node("other")["intent"] == f"Revision {edits}"
        data = initial if replacement is None else replacement
        assert sketch.read_bytes() == data
        if data == b"gold":
            assert report["fresh"] == 1 and not report["stale"]
            assert "referent_stale" not in node["extra"]
        else:
            assert [entry["id"] for entry in report["stale"]] == ["z"]
            marker = node["extra"]["referent_stale"]
            assert marker["reason"] == "digest-mismatch"
            assert marker["expected_digest"] == GOLD
            assert marker["actual_digest"] == sha256(data).hexdigest()
            assert report["stale"][0]["actual_digest"] == marker["actual_digest"]


@pytest.mark.parametrize("import_marker", [False, True])
def test_fresh_retry_accepts_imported_creation_date(tmp_path, monkeypatch, import_marker):
    config = Config(data_dir=str(tmp_path / "library"))
    sketch = tmp_path / "sketch"
    sketch.write_bytes(b"gold")
    binding = {"path": sketch.name, "digest_scope": "file", "content_digest": GOLD}
    created = "2026-01-01T00:00:00Z"
    stages = [{"id": "a", "intent": "Review"}, {"id": "a", "created_at": created}]
    if import_marker:
        stages[-1]["extra"] = {"referent_stale": {"reason": "upstream-stale"}}
    original = Path.is_file
    with closing(Store(config)) as store, closing(Store(config)) as writer:
        record = {"id": "a", "created_at": "", "referent": binding}
        assert import_records(store, [record])["created"] == 1
        assert store.peek_node("a")["created_at"] == ""

        def inspect(path):
            if path == sketch and stages:
                assert import_records(writer, [stages.pop(0)])["updated"] == 1
            return original(path)

        monkeypatch.setattr(Path, "is_file", inspect)
        report = stale_sweep(store, tmp_path)
        assert not stages
        assert report["checked"] == report["fresh"] == 1
        assert [entry["id"] for entry in report["cleared"]] == (["a"] if import_marker else [])

    with closing(Store(config)) as reopened:
        node = reopened.peek_node("a")
        assert node["created_at"] == created
        assert node["intent"] == "Review"
        assert node["referent"] == binding
        assert "referent_stale" not in node["extra"]


@pytest.mark.parametrize("during", ["inspection", "marker"])
def test_sweep_marks_repeated_atomic_saves(tmp_path, monkeypatch, inspection_error, during):
    config = Config(data_dir=str(tmp_path / "library"))
    sketch = tmp_path / "sketch"
    sketch.write_bytes(b"lead")
    digest = sha256(b"lead").hexdigest()
    saves = 0
    with closing(Store(config)) as store, closing(Store(config)) as writer:
        _add_sketch(store, "a", tmp_path / "blocked")
        _add_sketch(store, "z", sketch)
        store.verify_node("z", verified_by="reviewer", prov_method="source-check")
        assert node_trust_decision(store, store.peek_node("z")).eligible
        writer.add_node("Other", node_id="other", queue_embedding=False)
        original = Path.is_file
        update = store.atomic_extra_update

        def save():
            nonlocal saves
            # Like Vault._atomic_write, publish the same bytes under a new inode.
            assert not store.conn.in_transaction
            pending = tmp_path / "pending"
            pending.write_bytes(b"lead")
            pending.replace(sketch)
            saves += 1
            writer.edit_node("other", intent=f"Revision {saves}")

        def inspect(path):
            if during == "inspection" and path == sketch:
                save()
            return original(path)

        def mark(key, mutate):
            if during == "marker" and key == "z":
                save()
            return update(key, mutate)

        monkeypatch.setattr(Path, "is_file", inspect)
        monkeypatch.setattr(store, "atomic_extra_update", mark)
        report = stale_sweep(store, tmp_path)
        assert inspection_error and saves >= 2
        assert report["checked"] == 2
        assert [entry["id"] for entry in report["missing"]] == ["a"]
        assert [(entry["id"], entry["actual_digest"]) for entry in report["stale"]] == [
            ("z", digest)
        ]

    with closing(Store(config)) as reopened:
        node = reopened.peek_node("z")
        assert reopened.peek_node("other")["intent"] == f"Revision {saves}"
        assert node["content"] == "Note z" and node["referent"]["content_digest"] == GOLD
        marker = node["extra"]["referent_stale"]
        assert marker["reason"] == "digest-mismatch"
        assert marker["expected_digest"] == GOLD and marker["actual_digest"] == digest
        assert node_trust_decision(reopened, node).reason == "stale_referent"


@pytest.mark.parametrize("during", ["inspection", "marker", "same-marker", "atomic-replace"])
@pytest.mark.parametrize("replacement", [b"lead", b"silver"], ids=["same-size", "longer"])
def test_old_fresh_result_cannot_clear_after_rewrite(
    tmp_path, monkeypatch, during, replacement
):
    from kindex import referent

    config = Config(data_dir=str(tmp_path / "library"))
    sketch = tmp_path / "sketch"
    digest = sha256(replacement).hexdigest()
    monkeypatch.setattr("kindex.store._utc_now", lambda: "2026-01-01T00:00:00Z")
    with closing(Store(config)) as store, closing(Store(config)) as writer:
        _add_sketch(store, "z", sketch)
        store.verify_node("z", verified_by="reviewer", prov_method="source-check")
        if during in ("marker", "atomic-replace"):
            # Give the older sweep a missing marker to clear under the write lock.
            assert stale_sweep(store, tmp_path)["missing"]
        elif during == "same-marker":
            # The file can change back within the same clock tick. The two
            # mismatch markers then have identical digests and timestamps.
            sketch.write_bytes(replacement)
            assert stale_sweep(store, tmp_path)["stale"]
        before = store.peek_node("z")["extra"].get("referent_stale")
        sketch.write_bytes(b"gold")
        writer.add_node("Other", node_id="other", queue_embedding=False)
        check = referent.check_node_referent
        update = store.atomic_extra_update
        observations = 0

        def refresh():
            nonlocal observations
            observations += 1
            if observations <= 2:
                info = sketch.stat()
                os.utime(sketch, ns=(info.st_atime_ns, info.st_mtime_ns + 1_000_000_000))
                writer.edit_node("other", intent=f"Revision {observations}")
            elif during == "atomic-replace":
                # A touch of the old inode says nothing about a new file.
                pending = tmp_path / "pending"
                pending.write_bytes(replacement)
                pending.replace(sketch)
                writer.edit_node("other", intent="Replaced")
            elif observations == 3:
                sketch.write_bytes(replacement)
                newer = stale_sweep(writer, tmp_path)
                assert newer["stale"][0]["actual_digest"] == digest
                node = writer.peek_node("z")
                if during == "same-marker":
                    assert node["extra"]["referent_stale"] == before
                assert node_trust_decision(writer, node).reason == "stale_referent"

        def inspect(node, base):
            result = check(node, base)
            if during == "inspection" and result.status == "fresh":
                refresh()
            return result

        def mark(key, mutate):
            if during != "inspection" and observations < 3:
                refresh()
            return update(key, mutate)

        monkeypatch.setattr(referent, "check_node_referent", inspect)
        monkeypatch.setattr(store, "atomic_extra_update", mark)
        report = stale_sweep(store, tmp_path)
        assert observations == 3
        assert report["checked"] == 1 and report["fresh"] == 0
        assert report["cleared"] == []
        assert report["stale"][0]["actual_digest"] == digest

    with closing(Store(config)) as reopened:
        node = reopened.peek_node("z")
        assert node["extra"]["referent_stale"]["actual_digest"] == digest
        assert node_trust_decision(reopened, node).reason == "stale_referent"
        assert not reopened.conn.execute(
            "SELECT 1 FROM activity_log WHERE action = 'referent_fresh' AND target_id = 'z'"
        ).fetchone()


def test_overlapping_sweeps_agree_on_changed_sketch(tmp_path, monkeypatch):
    config = Config(data_dir=str(tmp_path / "library"))
    sketch = tmp_path / "sketch"
    sketch.write_bytes(b"lead")
    reports = []
    with closing(Store(config)) as store, closing(Store(config)) as writer:
        _add_sketch(store, "z", sketch)
        update = store.atomic_extra_update

        def mark(key, mutate):
            reports.append(stale_sweep(writer, tmp_path))
            return update(key, mutate)

        monkeypatch.setattr(store, "atomic_extra_update", mark)
        report = stale_sweep(store, tmp_path)
        assert reports and report == reports[-1]
        assert report["checked"] == 1
        assert report["stale"][0]["actual_digest"] == sha256(b"lead").hexdigest()
        assert store.conn.execute(
            "SELECT COUNT(*) FROM activity_log WHERE action = 'referent_stale' AND target_id = 'z'"
        ).fetchone()[0] == 1


def _publish(sketch, data):
    pending = sketch.with_suffix(".tmp")
    pending.write_bytes(data)
    pending.replace(sketch)


def _touch(sketch):
    info = sketch.stat()
    os.utime(sketch, ns=(info.st_atime_ns, info.st_mtime_ns + 1_000_000_000))


@pytest.mark.parametrize("during", ["inspection", "marker"])
def test_sweep_keeps_mismatch_across_mixed_saves(
    tmp_path, monkeypatch, inspection_error, during
):
    config = Config(data_dir=str(tmp_path / "library"))
    sketch = tmp_path / "sketch"
    sketch.write_bytes(b"lead")
    digest = sha256(b"lead").hexdigest()
    saves = 0
    with closing(Store(config)) as store, closing(Store(config)) as writer:
        _add_sketch(store, "a", tmp_path / "blocked")
        _add_sketch(store, "z", sketch)
        store.verify_node("z", verified_by="reviewer", prov_method="source-check")
        assert node_trust_decision(store, store.peek_node("z")).eligible
        writer.add_node("Other", node_id="other", queue_embedding=False)
        original = Path.is_file
        update = store.atomic_extra_update

        def save():
            nonlocal saves
            assert not store.conn.in_transaction
            saves += 1
            if saves % 2:
                _touch(sketch)
            else:
                _publish(sketch, b"lead")
            writer.edit_node("other", intent=f"Revision {saves}")

        def inspect(path):
            if during == "inspection" and path == sketch:
                save()
            return original(path)

        def mark(key, mutate):
            if during == "marker" and key == "z":
                save()
            return update(key, mutate)

        monkeypatch.setattr(Path, "is_file", inspect)
        monkeypatch.setattr(store, "atomic_extra_update", mark)
        report = stale_sweep(store, tmp_path)
        assert inspection_error and saves >= 2
        assert [entry["id"] for entry in report["missing"]] == ["a"]
        assert [(entry["id"], entry["actual_digest"]) for entry in report["stale"]] == [
            ("z", digest)
        ]
        assert report["checked"] == 2

    with closing(Store(config)) as reopened:
        node = reopened.peek_node("z")
        assert reopened.peek_node("other")["intent"] == f"Revision {saves}"
        assert node["content"] == "Note z" and node["referent"]["content_digest"] == GOLD
        assert node["extra"]["referent_stale"]["actual_digest"] == digest
        assert node_trust_decision(reopened, node).reason == "stale_referent"


@pytest.mark.parametrize("initial,final", [(b"gold", b"lead"), (b"lead", b"iron")])
def test_mixed_saves_can_also_change_the_digest(tmp_path, monkeypatch, initial, final):
    from kindex import referent

    config = Config(data_dir=str(tmp_path / "library"))
    sketch = tmp_path / "sketch"
    sketch.write_bytes(initial)
    check = referent.check_node_referent
    with closing(Store(config)) as store, closing(Store(config)) as writer:
        _add_sketch(store, "z", sketch)
        writer.add_node("Other", node_id="other", queue_embedding=False)
        edits = 0

        def inspect(node, base):
            nonlocal edits
            result = check(node, base)
            if edits < 3:
                edits += 1
                if edits == 3:
                    _publish(sketch, final)
                else:
                    _touch(sketch)
                writer.edit_node("other", intent=f"Revision {edits}")
            return result

        monkeypatch.setattr(referent, "check_node_referent", inspect)
        report = stale_sweep(store, tmp_path)
        assert sketch.read_bytes() == final
        digest = sha256(final).hexdigest()
        assert [entry["actual_digest"] for entry in report["stale"]] == [digest]
        assert store.peek_node("z")["extra"]["referent_stale"]["actual_digest"] == digest


@pytest.mark.parametrize("confirm_at", [1, 2, 3, 4])
def test_older_sweep_preserves_a_reconfirmed_mismatch(tmp_path, monkeypatch, confirm_at):
    config = Config(data_dir=str(tmp_path / "library"))
    sketch = tmp_path / "sketch"
    sketch.write_bytes(b"lead")
    digest = sha256(b"lead").hexdigest()
    with (
        closing(Store(config)) as older,
        closing(Store(config)) as newer,
        closing(Store(config)) as writer,
    ):
        _add_sketch(older, "z", sketch)
        older.verify_node("z", verified_by="reviewer", prov_method="source-check")
        writer.add_node("Other", node_id="other", queue_embedding=False)
        assert stale_sweep(older, tmp_path)["stale"][0]["actual_digest"] == digest
        _publish(sketch, b"gold")
        update = older.atomic_extra_update
        attempts = 0
        confirmations = []

        def mark(key, mutate):
            nonlocal attempts
            attempts += 1
            if attempts < confirm_at:
                _publish(sketch, b"gold")
                writer.edit_node("other", intent=f"Revision {attempts}")
            elif attempts == confirm_at:
                # A concurrent edit makes the newer sweep retry and recognize
                # the existing marker without changing its value or logging it.
                _publish(sketch, b"lead")
                original = Path.is_file

                def inspect(path):
                    if path == sketch:
                        writer.edit_node("other", intent="During confirmation")
                    return original(path)

                with monkeypatch.context() as nested:
                    nested.setattr(Path, "is_file", inspect)
                    confirmations.append(stale_sweep(newer, tmp_path))
            return update(key, mutate)

        monkeypatch.setattr(older, "atomic_extra_update", mark)
        report = stale_sweep(older, tmp_path)
        assert len(confirmations) == 1
        assert confirmations[0]["stale"][0]["actual_digest"] == digest
        assert report["cleared"] == [] and report["fresh"] == 0
        assert report == confirmations[0]

    with closing(Store(config)) as reopened:
        node = reopened.peek_node("z")
        assert node["extra"]["referent_stale"]["actual_digest"] == digest
        assert node_trust_decision(reopened, node).reason == "stale_referent"
        actions = reopened.conn.execute(
            "SELECT action FROM activity_log WHERE target_id = 'z' "
            "AND action IN ('referent_stale', 'referent_fresh')"
        )
        assert [action for (action,) in actions] == ["referent_stale"]


def test_file_replacement_alone_invalidates_a_pending_clear(tmp_path, monkeypatch):
    sketch = tmp_path / "sketch"
    with closing(Store(Config(data_dir=str(tmp_path / "library")))) as store:
        _add_sketch(store, "z", sketch)
        assert stale_sweep(store, tmp_path)["missing"]
        sketch.write_bytes(b"gold")
        update = store.atomic_extra_update

        def replace_before_clear(key, mutate):
            # No graph writer changes SQLite's data_version in this window.
            if sketch.read_bytes() == b"gold":
                _publish(sketch, b"lead")
            return update(key, mutate)

        with monkeypatch.context() as racing:
            racing.setattr(store, "atomic_extra_update", replace_before_clear)
            report = stale_sweep(store, tmp_path)

        digest = sha256(b"lead").hexdigest()
        assert report["cleared"] == [] and report["fresh"] == 0
        assert [entry["actual_digest"] for entry in report["stale"]] == [digest]
        assert store.peek_node("z")["extra"]["referent_stale"]["actual_digest"] == digest

        _publish(sketch, b"gold")
        assert [entry["id"] for entry in stale_sweep(store, tmp_path)["cleared"]] == ["z"]
        assert "referent_stale" not in store.peek_node("z")["extra"]


@pytest.mark.parametrize("updates", [3, 4, pytest.param(None, id="continuous")])
def test_sweep_tracks_growing_sketch(tmp_path, monkeypatch, inspection_error, updates):
    from kindex import referent

    config = Config(data_dir=str(tmp_path / "library"))
    sketch = tmp_path / "sketch"
    sketch.write_bytes(b"lead")
    check = referent.check_node_referent
    appends = 0
    with closing(Store(config)) as store, closing(Store(config)) as writer:
        _add_sketch(store, "a", tmp_path / "blocked")
        _add_sketch(store, "z", sketch)
        store.verify_node("z", verified_by="reviewer", prov_method="source-check")
        assert node_trust_decision(store, store.peek_node("z")).eligible
        writer.add_node("Progress", node_id="progress", queue_embedding=False)

        def append_revision():
            nonlocal appends
            with sketch.open("ab") as stream:
                stream.write(b"+")
            appends += 1
            writer.edit_node("progress", intent=f"Revision {appends}")

        def inspect(node, base):
            assert not store.conn.in_transaction
            if node["id"] != "z":
                return check(node, base)
            if updates is None:
                # Publish before every read so even the last observation
                # sees different bytes, with no quiet interval to wait for.
                append_revision()
                return check(node, base)
            result = check(node, base)
            if appends < updates:
                append_revision()
            return result

        monkeypatch.setattr(referent, "check_node_referent", inspect)
        report = stale_sweep(store, tmp_path)
        assert inspection_error and appends
        if updates is not None:
            assert appends == updates
        assert report["checked"] == 2
        assert [entry["id"] for entry in report["missing"]] == ["a"]
        digest = sha256(sketch.read_bytes()).hexdigest()
        assert [(entry["id"], entry["actual_digest"]) for entry in report["stale"]] == [
            ("z", digest)
        ]

    with closing(Store(config)) as reopened:
        assert reopened.peek_node("progress")["intent"] == f"Revision {appends}"
        node = reopened.peek_node("z")
        assert node["content"] == "Note z"
        assert node["referent"]["content_digest"] == GOLD
        marker = node["extra"]["referent_stale"]
        assert marker["reason"] == "digest-mismatch"
        assert marker["expected_digest"] == GOLD and marker["actual_digest"] == digest
        assert node_trust_decision(reopened, node).reason == "stale_referent"


@pytest.mark.parametrize("during", ["inspection", "marker"])
@pytest.mark.parametrize("updates,final", [
    (3, b"gold"), (4, b"gold"), (4, b"lead"), (5, b"gold"), (5, b"lead"),
])
def test_sweep_rechecks_restored_sketch_across_touches(
    tmp_path, monkeypatch, during, updates, final
):
    from kindex import referent

    config = Config(data_dir=str(tmp_path / "library"))
    sketch = tmp_path / "sketch"
    with closing(Store(config)) as store:
        _add_sketch(store, "z", sketch)
        assert stale_sweep(store, tmp_path)["missing"]
        sketch.write_bytes(b"gold")
        touches = 0

        def touch():
            nonlocal touches
            if touches < updates:
                touches += 1
                if touches == updates and final != b"gold":
                    # A same-size rewrite can look like another touch.
                    sketch.write_bytes(final)
                _touch(sketch)

        if during == "inspection":
            check = referent.check_node_referent

            def inspect(node, base):
                assert not store.conn.in_transaction
                result = check(node, base)
                touch()
                return result

            monkeypatch.setattr(referent, "check_node_referent", inspect)
        else:
            update = store.atomic_extra_update

            def touch_before_clear(key, mutate):
                touch()
                return update(key, mutate)

            monkeypatch.setattr(store, "atomic_extra_update", touch_before_clear)
        report = stale_sweep(store, tmp_path)
        assert touches == updates
        assert report["checked"] == 1 and not report["missing"]

    with closing(Store(config)) as reopened:
        node = reopened.peek_node("z")
        assert node["content"] == "Note z"
        assert node["referent"]["content_digest"] == GOLD
        if final == b"gold":
            assert report["fresh"] == 1 and not report["stale"]
            assert [entry["actual_digest"] for entry in report["cleared"]] == [GOLD]
            assert "referent_stale" not in node["extra"]
        else:
            digest = sha256(final).hexdigest()
            assert report["fresh"] == 0 and not report["cleared"]
            assert [entry["actual_digest"] for entry in report["stale"]] == [digest]
            assert node["extra"]["referent_stale"]["actual_digest"] == digest


@pytest.mark.parametrize("saves", [12, pytest.param(None, id="continuous")])
def test_contested_clear_does_not_block_later_sketch(tmp_path, monkeypatch, saves):
    from kindex import referent

    sketch = tmp_path / "restored"
    changed = tmp_path / "changed"
    with closing(Store(Config(data_dir=str(tmp_path / "library")))) as store:
        _add_sketch(store, "a", sketch)
        assert stale_sweep(store, tmp_path)["missing"]
        sketch.write_bytes(b"gold")
        changed.write_bytes(b"lead")
        _add_sketch(store, "z", changed)
        update = store.atomic_extra_update
        writes = 0

        def replace_before_clear(key, mutate):
            nonlocal writes
            if key != "a" or writes == saves:
                return update(key, mutate)
            # The read matched, but the path points to different bytes
            # whenever the sweep tries to restore trust.
            writes += 1
            _publish(sketch, b"lead")
            try:
                return update(key, mutate)
            finally:
                _publish(sketch, b"gold")

        # Model five milliseconds per save independently of machine speed.
        monkeypatch.setattr(referent, "monotonic", lambda: writes * 0.005)
        monkeypatch.setattr(store, "atomic_extra_update", replace_before_clear)
        report = stale_sweep(store, tmp_path)
        assert [row["id"] for row in report["stale"]] == ["z"]
        assert store.peek_node("z")["extra"]["referent_stale"]["reason"] == "digest-mismatch"
        if saves is None:
            assert writes and not report["cleared"]
            assert store.peek_node("a")["extra"]["referent_stale"]["reason"] == "referent-missing"
        else:
            assert writes == saves
            assert [row["id"] for row in report["cleared"]] == ["a"]
            assert "referent_stale" not in store.peek_node("a")["extra"]


@pytest.mark.parametrize("target,other_data,client", [
    pytest.param("a", b"gold", "store", id="inaccessible"),
    pytest.param("z", b"gold", "store", id="changed"),
    pytest.param("z", b"gold", "cli", id="separate-process"),
    pytest.param("z", b"gold", "alias", id="shared-database-link"),
    pytest.param("a", b"silver", "store", id="inaccessible-vs-changed"),
    pytest.param("z", b"silver", "store", id="different-changes"),
])
def test_overlapping_sweeps_report_files_in_their_own_workspace(
    tmp_path, monkeypatch, inspection_error, target, other_data, client
):
    config = Config(data_dir=str(tmp_path / "library"))
    paths = {"a": tmp_path / "blocked", "z": tmp_path / "changed"}
    paths["z"].write_bytes(b"lead")
    other_root = tmp_path / "other"
    other_root.mkdir()
    # The second workspace always records a finding on the other note.
    # It can also see a different revision of the target at the same path.
    (other_root / paths[target].name).write_bytes(other_data)
    if target == "a":
        (other_root / "changed").write_bytes(b"lead")
    original = Path.is_file
    overlaps = []
    other_config = config
    if client == "alias":
        other_config = Config(data_dir=str(tmp_path / "linked"))
        other_config.data_path.mkdir()
        (other_config.data_path / "kindex.db").symlink_to(config.data_path / "kindex.db")
    with closing(Store(config)) as store, closing(Store(other_config)) as other:
        for key, path in paths.items():
            _add_sketch(store, key, path)
            store.verify_node(key, verified_by="reviewer", prov_method="source-check")
            assert node_trust_decision(store, store.peek_node(key)).eligible
        before = _library_state(store)

        def other_sweep():
            if client != "cli":
                return stale_sweep(other, other_root)
            result = subprocess.run(
                [sys.executable, "-m", "kindex.cli", "stale", "--json",
                 "--base-dir", str(other_root), "--data-dir", config.data_dir],
                capture_output=True, text=True, timeout=10,
            )
            assert result.returncode == 0, result.stderr
            return json.loads(result.stdout)

        def inspect(path):
            if path == paths[target] and len(overlaps) < 5:
                overlaps.append(other_sweep())
            return original(path)

        monkeypatch.setattr(Path, "is_file", inspect)
        report = stale_sweep(store, tmp_path)
        assert inspection_error and overlaps
        for nested in overlaps:
            assert nested["checked"] == 2
            assert nested["fresh"] == int(other_data == b"gold")
            if other_data != b"gold":
                digests = {row["id"]: row["actual_digest"] for row in nested["stale"]}
                assert digests[target] == sha256(other_data).hexdigest()
        assert report["checked"] == 2
        assert [row["id"] for row in report["missing"]] == ["a"]
        assert [row["id"] for row in report["stale"]] == ["z"]

    with closing(Store(config)) as reopened:
        assert _library_state(reopened)[1:] == before[1:]
        for key, reason in (("a", "referent-missing"), ("z", "digest-mismatch")):
            node = reopened.peek_node(key)
            assert node["content"] == f"Note {key}"
            assert node["referent"]["content_digest"] == GOLD
            assert node["extra"]["referent_stale"]["reason"] == reason
            assert node["extra"]["referent_stale"]["expected_digest"] == GOLD
            expected = sha256(b"lead").hexdigest() if key == "z" else None
            assert node["extra"]["referent_stale"]["actual_digest"] == expected
            assert node_trust_decision(reopened, node).reason == "stale_referent"


@pytest.mark.parametrize("hold_lock", [False, True], ids=["during-log", "through-sweep"])
@pytest.mark.parametrize("clear", [False, True], ids=["mark", "clear"])
def test_locked_activity_log_does_not_interrupt_sweep(
    tmp_path, monkeypatch, inspection_error, hold_lock, clear
):
    config = Config(data_dir=str(tmp_path / "library"))
    sketch = tmp_path / ("restored" if clear else "blocked")
    fresh = tmp_path / "fresh"
    fresh.write_bytes(b"gold")
    original = Path.is_file
    with closing(Store(config, sqlite_timeout=0)) as store, closing(Store(config)) as writer:
        _add_sketch(store, "a", sketch)
        if clear:
            assert stale_sweep(store, tmp_path)["missing"]
            sketch.write_bytes(b"gold")
        _add_sketch(store, "z", fresh)
        before = _library_state(store)
        log = store._log
        attempted = []

        def inspect(path):
            if path == sketch:
                writer.atomic_extra_update("z", lambda extra: extra.update(progress=True))
            elif path == fresh:
                assert not store.conn.in_transaction
            return original(path)

        def log_while_busy(action, *args, **kwargs):
            attempted.append(action)
            writer.conn.execute("BEGIN IMMEDIATE")
            log(action, *args, **kwargs)
            if not hold_lock:
                writer.conn.rollback()

        monkeypatch.setattr(Path, "is_file", inspect)
        monkeypatch.setattr(store, "_log", log_while_busy)
        try:
            report = stale_sweep(store, tmp_path)
            assert writer.conn.in_transaction == hold_lock
        finally:
            writer.conn.rollback()
        action = "referent_fresh" if clear else "referent_stale"
        assert attempted == [action]
        assert not store.conn.in_transaction
        assert report["checked"] == 2 and report["fresh"] == 1 + int(clear)
        assert [entry["id"] for entry in report["cleared" if clear else "missing"]] == ["a"]
        assert not store.conn.execute(
            "SELECT 1 FROM activity_log WHERE action = ?", (action,)
        ).fetchone()

    with closing(Store(config)) as reopened:
        node, metadata, triggers = _library_state(reopened)
        assert (metadata, triggers) == before[1:]
        if clear:
            assert "referent_stale" not in node["extra"]
        else:
            assert inspection_error
            assert node["extra"]["referent_stale"]["reason"] == "referent-missing"
        assert node["referent"] == before[0]["referent"]


def _check_contested_sweep(config, report, before):
    assert report["checked"] == 2
    assert [entry["id"] for entry in report["missing"]] == ["a"]
    assert [entry["id"] for entry in report["stale"]] == ["z"]
    with closing(Store(config)) as reopened:
        node, metadata, triggers = _library_state(reopened)
        assert (metadata, triggers) == before[1:]
        assert node["content"] == "Note a" and node["referent"] == before[0]["referent"]
        missing = node["extra"]["referent_stale"]
        assert missing["reason"] == "referent-missing"
        assert missing["expected_digest"] == GOLD and missing["actual_digest"] is None
        changed = reopened.peek_node("z")
        assert changed["content"] == "Note z" and changed["referent"]["content_digest"] == GOLD
        marker = changed["extra"]["referent_stale"]
        assert marker["reason"] == "digest-mismatch"
        assert marker["actual_digest"] == sha256(b"lead").hexdigest()


def test_delayed_upsert_log_keeps_the_replacement_inspection(
    tmp_path, monkeypatch, inspection_error
):
    config = Config(data_dir=str(tmp_path / "library"))
    blocked = tmp_path / "blocked"
    changed = tmp_path / "changed"
    changed.write_bytes(b"lead")
    with closing(Store(config)) as store, closing(Store(config)) as writer:
        _add_sketch(store, "a", blocked)
        _add_sketch(store, "z", changed)
        # The upsert commits before the sweep starts. Its separate activity
        # insert can arrive after the sweep has inspected the replacement.
        pending = []
        with monkeypatch.context() as delayed:
            delayed.setattr(writer, "_log", lambda *args: pending.append(args))
            _add_sketch(writer, "a", blocked)
        assert [args[0] for args in pending] == ["add_node"]
        before = _library_state(store)
        is_file = Path.is_file

        def inspect(path):
            if path == blocked:
                if len(inspection_error) < 2:
                    writer.atomic_extra_update("z", lambda extra: extra.update(progress=True))
                elif pending:
                    writer._log(*pending.pop())
            return is_file(path)

        monkeypatch.setattr(Path, "is_file", inspect)
        report = stale_sweep(store, tmp_path)
        assert inspection_error and not pending

    _check_contested_sweep(config, report, before)


@pytest.mark.parametrize("length,busy", [
    pytest.param(234, False, id="234-control"),
    pytest.param(235, False, id="235-long-lock"),
    pytest.param(235, True, id="235-busy-library"),
])
def test_contested_sweep_with_long_link_target(
    tmp_path, monkeypatch, inspection_error, length, busy
):
    # SQLite can open both targets and their journals. Adding 21 bytes
    # to the second name would exceed the 255-byte component limit.
    config = Config(data_dir=str(tmp_path / "library"))
    config.data_path.mkdir()
    database = tmp_path / ("d" * length)
    database.touch()
    (config.data_path / "kindex.db").symlink_to(database)
    blocked = tmp_path / "blocked"
    changed = tmp_path / "changed"
    changed.write_bytes(b"lead")
    original = Path.is_file
    edits = []

    with closing(Store(config, sqlite_timeout=0)) as store, closing(Store(config)) as writer:
        _add_sketch(store, "a", blocked)
        _add_sketch(store, "z", changed)
        writer.add_node("Other", node_id="other", queue_embedding=False)
        before = _library_state(store)

        def inspect(path):
            if path in (blocked, changed) and len(edits) < 2:
                edits.append(writer.edit_node("other", intent=f"Edit {len(edits)}")["intent"])
            return original(path)

        monkeypatch.setattr(Path, "is_file", inspect)
        if busy:
            # A real library write failure must still reach the caller. Hold
            # the write lock through cleanup, then let the next sweep recover.
            update = store.atomic_extra_update

            def block_marker(key, mutate):
                writer.conn.execute("BEGIN IMMEDIATE")
                return update(key, mutate)

            with monkeypatch.context() as locked:
                locked.setattr(store, "atomic_extra_update", block_marker)
                try:
                    with pytest.raises(sqlite3.OperationalError, match="database is locked"):
                        stale_sweep(store, tmp_path)
                finally:
                    writer.conn.rollback()
            assert store.peek_node("a") == before[0]
            assert not store.conn.in_transaction

        report = stale_sweep(store, tmp_path)
        assert inspection_error and len(edits) == 2
        assert writer.peek_node("other")["intent"] == edits[-1]
        assert not store.conn.in_transaction

    _check_contested_sweep(config, report, before)


@pytest.mark.parametrize("layout", ["relocated", "no-new-files", "first-open-fails"])
def test_contested_sweep_uses_open_library_without_a_lock_file(
    tmp_path, monkeypatch, inspection_error, layout
):
    config = Config(data_dir=str(tmp_path / "library"))
    blocked = tmp_path / "blocked"
    changed = tmp_path / "changed"
    changed.write_bytes(b"lead")
    other_root = tmp_path / "other"
    other_root.mkdir()
    for path in (blocked, changed):
        (other_root / path.name).write_bytes(b"gold")

    with closing(Store(config)) as store, closing(Store(config)) as writer:
        _add_sketch(store, "a", blocked)
        _add_sketch(store, "z", changed)
        writer.add_node("Other", node_id="other", queue_embedding=False)
        before = _library_state(store)
        original = Path.is_file

        def inspect(path):
            if path == blocked:
                # The nested sweep attempts recovery during the outer read.
                writer.edit_node("other", intent=f"Edit {len(inspection_error)}")
                assert stale_sweep(writer, other_root)["fresh"] == 2
            return original(path)

        with monkeypatch.context() as racing:
            if layout == "relocated":
                moved = config.data_path.rename(tmp_path / "moved")
                config = Config(data_dir=str(moved))
            else:
                # Both WAL connections remain writable even if the directory
                # no longer allows new files. Model that without chmod.
                connect = sqlite3.connect

                def existing_only(path, *args, **kwargs):
                    if not Path(path).exists():
                        if layout == "first-open-fails":
                            racing.setattr(sqlite3, "connect", connect)
                        raise sqlite3.OperationalError("unable to open database file")
                    return connect(path, *args, **kwargs)

                racing.setattr(sqlite3, "connect", existing_only)
            racing.setattr(Path, "is_file", inspect)
            report = stale_sweep(store, tmp_path)
        assert inspection_error
        assert not store.conn.in_transaction and not writer.conn.in_transaction

    _check_contested_sweep(config, report, before)
