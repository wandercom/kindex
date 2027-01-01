"""Session reporting must only validate its own metadata."""

import json
import random
from contextlib import closing

import pytest

from kindex.config import Config
from kindex.project_store import is_transient_workspace
from kindex.session_provenance import session_deferrals, session_indexing_allowed
from kindex.sessions import format_resume_context, start_tag
from kindex.store import Store


def deferred(source):
    return {"source": source, "cwd": "", "reason": "unknown_workspace",
            "disposition": "deferred"}


@pytest.mark.parametrize("separator", ["-", "--"])
@pytest.mark.parametrize("value", ["nest map", json.dumps(deferred("tern.jsonl"))])
def test_unrelated_metadata(tmp_path, separator, value):
    with closing(Store(Config(data_dir=str(tmp_path)))) as store:
        store.set_meta(f"ingest.session{separator}provenance.tern", value)
        assert session_deferrals(store) == []


@pytest.mark.parametrize("seed", range(10))
def test_mixed_metadata(tmp_path, seed):
    rng = random.Random(seed)
    config = Config(data_dir=str(tmp_path))
    expected = {}
    with closing(Store(config)) as store:
        for _ in range(50):
            prefix = rng.choice(("ingest.session_provenance.", "ingest.session-provenance.",
                                 "ingest.session--provenance.", "INGEST.session_provenance."))
            suffix = str(rng.randrange(5))
            key = prefix + suffix
            record = deferred(f"{prefix}{suffix}.jsonl")
            if prefix == "ingest.session_provenance.":
                if rng.choice([True, False]):
                    expected[key] = record
                else:
                    record.update(disposition="eligible", reason="canonical_workspace")
                    expected.pop(key, None)
                value = json.dumps(record)
            else:
                value = rng.choice(["nest map", json.dumps(record)])
            store.set_meta(key, value)
            assert sorted(session_deferrals(store), key=lambda r: r["source"]) == sorted(
                expected.values(), key=lambda r: r["source"])
            assert store.get_meta(key) == value


def test_deferral_and_project_handoffs_after_reopen(tmp_path, monkeypatch):
    config = Config(data_dir=str(tmp_path))
    transcript = tmp_path / "tern.jsonl"
    transcript.write_text("{}\n")
    # Treat only this source as ordinary even when TMPDIR is in a worktree.
    monkeypatch.setattr(
        "kindex.session_provenance.is_transient_workspace",
        lambda path: False if path == transcript else is_transient_workspace(path),
    )
    # A relative cwd stays unknown even inside an established checkout.
    cwd = "survey-workspace"
    projects = {"east": "count nests", "west": "map shoreline"}
    with closing(Store(config)) as store:
        for project, focus in projects.items():
            start_tag(store, "survey", focus=focus, project_path=str(tmp_path / project))
        assert not session_indexing_allowed(config, store, transcript, cwd=cwd)
        store.set_meta("ingest.session-provenance.tern", "nest map")

    with closing(Store(config)) as store:
        assert session_deferrals(store) == [dict(deferred(str(transcript)), cwd=cwd)]
        for project, focus in projects.items():
            context = format_resume_context(store, "survey", project_path=str(tmp_path / project))
            assert focus in context
            assert all(other not in context for other in projects.values() if other != focus)
