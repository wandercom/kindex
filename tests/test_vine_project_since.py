"""Project ingestion must filter each source before creating or updating its node."""

import os
from collections import Counter
from contextlib import closing
from datetime import datetime, timedelta, timezone
from random import Random

import pytest

from kindex.adapters.pipeline import IngestConfig, run_adapter
from kindex.adapters.projects import adapter
from kindex.config import Config
from kindex.project_store import set_project_knowledge_state
from kindex.store import Store


def _write(path, text, instant):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")
    os.utime(path, (instant.timestamp(), instant.timestamp()))


def _node_events(store):
    return Counter(
        (entry["action"], entry["target_id"])
        for entry in store.recent_activity(limit=100)
        if entry["action"] in {"add_node", "update_node", "delete_node"}
    )


def _import(root, graph, since, *, linked=False):
    cfg = Config(data_dir=str(root / graph), project_dirs=[str(root / "vines")])
    with closing(Store(cfg)) as store:
        prior = store.all_nodes()
        history = _node_events(store)
        result = run_adapter(adapter, store, IngestConfig(since=since), _config=cfg)
    with closing(Store(cfg)) as reopened:
        nodes = reopened.all_nodes()
        changes = _node_events(reopened) - history
        links = {
            frozenset((n["id"], edge["to_id"]))
            for n in nodes for edge in reopened.edges_from(n["id"])
        }
    assert not result.errors
    assert all(node["type"] == "project" for node in nodes)
    content = {n["id"]: n["content"] for n in nodes}
    if since is not None:
        # Only shoot has an eligible config that can update an existing project.
        added = content.keys() - {n["id"] for n in prior}
        expected = Counter(("add_node", node_id) for node_id in added)
        if result.updated:
            expected["update_node", "proj-vines-shoot"] = result.updated
        assert changes == expected
        if not result.total:
            assert nodes == prior
    pair = frozenset(("proj-vines-shoot", "proj-vines-twist"))
    assert links == ({pair} if linked else set())
    return result.created, result.updated, content


@pytest.mark.parametrize("seed", range(10))
def test_project_since(tmp_path, monkeypatch, seed):
    rng = Random(seed)
    # Seed 0 crosses leap day. Other seeds cover different month lengths and New Year.
    month = (3, 1, 2, 4, 5, 6, 7, 8, 9, 10)[seed]
    cutoff = datetime(2032, month, 1, tzinfo=timezone.utc)
    before = cutoff - timedelta(seconds=1)
    after = cutoff + timedelta(seconds=1)
    date = cutoff.date().isoformat()
    zone = timezone(timedelta(minutes=rng.choice([-480, -210, 330, 345, 600])))
    offset = cutoff.astimezone(zone).isoformat()
    utc = date + "T00:00:00Z"

    vines = tmp_path / "vines"
    coil = vines / "coil" / ".kin/config"
    _write(coil, "description: Climbed 12 cm", before)
    set_project_knowledge_state(vines / "coil", "established")
    monkeypatch.setattr("kindex.store._now", lambda: before.replace(tzinfo=None).isoformat())
    assert _import(tmp_path, "staged", date) == (0, 0, {})

    shoot = vines / "shoot" / ".kin/config"
    _write(shoot, "description: Opened a leaf", after)
    set_project_knowledge_state(vines / "shoot", "established")
    monkeypatch.setattr("kindex.store._now", lambda: after.replace(tzinfo=None).isoformat())
    fresh = {"proj-vines-shoot": "Opened a leaf"}
    assert _import(tmp_path, "staged", date) == (1, 0, fresh)

    # The older metadata must not overwrite the new Markdown on the same project.
    _write(vines / "twist/CLAUDE.md", "Wrapped the trellis", after)
    _write(vines / "twist/.kin/config",
           "description: Earlier observation\nconnects_to: [proj-vines-shoot]", before)
    _write(vines / "bud/CLAUDE.md", "Still dormant", before)
    _write(vines / "stem/.kin/config", "description: At midnight", cutoff)
    for name in ("twist", "bud", "stem"):
        set_project_knowledge_state(vines / name, "established")
    _write(vines / "draft/.kin/config", "description: Unapproved", after)

    expected = {**fresh, "proj-vines-twist": "Wrapped the trellis"}
    assert _import(tmp_path, "staged", offset) == (1, 1, expected)
    assert _import(tmp_path, "batch", utc) == (2, 0, expected)
    # Retrying writes eligible config metadata again. Unchanged Markdown is a no-op.
    assert _import(tmp_path, "batch", offset) == (0, 1, expected)

    _write(shoot, "description: Stale revision", before)
    assert _import(tmp_path, "staged", date) == (0, 0, expected)
    assert _import(tmp_path, "unfiltered", None, linked=True) == (5, 0, {
        "proj-vines-coil": "Climbed 12 cm",
        "proj-vines-shoot": "Stale revision",
        "proj-vines-twist": "Earlier observation",
        "proj-vines-bud": "Still dormant",
        "proj-vines-stem": "At midnight",
    })
    later = after + timedelta(seconds=1)
    _write(shoot, "description: Opened two leaves\nconnects_to: [proj-vines-twist]", later)
    monkeypatch.setattr("kindex.store._now", lambda: later.replace(tzinfo=None).isoformat())
    revised = {**expected, "proj-vines-shoot": "Opened two leaves"}
    assert _import(tmp_path, "staged", utc, linked=True) == (0, 1, revised)
    assert coil.read_text(encoding="utf-8") == "description: Climbed 12 cm\n"
    assert coil.stat().st_mtime == before.timestamp()
