"""Cluster identity must survive unrelated display-title collisions."""

import random
from contextlib import closing

import pytest

from kindex import dream_deep
from kindex.config import Config
from kindex.store import Store


@pytest.fixture
def local_summary(monkeypatch):
    def summarise(cluster, *, timeout):
        return {"title": "Final beat", "content": "Lift the moon on the last cue."}

    monkeypatch.setattr(dream_deep, "_llm_summarise_cluster", summarise)


def _evidence(store, curtain_title):
    curtain = store.get_node("curtain")
    assert curtain["status"] == "active"
    assert curtain["title"] == curtain_title
    assert curtain["content"] == "Close the velvet curtain."

    supports = [
        source for source in ("rope", "light")
        for edge in store.edges_from(source)
        if edge["to_id"] == "moon" and edge["type"] == "supports"
    ]
    assert supports == ["rope", "light"]
    summaries = [
        node for node in store.all_nodes()
        if node["prov_source"] == dream_deep.CLUSTER_SUMMARY_SOURCE
    ]
    assert len(summaries) == 1
    summary = summaries[0]
    assert summary["status"] == "active"
    assert summary["title"] == "Final beat"
    assert summary["id"] != "curtain"
    members = sorted(
        edge["to_id"] for edge in store.edges_from(summary["id"])
        if edge["type"] == "context_of"
    )
    assert members == ["cue", "light", "moon", "rope"]
    return summary["id"], (len(supports), len(summaries), len(members))


def _organize(path, seed, curtain_title, staged):
    config = Config(data_dir=str(path))
    with closing(Store(config)) as store:
        store.add_node("Cue sheet", node_id="cue", domains=["stage"])
        store.add_node("Lift the moon", node_id="moon", domains=["stage"])
        store.add_edge("cue", "moon")
        notes = [("rope", "Check rigging"), ("light", "Spotlight ready")]
        random.Random(seed).shuffle(notes)
        for key, title in notes:
            store.add_node(title, node_id=key, domains=["stage"])
            store.add_edge(key, "moon", edge_type="supports")
        if staged:
            dream_deep.dream_deep(config, store)
        store.add_node(curtain_title, "Close the velvet curtain.", node_id="curtain")
        if not staged:
            dream_deep.dream_deep(config, store)
        first = _evidence(store, curtain_title)

    with closing(Store(config)) as store:
        assert dream_deep.dream_deep(config, store)["cluster_summaries"] == 0
        assert _evidence(store, curtain_title) == first
    return first[1]


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("curtain_title", ["Final beat", "Curtain call"])
def test_cluster_identity(tmp_path, local_summary, seed, curtain_title):
    staged = _organize(tmp_path / "staged", seed, curtain_title, staged=True)
    batch = _organize(tmp_path / "batch", seed, curtain_title, staged=False)
    assert staged == batch == (2, 1, 4)
