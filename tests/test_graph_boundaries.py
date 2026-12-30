"""Regression tests for graph traversal, analysis limits and recommendations."""

from contextlib import closing
from functools import partial
from unittest.mock import patch

from kindex import graph
from kindex.config import Config
from kindex.models import Edge, TopicNode
from kindex.store import Store


def test_two_hop_weight_includes_exact_cutoff(tmp_vault):
    tmp_vault.topics.update(
        start=TopicNode(connects_to=[Edge(target="middle", weight=0.5)]),
        middle=TopicNode(connects_to=[Edge(target="end", weight=0.5)]),
        end=TopicNode(),
    )

    hits = graph.weighted_bfs(tmp_vault, "start", min_weight=0.25)
    assert [(hit.slug, hit.depth, hit.cumulative_weight) for hit in hits] == [
        ("start", 0, 1.0),
        ("middle", 1, 0.5),
        ("end", 2, 0.25),
    ]
    above = graph.weighted_bfs(tmp_vault, "start", min_weight=0.2501)
    assert [hit.slug for hit in above] == ["start", "middle"]


def test_search_limits_multiple_matches(tmp_vault):
    tmp_vault.topics.update(
        atlas=TopicNode(title="Solar atlas"),
        guide=TopicNode(title="Solar guide"),
        solar=TopicNode(title="Solar charts"),
    )

    matches = graph.text_search(tmp_vault, "solar")
    assert len(matches) == 3
    assert matches[0][0] == "solar"
    assert graph.text_search(tmp_vault, "solar", top_k=0) == []
    assert graph.text_search(tmp_vault, "solar", top_k=1) == [matches[0]]


def test_stats_keep_semantic_total_when_analysis_is_capped(tmp_path):
    with closing(Store(Config(data_dir=str(tmp_path)))) as store:
        for name in ("Oak", "Ash", "Elm", "Pine"):
            store.add_node(name)
        store.add_node("Field notes", node_type="session")

        assert graph.build_nx_from_store(store, limit=2).number_of_nodes() == 2
        complete = graph.store_stats(store)
        capped_builder = partial(graph.build_nx_from_store, limit=2)
        with patch.object(graph, "build_nx_from_store", capped_builder):
            capped = graph.store_stats(store)

    for stats in (complete, capped):
        assert stats["nodes"] == stats["semantic_nodes"] == 4
        assert stats["stored_nodes"] == 5
    assert complete["truncated"] is False
    assert capped["truncated"] is True


def test_middle_bridge_ranks_first_on_four_node_path(tmp_path):
    with closing(Store(Config(data_dir=str(tmp_path)))) as store:
        for name in ("a", "b", "c", "d"):
            store.add_node(name, node_id=name)
        store.add_edge("a", "b")
        store.add_edge("b", "c")
        store.add_edge("c", "d")
        bridges = graph.store_bridges(store)

    assert {bridges[0]["from_id"], bridges[0]["to_id"]} == {"b", "c"}
    assert [edge["betweenness"] for edge in bridges] == [0.6667, 0.5, 0.5]


def test_trailheads_rank_branch_first_and_exclude_sinks(tmp_path):
    with closing(Store(Config(data_dir=str(tmp_path)))) as store:
        for name in ("start", "branch", "left", "right"):
            store.add_node(name, node_id=name)
        store.add_edge("start", "branch", bidirectional=False)
        store.add_edge("branch", "left", bidirectional=False)
        store.add_edge("branch", "right", bidirectional=False)
        trailheads = graph.store_trailheads(store)

    assert [node["id"] for node in trailheads] == ["branch", "start"]
    assert trailheads[0]["out_degree"] == 2


def test_suggestions_only_pair_distinct_components(tmp_path):
    with closing(Store(Config(data_dir=str(tmp_path)))) as store:
        store.add_node("River map", node_id="map")
        store.add_node("River survey", node_id="survey")
        store.add_node("River delta", node_id="delta")
        store.add_edge("map", "survey")
        suggestions = graph.suggest_cross_component_links(store)

    pairs = [sorted((link["id_a"], link["id_b"])) for link in suggestions]
    assert sorted(pairs) == [["delta", "map"], ["delta", "survey"]]
