"""Vault edge weights must survive refreshes and fresh loads."""

import random

import pytest

from kindex.config import Config
from kindex.models import Edge, SkillNode, TopicNode
from kindex.vault import Vault, parse_frontmatter


@pytest.mark.parametrize("node_type", [TopicNode, SkillNode])
@pytest.mark.parametrize("seed", range(10))
def test_weight_round_trip(tmp_path, node_type, seed):
    config = Config(data_dir=str(tmp_path))
    vault = Vault(config)
    vault.ensure_dirs()
    vault.save_topic(TopicNode(slug="bed", title="Garden"))
    source = node_type(slug="plot", title="Garden")
    save = vault.save_topic if node_type is TopicNode else vault.save_skill

    rng = random.Random(seed)
    weights = [0.0, 0.001, 0.5, 1.0]
    for expected in weights + rng.choices(weights, k=46):
        source.connects_to = [Edge(target="bed", weight=expected)]
        save(source)
        meta, _ = parse_frontmatter(source.path)
        assert meta["connects_to"] == [{"target": "bed", "weight": expected}]

        for graph in (vault.load(), Vault(config).load()):
            assert [(e.target, e.weight) for e in graph.edges_from("plot")] == [
                ("bed", expected)
            ]
            assert [(slug, e.target, e.weight) for slug, e in graph.edges_to("bed")] == [
                ("plot", "bed", expected)
            ]
