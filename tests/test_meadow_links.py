"""Regression coverage for directed links persisted in vault frontmatter."""

from random import Random
from tempfile import TemporaryDirectory
from unittest import TestCase

from kindex.config import Config
from kindex.graph import build_nx
from kindex.models import Edge, SkillNode, TopicNode
from kindex.vault import Vault


class MeadowLinksTest(TestCase):
    def make_vault(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        vault = Vault(Config(data_dir=directory.name))
        vault.ensure_dirs()
        for slug in ("east", "west"):
            vault.save_topic(TopicNode(slug=slug, title="Meadow observations"))
        return vault

    def test_replay_and_update(self):
        for kind in ("skill", "topic"):
            for seed in range(10):
                with self.subTest(kind=kind, seed=seed):
                    self.check_replay(self.make_vault(), kind, seed)

    def check_replay(self, vault, kind, seed):
        rng = Random(seed)
        if kind == "skill":
            vault.save_skill(SkillNode(slug="survey"))
        else:
            vault.save_topic(TopicNode(slug="survey"))
        vault.load()

        target, other = rng.sample(["east", "west"], 2)
        control = Edge(target=other, weight=0.25, reason="Separate observation")
        updates = [(0.5, ""), (rng.uniform(0.6, 0.9), "grass " * 800), (0.1, "")]
        for i, (weight, reason) in enumerate(updates):
            for _ in range(2):
                vault.add_edge("survey", target, weight, reason)
            if i == 0:
                vault.add_edge("survey", other, control.weight, control.reason)

            expected = Edge(target=target, weight=weight, reason=reason)
            for _ in range(2):
                vault.load()
                assert vault.edges_to(target) == [("survey", expected)]
                assert vault.edges_to(other) == [("survey", control)]
                assert vault.edges_from("survey") == [expected, control]
                graph = build_nx(vault)
                assert graph.number_of_edges() == 2
                assert graph["survey"][target] == {"weight": weight, "reason": reason}
                assert graph["survey"][other] == {"weight": 0.25, "reason": control.reason}

    def test_relink_legacy_skill_updates_last_matching_edge(self):
        vault = self.make_vault()
        first = Edge(target="east", weight=0.2, reason="First")
        stale = Edge(target="east", weight=0.4, reason="Second")
        other = Edge(target="west", weight=0.6, reason="Independent")
        vault.save_skill(SkillNode(slug="survey", connects_to=[first, stale, other]))
        vault.load()
        vault.add_edge("survey", "east", 0.9, "Revised")

        revised = Edge(target="east", weight=0.9, reason="Revised")
        for _ in range(2):
            vault.load()
            assert vault.edges_from("survey") == [first, revised, other]
            assert build_nx(vault)["survey"]["east"] == {"weight": 0.9, "reason": "Revised"}
