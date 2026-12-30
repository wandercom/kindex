"""Regression coverage for directed links persisted in vault frontmatter."""

from random import Random
from tempfile import TemporaryDirectory
from unittest import TestCase

from kindex.config import Config
from kindex.graph import build_nx, weighted_bfs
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

    def test_relink_legacy_skill_preserves_last_duplicate(self):
        vault = self.make_vault()
        original = Edge(target="east", weight=0.5, reason="")
        other = Edge(target="west", weight=0.6, reason="Independent")
        edges = [original, Edge(target="east", weight=0.5, reason=""), other]
        vault.save_skill(SkillNode(slug="survey", connects_to=edges))
        vault.load()

        revised = Edge(target="east", weight=0.9, reason="Revised")
        for _ in range(2):
            vault.add_edge("survey", "east", 0.9, "Revised")
            for _ in range(2):
                vault.load()
                graph = build_nx(vault)
                # The directed graph retains the last saved duplicate.
                assert graph["survey"]["east"] == {"weight": 0.5, "reason": ""}
                visits = {visit.slug: visit for visit in weighted_bfs(vault, "survey")}
                assert visits["east"].edge_weight == revised.weight
                assert visits["east"].reason == revised.reason
                assert vault.edges_from("survey") == [revised, original, other]
                assert vault.get("survey").edge_to("east") == revised

    def test_legacy_skill_relink_lower_weight_updates_first_match(self):
        vault = self.make_vault()
        first = Edge(target="east", weight=0.9, reason="First")
        other = Edge(target="west", weight=0.6, reason="Independent")
        second = Edge(target="east", weight=0.8, reason="Second")
        vault.save_skill(SkillNode(slug="survey", connects_to=[first, other, second]))
        vault.load()
        assert vault.get("survey").edge_to("east") == first

        vault.add_edge("survey", "east", 0.3, "Revised")
        revised = Edge(target="east", weight=0.3, reason="Revised")
        for _ in range(2):
            vault.load()
            assert vault.edges_from("survey") == [revised, other, second]
            assert vault.get("survey").edge_to("east") == revised
            assert build_nx(vault)["survey"]["east"] == {"weight": 0.8, "reason": "Second"}
            visits = {visit.slug: visit for visit in weighted_bfs(vault, "survey")}
            assert visits["east"].edge_weight == second.weight
            assert visits["east"].reason == second.reason
            assert visits["west"].edge_weight == other.weight

    def test_legacy_skill_traversal_keeps_later_qualifying_edge(self):
        vault = self.make_vault()
        weak = Edge(target="east", weight=0.05, reason="First")
        strong = Edge(target="east", weight=0.8, reason="Second")
        vault.save_skill(SkillNode(slug="survey", connects_to=[weak, strong]))

        for _ in range(2):
            vault.load()
            assert vault.edges_from("survey") == [weak, strong]
            start, visit = weighted_bfs(vault, "survey")
            assert start.slug == "survey"
            assert visit.slug == "east"
            assert visit.edge_weight == strong.weight
            assert visit.reason == strong.reason

    def test_stronger_duplicate_keeps_second_hop_reachable(self):
        vault = self.make_vault()
        weak = Edge(target="east", weight=0.2, reason="First")
        strong = Edge(target="east", weight=0.9, reason="Second")
        vault.save_skill(SkillNode(slug="survey", connects_to=[weak, strong]))
        vault.load()
        vault.add_edge("east", "west", 0.4, "Next observation")

        for _ in range(2):
            vault.load()
            assert vault.edges_from("survey") == [weak, strong]
            start, east, west = weighted_bfs(vault, "survey")
            assert (start.slug, east.slug, west.slug) == ("survey", "east", "west")
            assert east.edge_weight == strong.weight
            self.assertAlmostEqual(west.cumulative_weight, 0.36)

    def test_legacy_topic_duplicates_still_update_first_matching_edge(self):
        vault = self.make_vault()
        first = Edge(target="east", weight=0.2, reason="First")
        second = Edge(target="east", weight=0.4, reason="Second")
        other = Edge(target="west", weight=0.6, reason="Independent")
        edges = [first, second, other]
        vault.save_topic(TopicNode(slug="control", connects_to=edges))
        vault.load()
        assert vault.get("control").edge_to("east") == first
        vault.add_edge("control", "east", 0.9, "Revised")

        revised = Edge(target="east", weight=0.9, reason="Revised")
        for _ in range(2):
            vault.load()
            assert vault.edges_from("control") == [revised, second, other]
            assert vault.get("control").edge_to("east") == revised
            assert build_nx(vault)["control"]["east"] == {"weight": 0.4, "reason": "Second"}
