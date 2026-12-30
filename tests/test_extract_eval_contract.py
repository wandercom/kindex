"""Offline contracts for sampling, extraction scoring, and engine selection."""

import sqlite3
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from kindex import extract_eval as evaluation
from kindex.extractors import ExtractionResult


class ExtractionEvalContract(TestCase):
    def test_sample_filters_before_limiting(self):
        conn = sqlite3.connect(":memory:")
        self.addCleanup(conn.close)
        conn.row_factory = sqlite3.Row
        conn.execute("CREATE TABLE nodes (id TEXT PRIMARY KEY, type, title, content, status)")
        # Both distractors sort before the eligible rows and would consume a slot.
        for node_id, status in [
            ("note-c", "active"),
            ("archived-note", "archived"),
            ("file-generated", "active"),
            ("note-b", "active"),
            ("note-a", "active"),
        ]:
            conn.execute(
                "INSERT INTO nodes VALUES (?, 'concept', ?, ?, ?)",
                (node_id, node_id, "Synthetic garden notes. " * 12, status),
            )

        sample = evaluation.build_sample(SimpleNamespace(conn=conn), limit=2)
        self.assertEqual(len(sample), 2)
        self.assertEqual([row["id"] for row in sample], ["note-a", "note-b"])

    def test_four_of_five_tokens_ground_a_paraphrase(self):
        item = "spring garden flowers bloom early"
        self.assertTrue(evaluation._is_grounded(item, "flowers bloom early in the garden"))
        self.assertFalse(evaluation._is_grounded(item, "flowers bloom in the garden"))

    @patch("kindex.extractors.get_extractor")
    def test_exact_title_threshold_counts_as_recall(self, get_extractor):
        get_extractor.return_value.extract.return_value = ExtractionResult(
            concepts=[{"title": "Planting dates"}]
        )
        sample = [{"id": "a", "title": "Planting calendar", "content": "Planting dates"}]
        with patch.object(evaluation, "_similar", return_value=evaluation.MATCH_THRESHOLD):
            score = evaluation.score_engine("trial", sample)
        self.assertEqual(score.documents_recalled, 1)

    @patch("kindex.extractors.get_extractor")
    def test_failure_counts_as_zero_and_scoring_continues(self, get_extractor):
        get_extractor.return_value.extract.side_effect = [
            RuntimeError("Cannot extract first document"),
            ExtractionResult(concepts=[{"title": "Seed storage"}]),
        ]
        sample = [
            {"id": "a", "title": "Harvest", "content": "Harvest dates"},
            {"id": "b", "title": "Seed storage", "content": "Seed storage tips"},
        ]
        score = evaluation.score_engine("trial", sample)
        self.assertEqual(score.to_dict()["errors"], 1)
        self.assertEqual(score.documents, 2)
        self.assertEqual(score.per_doc_best, [0.0, 1.0])
        self.assertEqual(score.recall, 0.5)

    def _evaluate_candidates(self, *candidates):
        def controlled_score(name, sample, **kwargs):
            recalled, grounded = {
                "keyword": (1, 50),
                "excessive": (2, 19),
                "boundary": (2, 20),
                "tied": (1, 50),
            }[name]
            return evaluation.EngineScore(
                engine=name, documents=len(sample), documents_recalled=recalled,
                items_proposed=100, items_grounded=grounded,
            )

        with (
            patch.object(evaluation, "build_sample", return_value=[{"id": "a"}, {"id": "b"}]),
            patch.object(evaluation, "score_engine", side_effect=controlled_score),
        ):
            return evaluation.run_eval(None, None, engines=("keyword", *candidates))

    def test_recall_gain_alone_cannot_pass_gate(self):
        verdict = self._evaluate_candidates("excessive")
        self.assertFalse(verdict["passes_gate"])

    def test_one_recall_gain_within_grounding_tolerance_passes_gate(self):
        verdict = self._evaluate_candidates("excessive", "boundary", "tied")
        gate = verdict["gate"]
        self.assertTrue(gate["boundary"]["clears_grounding_floor"])
        self.assertTrue(gate["boundary"]["beats_baseline"])
        self.assertTrue(gate["excessive"]["beats_title_recall"])
        self.assertFalse(gate["excessive"]["clears_grounding_floor"])
        self.assertFalse(gate["excessive"]["beats_baseline"])
        self.assertFalse(gate["tied"]["beats_baseline"])
        self.assertTrue(verdict["passes_gate"])
