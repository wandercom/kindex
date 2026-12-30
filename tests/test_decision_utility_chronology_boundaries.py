"""Chronology boundaries for decision-utility shadow replay."""

from unittest import TestCase

from pydantic import ValidationError

from kindex.decision_utility import DecisionUtilityRequest, shadow_decision_utility


SNAPSHOT = "2026-01-01T12:00:00Z"


def replay_request(*, cutoff_at=SNAPSHOT, evaluation_at="2026-01-01T13:00:00Z"):
    candidate = dict(node_id="candidate", source_sha256="a" * 64)
    scope = dict(graph_id="graph", context="review")
    feedback = dict(**scope, **candidate, source="human", verdict="useful")
    return DecisionUtilityRequest(
        **scope,
        cutoff_at=cutoff_at,
        snapshot_at=SNAPSHOT,
        snapshot_sha256="b" * 64,
        evaluation_at=evaluation_at,
        candidates=[dict(**candidate, baseline_rank=1, relevance=0.5)],
        baseline_ids=["candidate"],
        protected_ids=[],
        top_k=1,
        heldout_episode_id="heldout",
        training=[
            dict(**feedback, event_id="train", episode_id="prior", observed_at=SNAPSHOT)
        ],
        holdout=[
            dict(
                **feedback,
                event_id="judge",
                episode_id="heldout",
                observed_at="2026-01-01T12:30:00Z",
            )
        ],
    )


class TestShadowChronology(TestCase):
    def test_training_at_shared_cutoff_and_snapshot_counts(self):
        result = shadow_decision_utility(replay_request())

        self.assertEqual(result["candidates"][0]["positive"], 1)
        self.assertEqual(result["useful_candidate_count"], 1)

    def test_cutoff_one_microsecond_after_snapshot_is_invalid(self):
        with self.assertRaisesRegex(ValidationError, "Invalid shadow evaluation chronology"):
            replay_request(cutoff_at="2026-01-01T12:00:00.000001Z")

    def test_evaluation_at_snapshot_is_invalid(self):
        with self.assertRaisesRegex(ValidationError, "Invalid shadow evaluation chronology"):
            replay_request(evaluation_at=SNAPSHOT)
