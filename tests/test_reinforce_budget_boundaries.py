"""Offline checks for reinforcement spending and queue retries."""

import math
import unittest
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from kindex import reinforce
from kindex.attention import _load_state
from kindex.config import AttentionConfig, Config
from kindex.llm import calculate_cost
from kindex.store import Store


CONVERSATION = "budget-test"
TRACE = "The agent sorted the sample rows."
LIMIT = 0.03125


class TestReinforceBudgetBoundaries(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.config = Config(
            data_dir=directory.name,
            attention=AttentionConfig(reinforce_enabled=True, reinforce_max_cost=LIMIT),
        )
        self.store = Store(self.config)
        self.addCleanup(self.store.close)
        self.client = Mock()
        self.client.messages.create.return_value = SimpleNamespace(
            content=[SimpleNamespace(text='{"observed": [], "missed": []}')],
            usage=SimpleNamespace(input_tokens=20, output_tokens=10),
        )
        ledger_factory = patch.object(reinforce, "BudgetLedger", autospec=True)
        self.addCleanup(ledger_factory.stop)
        self.ledger = ledger_factory.start().return_value
        self.ledger.can_spend.return_value = True
        estimate = patch("kindex.llm.estimate_cost", return_value=math.nextafter(LIMIT, 0.0))
        self.addCleanup(estimate.stop)
        self.estimate = estimate.start()

    def grade(self):
        return reinforce.reinforce_session(
            self.store, self.config, CONVERSATION, TRACE, client=self.client
        )

    def assert_ungraded(self):
        self.client.messages.create.assert_not_called()
        self.ledger.record.assert_not_called()
        self.assertNotIn("reinforced_at", _load_state(self.store, CONVERSATION))
        self.assertIsNone(self.store.get_meta(reinforce.REINFORCE_INFLIGHT_PREFIX + CONVERSATION))

    def assert_graded_once(self):
        self.client.messages.create.assert_called_once()
        self.ledger.record.assert_called_once()
        usage = self.client.messages.create.return_value.usage
        amount = calculate_cost(self.config.llm.model, usage)["amount"]
        self.assertGreater(amount, 0)
        self.assertEqual(self.ledger.record.call_args.args[0], amount)
        self.assertEqual(self.ledger.record.call_args.kwargs["conversation_id"], CONVERSATION)
        self.assertTrue(_load_state(self.store, CONVERSATION)["reinforced_at"])

    def test_global_budget_blocks_grading(self):
        self.ledger.can_spend.return_value = False
        self.assertEqual(self.grade(), {"status": "over_global_budget", "outcomes": []})
        self.assert_ungraded()

    def test_estimate_just_below_limit(self):
        self.assertEqual(self.grade()["status"], "ok")
        self.assert_graded_once()

    def test_estimate_at_limit(self):
        self.estimate.return_value = LIMIT
        self.assertEqual(self.grade()["status"], "ok")
        self.assert_graded_once()

    def test_estimate_just_above_limit_releases_claim(self):
        above = math.nextafter(LIMIT, math.inf)
        self.estimate.return_value = above
        self.assertEqual(self.grade(), {
            "status": "estimate_exceeds_budget", "estimate": above, "outcomes": [],
        })
        self.assert_ungraded()

    def test_global_budget_defers_queued_job_until_spending_resumes(self):
        self.check_deferred_job(prior_attempts=0)

    def test_global_budget_preserves_prior_oversized_attempt(self):
        self.check_deferred_job(prior_attempts=1)

    def check_deferred_job(self, prior_attempts):
        def drain():
            return reinforce.drain_reinforce_queue(self.store, self.config, client=self.client)

        self.assertTrue(reinforce.enqueue_reinforce(self.store, CONVERSATION, trace=TRACE))
        if prior_attempts:
            self.estimate.return_value = math.nextafter(LIMIT, math.inf)
            self.assertEqual(drain()["pending"], 1)
            self.assert_ungraded()
            job, = reinforce._read_queue(self.store.conn)
            self.assertEqual(job["attempts"], prior_attempts)
            self.estimate.return_value = math.nextafter(LIMIT, 0.0)
        self.ledger.can_spend.return_value = False
        blocked = drain()
        self.assertEqual(blocked["status"], "ok")
        self.assertEqual(blocked["graded"], 0)
        self.assertEqual(blocked["pending"], 1)
        self.assert_ungraded()
        job, = reinforce._read_queue(self.store.conn)
        self.assertEqual(job["conversation_id"], CONVERSATION)
        self.assertNotIn("lease", job)
        self.assertNotIn("leased_at", job)
        self.assertEqual(job.get("attempts", 0), prior_attempts)

        self.ledger.can_spend.return_value = True
        resumed = drain()
        self.assertEqual(resumed["graded"], 1)
        self.assertEqual(resumed["pending"], 0)
        self.assertEqual(drain()["status"], "empty")
        self.assert_graded_once()
