"""Offline regression tests for standing instructions and per-question input costs."""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from kindex import answer


class StandingDirectiveTests(unittest.TestCase):
    def check_inactive(self, inactive_fields, **options):
        active = {
            "id": "current",
            "type": "directive",
            "prov_activity": "manual",
            "status": "active",
            "extra": {},
        }
        inactive = {**active, "id": "obsolete", **inactive_fields}
        store = Mock()
        store.all_nodes.return_value = [inactive, active]

        self.assertEqual(answer.standing_directives(store, **options), [active])

    def test_expired_default(self):
        self.check_inactive({"extra": {"expires": "2000-01-01"}})

    def test_expired_with_digest(self):
        self.check_inactive({"extra": {"expires": "2000-01-01"}}, digest=True)

    def test_superseded_default(self):
        self.check_inactive({"status": "superseded"})

    def test_superseded_with_digest(self):
        self.check_inactive({"status": "superseded"}, digest=True)


class QuestionInputLimitTests(unittest.TestCase):
    def setUp(self):
        self.client = Mock()
        self.client.messages.create.return_value = SimpleNamespace(content=[{"text": "ok"}])
        self.system = "Answer briefly."
        self.user = "Which color was selected?"
        self.schema = {"type": "object", "properties": {"color": {"type": "string"}}}
        self.cost = 64 + sum(
            answer.estimate_tokens(text)
            for text in (self.system, self.user, json.dumps(self.schema))
        )
        self.usage = [17, 23]
        self.addCleanup(answer._USAGE.reset, answer._USAGE.set(self.usage))

    def call_with_limit(self, limit):
        self.addCleanup(answer._INPUT_LIMIT.reset, answer._INPUT_LIMIT.set(limit))
        config = SimpleNamespace(llm=SimpleNamespace(provider="fake", model="test"))
        return answer._call(
            self.client, config, system=self.system, user=self.user, json_schema=self.schema,
            effort="", max_tokens=32, ledger=None, purpose="answer",
        )

    def test_exact_fit(self):
        self.assertEqual(self.call_with_limit(sum(self.usage) + self.cost), "ok")
        self.client.messages.create.assert_called_once()
        self.assertEqual(self.usage, [17, 23, self.cost])

    def test_one_token_over(self):
        with self.assertRaisesRegex(answer.BudgetExhausted, "Question input-token limit exhausted"):
            self.call_with_limit(sum(self.usage) + self.cost - 1)
        self.client.messages.create.assert_not_called()
        self.assertEqual(self.usage, [17, 23])
