"""Omission diagnostics survive an envelope that cannot fit."""

from kindex.practical_memory import prepare
from practical_memory import native_support
from practical_memory.contract_assertions import COMPONENTS, FLAGS
from practical_memory.native_fixture import make_store


class TestPrepareOmissions(native_support.NativeFixture):
    def test_missing_retained_records_at_both_budgets(self):
        native_support.SEARCH_ROWS = []
        reader = make_store(self.run_root, read_only=True)
        self.addCleanup(reader.close)
        for limit in (1, 4096):
            with self.subTest(total_max_bytes=limit):
                result = prepare(reader, {
                    "scope": self.scope,
                    "evaluation_time": native_support.NOW,
                    "query": "pear",
                    "top_k": 1,
                    "features": {flag: flag == "continuity" for flag in FLAGS},
                    "retained_ids": ["a", "b"],
                    "budgets": {name: 1024 for name in COMPONENTS},
                    "total_max_bytes": limit,
                })
                self.assertEqual(result["status"], "partial")
                components = result["components"]
                expected = {name: [] for name in COMPONENTS}
                expected["continuity"] = [{"reason": "retained_unavailable", "count": 2}]
                if limit == 1:
                    expected["sources"] = [{"reason": "envelope_budget", "count": 1}]
                    self.assertEqual(result["model_text"], "")
                    self.assertEqual(result["utf8_bytes"], 0)
                    for component in components.values():
                        self.assertEqual(component["entries"], [])
                self.assertEqual(
                    {name: value["omissions"] for name, value in components.items()},
                    expected,
                )
