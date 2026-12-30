"""Regression tests for declared and implied edge weights during graph import."""

from contextlib import closing
from tempfile import TemporaryDirectory
from unittest import TestCase

from kindex.config import Config
from kindex.graph_transfer import import_records
from kindex.store import Store


class TestGraphTransferReverseWeights(TestCase):
    def import_weights(self, forward_options, reverse_edges=()):
        records = [
            {"id": "a", "title": "A", "edges": [{"to": "b", "weight": 0.75, **forward_options}]},
            {"id": "b", "title": "B", "edges": list(reverse_edges)},
        ]
        with TemporaryDirectory() as data_dir:
            config = Config(data_dir=data_dir)
            with closing(Store(config)) as store:
                import_records(store, records)
            with closing(Store(config)) as store:
                rows = store.conn.execute("SELECT from_id, to_id, weight FROM edges")
                return {(source, target): weight for source, target, weight in rows}

    def test_legacy_default_reduces_reverse_weight(self):
        weights = self.import_weights({})
        self.assertAlmostEqual(weights["a", "b"], 0.75)
        self.assertAlmostEqual(weights["b", "a"], 0.60)

    def test_bidirectional_true_reduces_reverse_weight(self):
        weights = self.import_weights({"bidirectional": True})
        self.assertAlmostEqual(weights["a", "b"], 0.75)
        self.assertAlmostEqual(weights["b", "a"], 0.60)

    def test_bidirectional_false_only_stores_forward_edge(self):
        weights = self.import_weights({"bidirectional": False})
        self.assertEqual(set(weights), {("a", "b")})
        self.assertAlmostEqual(weights["a", "b"], 0.75)

    def test_declared_reverse_keeps_its_own_weight(self):
        weights = self.import_weights({}, [{"to": "a", "weight": 0.35}])
        self.assertAlmostEqual(weights["a", "b"], 0.75)
        self.assertAlmostEqual(weights["b", "a"], 0.35)
