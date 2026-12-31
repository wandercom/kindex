"""Fixed native retrieval pools for the organizer's UTF-8 ID boundary."""
from practical_memory import native_support as native


class TestReceiptBounds(native.NativeFixture):
    def check_pool(self, key, *, relation=None, reverse=False, foreign=False):
        self.add_source(key, "trail", node_type="article",
                        project=self.project + "-other" if foreign else self.project)
        hits = [key]
        if relation:
            peer = self.add_source("ridge", "trail peer")
            self.store.add_edge(key, peer, edge_type=relation, bidirectional=False)
            hits.append(peer)
        if reverse:
            hits.reverse()
        self.hits(*hits)
        request = self.request(query="trail", top_k=len(hits))
        if not foreign and len(key.encode("utf-8")) > 128:
            self.rejects(request, code="unavailable")
            return

        result = self.organize(request)
        expected = [peer] if foreign else hits
        self.assertEqual(result["retrieval_ids"], expected)
        self.assertEqual(result["admitted_ids"], expected)
        self.assertCountEqual(result["organizer"]["included_ids"], expected)
        if foreign:
            self.assertNotIn(key, native.canon(result))
        elif relation:
            records = {record["id"]: record for record in self.decoded(result)}
            self.assertEqual(records[key]["links"], [{"to": peer, "relation": relation}])

    def test_ascii_limit(self):
        self.check_pool("ridge".ljust(128, "x"))

    def test_64_kib(self):
        self.check_pool("ridge".ljust(65536, "x"))

    def test_128_kib(self):
        self.check_pool("ridge".ljust(131072, "x"))

    def test_multibyte_limit(self):
        self.check_pool("é" * 64)

    def test_multibyte_over_by_one(self):
        self.check_pool("ridge" + "é" * 62)

    def test_oversized_correction_first(self):
        self.check_pool("ridge".ljust(129, "x"), relation="supersedes")

    def test_oversized_correction_last(self):
        self.check_pool("ridge" + "山" * 42, relation="supersedes", reverse=True)

    def test_valid_association_reversed(self):
        self.check_pool("ridge".ljust(128, "x"), relation="associated_with", reverse=True)

    def test_valid_correction(self):
        self.check_pool("ridge" + "山" * 41, relation="supersedes")

    def test_foreign_association_does_not_block_peer(self):
        self.check_pool("ridge".ljust(129, "x"), relation="associated_with", foreign=True)
