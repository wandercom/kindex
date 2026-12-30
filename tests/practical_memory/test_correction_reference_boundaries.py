"""Offline boundary checks against a populated correction registry."""
import json

from . import reference_support as s


class TestCorrectionReferenceBoundaries(s.Fixture):
    def setUp(self):
        super().setUp()
        self.assertion_id = self.record()["id"]

    def retire(self, reason, assertion_id=None):
        return s.api.retire_correction(
            self.store, assertion_id or self.assertion_id,
            context=self.writer, reason=reason, recorded_at=s.NOW,
        )

    def test_retirement_reason_limit_counts_utf8_bytes(self):
        reason = "é" * 256
        self.assertEqual(len(reason.encode("utf-8")), 512)
        self.reject(lambda: self.retire(reason + "x"), code="invalid_request")

        receipt = self.retire(reason)
        self.assert_write(receipt, "retirement", self.assertion_id, self.writer)
        self.assertTrue(receipt["inserted"])
        row = self.store.conn.execute(
            "SELECT receipt_json FROM v8_correction_retirements WHERE assertion_id=?",
            (self.assertion_id,),
        ).fetchone()
        self.assertEqual(json.loads(row[0])["reason"], reason)

    def test_refused_retirements_preserve_original_receipt(self):
        original = self.retire("obsolete")
        self.reject(lambda: self.retire("replaced"), code="operation_conflict")
        self.reject(lambda: self.retire("obsolete", s.H("unknown")), code="unavailable")
        self.assertEqual(self.retire("obsolete"), dict(original, inserted=False))

    def test_sensitive_reason_is_rejected_before_insert(self):
        conn = self.store.conn
        changes = conn.total_changes
        self.reject(lambda: self.retire("Authorization: Bearer invented-fixture"), code="privacy_unavailable")
        # SQLite counts inserts even if the transaction is later rolled back.
        self.assertEqual(conn.total_changes, changes)
        self.assertIsNone(conn.execute("SELECT 1 FROM v8_correction_retirements").fetchone())

    def test_span_must_match_source_bytes_even_when_length_matches(self):
        assertion = self.assertion(claim="another-claim")
        span = assertion["from_spans"][0]
        span["literal"] = span["literal"].swapcase()
        self.assertEqual(len(span["literal"].encode("utf-8")), span["end_byte"] - span["start_byte"])
        self.reject(lambda: self.record(assertion), code="invalid_span")

    def test_distinct_entry_limit(self):
        refs = [self.ref(self.add(f"entry-{i}", f"Example {i}.")) for i in range(9)]
        result = self.resolve(self.resolve_request(refs[:8]))
        self.assertEqual(len(result["entries"]), 8)
        self.reject(lambda: self.resolve(self.resolve_request(refs)), code="invalid_request")

    def test_combined_expansion_budget_limit(self):
        request = self.expand_request([self.ref(self.new)], base_budget_bytes=32768, optional_budget_bytes=32768)
        self.assertIn(self.new, self.source_ids(self.expand(request)))
        request["base_budget_bytes"] += 1
        self.reject(lambda: self.expand(request), code="invalid_request")
