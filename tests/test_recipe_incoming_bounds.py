"""Incoming chronology must be representable in UTC at both endpoints."""
from contextlib import closing
from random import Random

from practical_memory import reference_support as s


NOW = "2026-10-20T00:00:00Z"
LOW = "0001-01-01T00:00:00+00:01"
HIGH = "9999-12-31T23:59:59-00:01"


class TestIncomingBounds(s.Fixture):
    def note(self, key, when):
        self.add(key, "Independent observation " + key)
        self.store.update_node(key, title="Observation")
        # The native update API does not expose the text provenance column.
        with self.store.conn:
            self.store.conn.execute("UPDATE nodes SET prov_when=? WHERE id=?", (when, key))
        return key

    def check_reads(self, seed, expected, at=NOW):
        options = dict(mode="direct", evaluation_time=at, optional_limit=2)
        refs = [self.ref(seed)]
        with closing(self.reader()) as reader:
            resolved = s.api.resolve_references(
                reader, self.resolve_request(refs, **options), context=self.context, incoming_later=True
            )
        self.assertEqual(resolved["priority_refs"], refs)
        self.assertEqual([set(row["reference_ids"]) for row in resolved["optional"]],
                         [{key, seed} for key in expected])

        self.capture(self.new, at=NOW)
        with closing(self.reader()) as reader:
            expanded = s.api.expand_references(
                reader, self.expand_request(refs, optional_budget_bytes=32768, **options),
                context=self.context, incoming_later=True
            )
        self.assertEqual(self.source_ids(expanded), [seed])
        self.assertEqual(self.source_ids(expanded, "optional"), expected)
        for result in (resolved, expanded):
            self.assertEqual(result["counts"], {
                "optional_candidates": len(expected), "visited_nodes": 1 + len(expected),
                "inspected_corrections": 0, "inspected_contradictions": 0,
            })

    def test_offsets_landing_exactly_on_utc_limits(self):
        seed = self.note("first", "0001-01-01T00:01:00+00:01")
        later = self.note("last", "9999-12-31T23:58:59-00:01")
        self.store.add_edge(later, seed, edge_type="context_of", bidirectional=False)
        self.check_reads(seed, [later], at="9999-12-31T23:59:59Z")

        overflow = self.note("overflow", HIGH)
        self.store.add_edge(overflow, seed, edge_type="context_of", bidirectional=False)
        # A timestamp clamped to datetime.max would also qualify at this instant.
        self.check_reads(seed, [later], at="9999-12-31T23:59:59.999999Z")

    def test_incoming_bounds(self):
        for number in range(10):
            with self.subTest(seed=number):
                rng = Random(number)
                prefix = f"case-{number}-"
                seed = self.note(prefix + "seed", s.BEFORE)
                times = [LOW, HIGH, "0001-01-01T00:00:00Z", "9999-12-31T23:59:59Z"]
                rng.shuffle(times)
                for index, when in enumerate(times):
                    key = self.note(prefix + str(index), when)
                    self.store.add_edge(key, seed, edge_type="context_of", bidirectional=False)
                self.check_reads(seed, [])

                valid = []
                for when in ("2026-10-19T00:01:01+00:01", NOW):
                    key = self.note(prefix + "valid-" + str(rng.getrandbits(64)), when)
                    self.store.add_edge(key, seed, edge_type="context_of", bidirectional=False)
                    valid.append(key)
                self.check_reads(seed, sorted(valid))

                for suffix, when in (("low", LOW), ("high", HIGH)):
                    invalid = self.note(prefix + suffix, when)
                    self.store.add_edge(valid[0], invalid, edge_type="context_of", bidirectional=False)
                    self.check_reads(invalid, [])
