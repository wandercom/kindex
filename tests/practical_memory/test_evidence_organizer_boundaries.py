"""Validation and UTF-8 boundaries for the in-memory evidence organizer."""

import hashlib
import json
import unittest

from kindex.evidence_organizer import OrganizerError, decode, organize


def record(identifier, text):
    body = text.encode("utf-8")
    roles = ("actor", "scope", "conditions", "exceptions", "event_time", "report_time")
    return {
        "id": identifier,
        "source": {
            "node_id": "source-" + identifier,
            "source_sha256": hashlib.sha256(body).hexdigest(),
            "start_byte": 0,
            "end_byte": len(body),
            "valid_from": "2025-01-01T00:00:00Z",
            "valid_until": "2025-01-01T00:00:01Z",
        },
        "kind": "fact",
        "text": text,
        "roles": {role: [] for role in roles},
        "links": [],
    }


def request(*records):
    return {
        "query": "café",
        "records": list(records),
        "protected_ids": [],
        "budget_bytes": 16_384,
        "order": "native",
    }


def canonical(payload):
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


class TestOrganizerBoundaries(unittest.TestCase):
    def test_equal_validity_timestamps(self):
        item = record("a", "Green cup")
        req = request(item)
        self.assertEqual(organize(req)["included_ids"], ["a"])

        item["source"]["valid_until"] = item["source"]["valid_from"]
        with self.assertRaises(OrganizerError):
            organize(req)

    def test_unknown_association_target(self):
        item = record("a", "Green cup")
        item["links"] = [{"to": "b", "relation": "associated_with"}]
        req = request(item, record("b", "Blue saucer"))
        self.assertEqual(organize(req)["included_ids"], ["a", "b"])

        item["links"][0]["to"] = "missing"
        with self.assertRaises(OrganizerError):
            organize(req)

    def test_protected_ids_follow_input_order(self):
        req = request(record("b", "Blue saucer"), record("a", "Green cup"))
        req["protected_ids"] = ["b", "a"]
        self.assertEqual(organize(req)["included_ids"], ["b", "a"])

        req["protected_ids"].reverse()
        with self.assertRaises(OrganizerError):
            organize(req)

    def test_empty_envelope_budget(self):
        req = request()
        envelope = organize(req)["model_text"]
        self.assertEqual(decode(envelope), {"query": req["query"], "records": []})
        size = len(envelope.encode("utf-8"))

        exact = organize(dict(req, budget_bytes=size))
        self.assertEqual(exact["model_text"], envelope)
        self.assertEqual(exact["utf8_bytes"], size)
        self.assertEqual(exact["omissions"], [])

        short = organize(dict(req, budget_bytes=size - 1))
        self.assertEqual(short["model_text"], "")
        self.assertEqual(short["utf8_bytes"], 0)
        self.assertEqual(short["omissions"], [{"id": None, "reason": "envelope_budget"}])

    def test_decoder_utf8_limit(self):
        # Start with a five-digit end_byte so padding won't widen the length field.
        seed = organize(request(record("a", "x" * 10_000)))["model_text"]
        payload = json.loads(seed)
        row = payload["records"][0]
        overhead = len(seed.encode("utf-8")) - 10_000

        for size in (16_384, 16_385):
            item = record("a", "x" * (size - overhead))
            row[4] = item["text"]
            row[1] = [item["source"][key] for key in payload["schema"]["source"]]
            encoded = canonical(payload)
            self.assertEqual(len(encoded.encode("utf-8")), size)
            if size == 16_384:
                self.assertEqual(decode(encoded)["records"], [item])
            else:
                with self.assertRaises(OrganizerError):
                    decode(encoded)

    def test_decoder_rejects_whitespace_query(self):
        payload = json.loads(organize(request())["model_text"])
        self.assertEqual(decode(canonical(payload))["query"], "café")

        payload["query"] = " \t\n"
        with self.assertRaises(OrganizerError):
            decode(canonical(payload))
