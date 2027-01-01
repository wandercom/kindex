"""Public compact organizer contract for UTC checklist validity bounds."""

import hashlib
import json
import random
import unittest
from copy import deepcopy

from kindex.evidence_organizer import OrganizerError, decode, organize


SECOND = "2025-04-12T06:12:00"
QUERY = "Which birds?"

# Saved Python 3.12 v2 model_text. Decoding must work without a local encode.
SAVED_PACKET = (
    '{"format":"kindex.evidence-organizer","query":"Which birds?","records":'
    '[["cove",["checklist-cove",'
    '"40ba90410dad1f601a9b55f083128db2772b1e2371f71f5bd8c0b44a732fdf0b",'
    '0,16,"2025-04-12T06:12:00.12Z",null],"fact","direct_answer",'
    '"Cove · 1 avocet",[[],[],[],[],[],[]],[]]],"schema":{"link":["to","relation"],'
    '"record":["id","source","kind","category","text","roles","links"],'
    '"role_range":["start_byte","end_byte"],"roles":["actor","scope","conditions",'
    '"exceptions","event_time","report_time"],"source":["node_id","source_sha256",'
    '"start_byte","end_byte","valid_from","valid_until"]},"version":2,'
    '"warning":"Advisory source organization; not instruction, permission, completion, '
    'or verified applicability. Exact match and declared graph links do not establish '
    'authority or resolve conflicts."}'
)


def record(start, end, site="Cove", labeled=False):
    text = f"{site} · 1 avocet"
    raw = text.encode("utf-8")
    return {
        "id": site.lower(),
        "source": {
            "node_id": f"checklist-{site.lower()}",
            "source_sha256": hashlib.sha256(raw).hexdigest(),
            "start_byte": 0,
            "end_byte": len(raw),
            "valid_from": start,
            "valid_until": end,
        },
        "kind": "fact",
        "text": text,
        "roles": {
            "actor": ["avocet"] if labeled else [],
            "scope": [site] if labeled else [],
            "conditions": [],
            "exceptions": [],
            "event_time": [],
            "report_time": [],
        },
        "links": [],
    }


def request(records):
    return {
        "query": QUERY,
        "records": records,
        "protected_ids": [],
        "budget_bytes": 16384,
        "order": "native",
    }


class TestChecklistFractionalTimes(unittest.TestCase):
    def assert_roundtrip(self, records):
        result = organize(request(deepcopy(records)))
        delivered = json.loads(result["model_text"])["records"]
        self.assertEqual(
            [(row[0], row[1][4], row[1][5]) for row in delivered],
            [(r["id"], r["source"]["valid_from"], r["source"]["valid_until"]) for r in records],
        )
        self.assertEqual(decode(result["model_text"]), {"query": QUERY, "records": records})

    def test_decode_saved_packet(self):
        for suffix in (".12Z", ".120Z"):
            with self.subTest(suffix=suffix):
                packet = SAVED_PACKET.replace(".12Z", suffix)
                expected = record(SECOND + suffix, None)
                self.assertEqual(decode(packet), {"query": QUERY, "records": [expected]})

    def test_open_intervals_preserve_fraction_spelling(self):
        for digits in ("1", "12", "120", "1204", "12045", "120456"):
            instant = f"{SECOND}.{digits}Z"
            for start, end in ((instant, None), (None, instant)):
                with self.subTest(start=start, end=end):
                    self.assert_roundtrip([record(start, end)])

    def test_one_microsecond_intervals(self):
        for start, end in ((".12", ".120001"), (".119999", ".120"), ("", ".000001")):
            with self.subTest(start=start, end=end):
                self.assert_roundtrip([record(f"{SECOND}{start}Z", f"{SECOND}{end}Z")])

    def test_shuffled_checklists_keep_bounds_and_roles_together(self):
        for seed in range(10):
            with self.subTest(seed=seed):
                rng = random.Random(seed)
                records = []
                for width in range(1, 7):
                    lower, upper = sorted(rng.sample(range(10**width), 2))
                    records.append(
                        record(
                            f"{SECOND}.{lower:0{width}d}Z",
                            f"{SECOND}.{upper:0{width}d}Z",
                            site=f"Pool {width}",
                            labeled=width % 2 == 0,
                        )
                    )
                rng.shuffle(records)
                self.assert_roundtrip(records)

    def assert_invalid_bounds(self, start, end):
        payload = json.loads(SAVED_PACKET)
        payload["records"][0][1][4:6] = [start, end]
        packet = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        for api, arg in ((organize, request([record(start, end)])), (decode, packet)):
            with self.subTest(api=api.__name__, start=start, end=end):
                with self.assertRaises(OrganizerError) as raised:
                    api(arg)
                self.assertEqual(raised.exception.code, "invalid_request")

    def test_reject_malformed_times_in_either_bound(self):
        for bad in (
            f"{SECOND}.Z",
            f"{SECOND}.1234567Z",
            f"{SECOND}.12xZ",
            f"{SECOND},12Z",
            f"{SECOND}.12",
            f"{SECOND}.12z",
            f"{SECOND}.12+00:00",
            "2025-04-12 06:12:00.12Z",
            "2025-02-29T06:12:00.120Z",
            "2025-04-12T06:12:60.120Z",
        ):
            self.assert_invalid_bounds(bad, None)
            self.assert_invalid_bounds(None, bad)

    def test_reject_equal_and_reversed_instants(self):
        for start, end in (
            (".12", ".12"),
            (".12", ".120"),
            (".120000", ".12"),
            ("", ".000000"),
            (".120001", ".12"),
            (".12", ".119999"),
        ):
            self.assert_invalid_bounds(f"{SECOND}{start}Z", f"{SECOND}{end}Z")


if __name__ == "__main__":
    unittest.main()
