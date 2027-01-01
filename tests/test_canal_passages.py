"""Canonical evidence inputs with independently bound source titles."""

import random
import unittest

from kindex import correction_references as refs


def source(node_id, body, title):
    metadata = refs._metadata({"title": title, "domains": [], "extra": {}, "type": "concept"})
    reference = {
        "node_id": node_id,
        "graph_id": "00000000-0000-4000-8000-000000000001",
        "profile": "",
        "partition_id": "current",
        "body_sha256": refs._h(body.encode()),
        "metadata_sha256": refs._frame("metadata", metadata),
    }
    return {"reference": reference, "body": body, "metadata": metadata, "applicability": "current"}


def encode(sources, factored):
    payload = refs._evidence_empty()
    payload["sources"] = sources
    if factored:
        # Force the wire format even when factoring a single source costs more.
        common = sources[0]["metadata"].copy()
        if any(row["metadata"]["title"] != common["title"] for row in sources):
            del common["title"]
        payload["metadata_encoding"] = "recursive-common-with-source-delta/1"
        payload["metadata_common"] = common
        payload["sources"] = []
        for source_row in sources:
            row = source_row.copy()
            metadata = row.pop("metadata")
            row["metadata_delta"] = {k: v for k, v in metadata.items() if k not in common}
            payload["sources"].append(row)
    return refs._j(payload).decode()


class TestCanalPassages(unittest.TestCase):
    def check_titles(self, neighbors):
        for factored in (False, True):
            for title in ([], None, False, 0, {}, "", "x" * 200):
                with self.subTest(factored=factored, title=title):
                    sources = [*neighbors, source("m", "x", title)]
                    text = encode(sources, factored)
                    if isinstance(title, str):
                        self.assertEqual(refs.decode_evidence_text(text)["sources"], sources)
                    else:
                        with self.assertRaises(refs.ReferenceError) as caught:
                            refs.decode_evidence_text(text)
                        self.assertEqual(caught.exception.code, "invalid_evidence_text")

    def test_single_source(self):
        self.check_titles([])

    def test_shared_source_groups(self):
        for seed in range(10):
            rng = random.Random(seed)
            shared = source("shared", f"Canal {seed}", "Map")
            for passage in rng.sample(range(100), 3):
                with self.subTest(seed=seed, passage=passage):
                    neighbor = source(f"lock-{passage}", f"Passage {passage}", "Lock")
                    self.check_titles([shared, neighbor])
