"""Costume counts are ordinary text in a synthetic topic label."""

import json
import unittest

from kindex.channel_fixture import evaluate


class CostumeCounts(unittest.TestCase):
    def setUp(self):
        self.rows = {}
        self.line = 0

    def request(self, op, status="ok", **fields):
        self.line += 1
        item = {"actor": "admin-a", "scope": "channel-a", "op": op, **fields}
        result = evaluate(self.rows, self.line, json.dumps(item).encode())
        self.assertEqual(result["status"], status)
        if status != "ok":
            self.assertEqual(result["records"], [])
            return
        record, = result["records"]
        return record

    def create(self, label):
        return self.request(
            "create", id="cape", kind="topic", sourceRef="source-a",
            classification="restricted", label=label,
        )

    def check_label(self, record, label, version):
        self.assertEqual((record["id"], record["label"], record["version"]),
                         ("cape", label, version))

    def test_shortened_create_result(self):
        display = self.create("Capes 0")
        self.check_label(display, "Capes 0", 1)
        display["label"] = "0"
        self.check_label(self.request("list"), "Capes 0", 1)

    def test_mutating_archive_result_does_not_restore_topic(self):
        self.create("Capes 1")
        self.request(
            "create", id="hat", kind="topic", sourceRef="source-a",
            classification="restricted", label="Hats 2",
        )
        archived = self.request("archive", id="cape", expectedVersion=1)
        self.assertIs(archived["active"], False)
        archived["active"] = True

        for _ in range(2):
            self.assertEqual(self.request("list")["id"], "hat")

    def test_reads_and_rename_replay(self):
        display = self.create("Capes missing")
        self.check_label(display, "Capes missing", 1)
        display["label"] = "missing"
        self.check_label(self.request("list"), "Capes missing", 1)
        for seed in range(10):
            with self.subTest(seed=seed):
                label = f"Capes {seed}"
                version = seed + 2
                edit = dict(id="cape", expectedVersion=version - 1, label=label)
                renamed = self.request("rename", **edit)
                self.check_label(renamed, label, version)
                renamed["label"] = str(seed)
                self.check_label(self.request("list"), label, version)
                self.request("rename", status="conflict", **edit)
                self.request("rename", status="invalid-input", id="cape",
                             expectedVersion=version)
                for _ in range(2):
                    listed = self.request("list")
                    self.check_label(listed, label, version)
                    listed["label"] = str(seed)
                    projected = self.request(
                        "project", id="cape", destination="channel-a", screen="allow",
                    )
                    self.check_label(projected, label, version)
                    projected["label"] = str(seed)
                    self.check_label(self.request("list"), label, version)
