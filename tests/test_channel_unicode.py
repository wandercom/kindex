"""Unicode rename regression tests for the disposable channel fixture."""

import json
from pathlib import Path
import subprocess
import sys
import unittest


FIXTURE = Path(__file__).resolve().parents[1] / "src/kindex/channel_fixture.py"


class ChannelUnicodeTests(unittest.TestCase):
    def check_rename(self, invalid, valid, *, escape_valid):
        target = {"actor": "admin-a", "scope": "channel-a"}
        rename = dict(target, op="rename", id="topic-a", expectedVersion=1)
        requests = [
            json.dumps(dict(rename, label=invalid)),
            json.dumps(dict(target, op="list")),
            json.dumps(dict(rename, label=valid), ensure_ascii=escape_valid),
        ]
        result = subprocess.run(
            [sys.executable, str(FIXTURE)],
            input=("\n".join(requests) + "\n").encode("utf-8"),
            capture_output=True,
            check=True,
        )
        rejected, listing, accepted = map(json.loads, result.stdout.splitlines())
        self.assertEqual(rejected["status"], "invalid-input")
        self.assertEqual(listing["status"], "ok")
        topic = next(row for row in listing["records"] if row["id"] == "topic-a")
        self.assertEqual((topic["label"], topic["version"]), ("topic-a", 1))
        self.assertEqual(accepted["status"], "ok")
        self.assertEqual(accepted["records"], [{**topic, "label": valid, "version": 2}])

    def test_lone_high_then_utf8_label(self):
        self.check_rename("\ud800", "猫", escape_valid=False)

    def test_lone_low_then_escaped_pair(self):
        self.check_rename("\udfff", "🐱", escape_valid=True)
