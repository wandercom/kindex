"""Regression checks for partial writes during vault saves."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from kindex.config import Config
from kindex.models import SkillNode, TopicNode
from kindex.vault import Vault, parse_frontmatter


class VaultShortWriteTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.vault = Vault(Config(data_dir=directory.name))
        self.path = Path(directory.name) / "sample.md"
        self.path.write_bytes(b"Original topic")
        self.topic = TopicNode(path=self.path, body="éclair")

    def test_topic_split_utf8(self):
        # Empty metadata puts the first byte of é at the end of write one.
        with patch.object(TopicNode, "frontmatter_dict", return_value={}), patch(
            "kindex.vault.os.write", short_write
        ):
            self.vault.save_topic(self.topic)
        self.assertEqual(parse_frontmatter(self.path), ({}, "éclair"))
        self.assertEqual(self.path.read_bytes(), "---\n{}\n---\néclair\n".encode())

    def test_skill_repeated_short_writes(self):
        skill = SkillNode(path=self.path, skill="baking", body="éclair")
        with patch("kindex.vault.os.write", short_write):
            self.vault.save_skill(skill)
        self.assertEqual(parse_frontmatter(self.path), (skill.frontmatter_dict(), skill.body))

    def assert_original_preserved(self):
        self.assertEqual(self.path.read_bytes(), b"Original topic")
        self.assertEqual(list(self.vault.config.tmp_dir.iterdir()), [])

    def test_zero_progress(self):
        with patch("kindex.vault.os.write", side_effect=[0]):
            with self.assertRaises(OSError):
                self.vault.save_topic(self.topic)
        self.assert_original_preserved()

    def test_error_after_partial_write(self):
        def fail_after_first(fd, data):
            if os.fstat(fd).st_size:
                raise OSError("write failed")
            return short_write(fd, data)

        with patch("kindex.vault.os.write", fail_after_first):
            with self.assertRaisesRegex(OSError, "write failed"):
                self.vault.save_topic(self.topic)
        self.assert_original_preserved()


def short_write(fd, data, write=os.write):
    return write(fd, data[:12])


if __name__ == "__main__":
    unittest.main()
