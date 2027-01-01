"""Tests for vault loading, parsing, and writing."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from kindex.config import Config
from kindex.models import Edge, SkillNode, TopicNode
from kindex.vault import Vault, parse_frontmatter


class TestParseFrontmatter:
    def test_normal(self, tmp_path):
        f = tmp_path / "t.md"
        f.write_text("---\ntopic: foo\n---\nBody.")
        meta, body = parse_frontmatter(f)
        assert meta["topic"] == "foo"
        assert body == "Body."

    def test_no_frontmatter(self, tmp_path):
        f = tmp_path / "t.md"
        f.write_text("# Title\nBody.")
        meta, body = parse_frontmatter(f)
        assert meta == {}

    def test_crlf(self, tmp_path):
        f = tmp_path / "t.md"
        f.write_bytes(b"---\r\ntopic: bar\r\n---\r\nBody\r\n")
        meta, body = parse_frontmatter(f)
        assert meta["topic"] == "bar"
        assert "\r" not in body


class TestVaultLoad:
    def test_loads_topics(self, sample_vault):
        assert len(sample_vault.topics) == 4
        assert "alpha" in sample_vault.topics

    def test_loads_skills(self, sample_vault):
        assert "python" in sample_vault.skills
        assert sample_vault.skills["python"].level == "expert"

    def test_all_slugs(self, sample_vault):
        slugs = sample_vault.all_slugs()
        assert "alpha" in slugs
        assert "python" in slugs

    def test_forward_index(self, sample_vault):
        edges = sample_vault.edges_from("alpha")
        targets = {e.target for e in edges}
        assert "beta" in targets

    def test_reverse_index(self, sample_vault):
        # python skill connects to alpha
        incoming = sample_vault.edges_to("alpha")
        sources = {s for s, _ in incoming}
        assert "python" in sources

    def test_no_frontmatter_topic(self, sample_vault):
        delta = sample_vault.get("delta")
        assert not delta.has_frontmatter

    def test_extra_fields(self, sample_vault):
        beta = sample_vault.get("beta")
        assert beta.custom_field == "preserved value"


class TestVaultWrite:
    def test_save_topic(self, tmp_vault):
        node = TopicNode(topic="test", slug="test", title="Test", weight=0.5,
                         body="# Test\n\nContent.")
        tmp_vault.save_topic(node)
        tmp_vault.topics["test"] = node

        reloaded = Vault(tmp_vault.config).load()
        assert reloaded.get("test").title == "Test"

    def test_save_skill(self, tmp_vault):
        node = SkillNode(skill="go", slug="go", title="Go Development",
                         level="proficient", body="# Go\n\nContent.")
        tmp_vault.save_skill(node)
        tmp_vault.skills["go"] = node

        reloaded = Vault(tmp_vault.config).load()
        assert "go" in reloaded.skills
        assert reloaded.skills["go"].level == "proficient"

    def test_add_edge(self, tmp_vault):
        a = TopicNode(topic="a", slug="a", title="A", body="# A\n")
        b = TopicNode(topic="b", slug="b", title="B", body="# B\n")
        tmp_vault.save_topic(a)
        tmp_vault.save_topic(b)
        tmp_vault.topics["a"] = a
        tmp_vault.topics["b"] = b

        tmp_vault.add_edge("a", "b", 0.8, "test")

        reloaded = Vault(tmp_vault.config).load()
        edges = reloaded.edges_from("a")
        assert any(e.target == "b" for e in edges)


class TestVaultShortWrite(unittest.TestCase):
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
