"""Offline regression checks for captions ending in Greek sigma."""

import json
import random
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from kindex.config import Config
from kindex.extract_eval import _is_grounded, build_sample, score_engine
from kindex.extractors import KeywordExtractor
from kindex.store import Store


def caption(title, separator, suffix="Α"):
    return f"Decision: {title}.{separator}{suffix}".ljust(199) + "!"


def cli(directory, *args):
    return subprocess.run(
        [sys.executable, "-m", "kindex.cli", *args, "--data-dir", str(directory)],
        capture_output=True, text=True, check=True, timeout=10,
    ).stdout


class GlyphGrounding(TestCase):
    def test_repeated_reads(self):
        for seed in range(10):
            with self.subTest(seed=seed):
                rows = [
                    dict(id=suffix, title=title, content=caption(title, "", suffix))
                    for title, suffix in (("ΤΥΠΟΣ", "Α"), ("ΚΥΚΛΟΣ", "Β"))
                ]
                random.Random(seed).shuffle(rows)
                rows.append(rows[0])
                for row in rows:
                    decision, = KeywordExtractor().extract(row["content"], []).decisions
                    self.assertEqual(decision["title"], row["title"])
                score = score_engine("keyword", rows)
                self.assertEqual((score.documents, score.items_proposed, score.items_grounded),
                                 (3, 3, 3))

    def test_canonical_equivalence_before_casefold(self):
        composed = "ᾄδω"
        reordered = "α\u0313\u0345\u0301δω"
        for proposal, source in ((composed, reordered), (reordered, composed)):
            with self.subTest(proposal=proposal):
                self.assertTrue(_is_grounded(proposal, caption(source, "")))
                # Reversing the words forces the longer caption through token overlap.
                self.assertTrue(_is_grounded(f"{proposal}μεν amber", f"amber {source}μεν"))

    def test_word_edges(self):
        self.assertFalse(_is_grounded("ΤΥΠΟΣ", "ΑΤΥΠΟΣ.Β"))
        self.assertFalse(_is_grounded("ΤΥΠΟΣ", "ΤΥΠΟΣΒ.Α"))
        self.assertTrue(_is_grounded("τύπος", "ΤΥ\u0301ΠΟΣ.Α"))

    def test_casefold_expansion_does_not_qualify_short_tokens(self):
        source = "decision: fuß rotbraun.".ljust(199) + "!"
        self.assertFalse(_is_grounded("Fuß rot", source))
        self.assertTrue(_is_grounded("Fuß rotbraun", source))
        self.assertTrue(_is_grounded("rotbraun Maß", source))

    def test_private_roundtrip(self):
        for separator in ("", " "):
            with self.subTest(separator=separator), TemporaryDirectory() as directory:
                root = Path(directory)
                source, dest = root / "source", root / "dest"
                content = caption("ΤΥΠΟΣ", separator)
                store = Store(Config(data_dir=str(source)))
                try:
                    store.add_node("ΤΥΠΟΣ", caption("ΚΥΚΛΟΣ", separator),
                                   node_id="caption", node_type="decision",
                                   audience="private", aka=["τύπος"])
                    store.add_node("Legend", node_id="legend")
                    store.add_edge("caption", "legend")
                    store.add_node("Other", "ΤΥΠΟΣ", node_id="unrelated")
                    store.update_node("caption", content=content)
                finally:
                    store.close()

                transfer = root / "graph.json"
                transfer.write_text(cli(source, "export", "--audience", "private",
                                        "--format", "json"), encoding="utf-8")
                cli(dest, "import", str(transfer))
                restored = Store(Config(data_dir=str(dest)))
                try:
                    row, = build_sample(restored)
                    self.assertEqual((row["title"], row["content"]), ("ΤΥΠΟΣ", content))
                finally:
                    restored.close()

                args = ("extract", "eval", "--engines", "keyword")
                plain = cli(dest, *args)
                self.assertRegex(plain, r"(?m)^\s*keyword\s+100\.0%")
                score = json.loads(cli(dest, *args, "--json"))["scores"]["keyword"]
                self.assertEqual(score["items_proposed"], 1)
                self.assertEqual(score["items_grounded"], 1)
                self.assertEqual(score["grounding_precision"], 1.0)
