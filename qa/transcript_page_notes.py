"""Pure parser checks. Run with PYTHONPATH=src python3 qa/transcript_page_notes.py."""

import random
import unittest

from kindex.crib import parse_notes


START = "# Now\nPrêt ?\n# Restart\nOui.\n"
FINISH = "À toi.\n# End\n"
MISSING_TITLE = 'the notes have a reference without a title or text: ""'


class TestTranscriptPageNotes(unittest.TestCase):
    def assert_refused(self, text, reason):
        with self.assertRaises(ValueError) as error:
            parse_notes(text)
        self.assertEqual(str(error.exception), reason)

    def test_blank_titles(self):
        for suffix in ("\r\n", " \t\r\n", "\u00a0\n"):
            with self.subTest(suffix=suffix):
                self.assert_refused(START + "# Reference:" + suffix + FINISH, MISSING_TITLE)

    def test_titled_references(self):
        for field, title in (("Suite", "Suite"), (" \tSuite \t", "Suite"), ("À\u00a0toi", "À\u00a0toi")):
            with self.subTest(field=field):
                self.assertEqual(parse_notes(START + f"# Reference:{field}\n" + FINISH),
                                 ("Prêt ?", "Oui.", [(title, "À toi.")]))

    def test_second_headings(self):
        for name in ("Now", "Restart", "End"):
            with self.subTest(name=name):
                self.assert_refused(START + f"# {name}\r\n" + FINISH,
                                    f'the notes have a second "{name}" part')

    def test_quoted_headings_are_dialogue(self):
        for name in ("Now", "Restart", "End"):
            with self.subTest(name=name):
                self.assertEqual(parse_notes(START + f"> # {name}\r\n" + FINISH),
                                 ("Prêt ?", f"Oui.\n> # {name}\r\nÀ toi.", []))

    def test_crlf_page(self):
        text = ("# Now \t\r\nPrêt ?\r\nEncore ?\r\n# Restart\r\nOui.\r\n"
                "# Reference: \tScène  2 \t\r\nÀ toi.\r\nÀ moi.\r\n# End\t\r\n")
        self.assertEqual(parse_notes(text),
                         ("Prêt ?\r\nEncore ?", "Oui.", [("Scène  2", "À toi.\r\nÀ moi.")]))

    def test_transcript_pages(self):
        for seed in range(1, 11):
            rng = random.Random(seed)
            for step in range(50):
                with self.subTest(seed=seed, step=step):
                    self.check_page(rng)

    def check_page(self, rng):
        def newline():
            return rng.choice(("\n", "\r\n"))

        def heading(name):
            return f"# {name}" + rng.choice(("", " ", "\t ")) + newline()

        now = "Prêt ?" + newline() + "Un instant."
        restart = "Oui." + newline() + "  Encore une fois."
        text = heading("Now") + now + newline() + heading("Restart") + restart + newline()
        references = []
        for index in range(rng.randrange(4)):
            title = f"Scène  {index}"
            body = "À toi." + newline() + newline() + "À moi."
            text += heading("Reference:\t" + title) + body + newline()
            references.append((title, body))

        action = rng.choice(("complete", "empty title", "empty body", "Now", "Restart", "End"))
        end = "# End" + rng.choice(("", "\n", "\r\n"))
        if action == "complete":
            self.assertEqual(parse_notes(text + end), (now, restart, references))
        elif action == "empty title":
            self.assert_refused(text + heading("Reference: \t") + "Suite." + newline() + end,
                                MISSING_TITLE)
        elif action == "empty body":
            self.assert_refused(text + heading("Reference: Suite") + end,
                                'the notes have a reference without a title or text: "Suite"')
        else:
            self.assert_refused(text + heading(action) + "Suite." + newline() + end,
                                f'the notes have a second "{action}" part')


if __name__ == "__main__":
    unittest.main()
