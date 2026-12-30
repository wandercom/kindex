"""Conversation isolation for hook-visible metadata."""

import unittest

from kindex.scoping import (
    extra_conversation_id,
    extra_matches_conversation,
    extra_scope,
    item_matches_conversation,
)


# Keep the expected precedence independent of the implementation.
ID_ALIASES = (
    "conversation_id",
    "conversationId",
    "chat_id",
    "chatId",
    "session_id",
    "sessionId",
    "thread_id",
    "threadId",
)


class TestScopingBoundaries(unittest.TestCase):
    def test_numeric_id_as_string(self):
        for alias in ID_ALIASES:
            with self.subTest(alias=alias):
                extra = {alias: 42}
                self.assertEqual(extra_conversation_id(extra), "42")
                self.assertTrue(extra_matches_conversation(extra, "42"))

    def test_first_populated_alias_wins(self):
        for earlier, later in zip(ID_ALIASES, ID_ALIASES[1:]):
            for value, expected in (("first", "first"), ("", "second"), (None, "second")):
                with self.subTest(earlier=earlier, later=later, value=value):
                    # Reverse insertion order to distinguish it from alias priority.
                    extra = {later: "second", earlier: value}
                    self.assertEqual(extra_conversation_id(extra), expected)

    def test_scope_normalization(self):
        for key in ("conversation_scope", "reminder_scope", "scope"):
            for marker in (" global\t", "GlObAl"):
                with self.subTest(key=key, marker=marker):
                    self.assertEqual(extra_scope({key: marker}), "global")

    def test_global_inclusion(self):
        for marker in ("global", "all"):
            for include in (True, False):
                with self.subTest(marker=marker, include=include):
                    actual = extra_matches_conversation(
                        {"scope": marker}, "current", include_global=include
                    )
                    self.assertIs(actual, include)

    def test_explicit_id_takes_priority_over_global_scope(self):
        for marker in ("global", "all"):
            extra = {"threadId": "target", "reminder_scope": marker}
            for current in ("other", None, ""):
                with self.subTest(marker=marker, current=current):
                    self.assertIs(extra_matches_conversation(extra, current), False)
            with self.subTest(marker=marker, current="target"):
                self.assertTrue(
                    extra_matches_conversation(extra, "target", include_global=False)
                )

    def test_missing_current_id_is_not_a_string_id(self):
        self.assertFalse(extra_matches_conversation({"chat_id": "None"}, None))

    def test_chat_scope_without_id_is_never_legacy(self):
        for marker in ("chat", "conversation", "session", "thread", " CHAT "):
            with self.subTest(marker=marker):
                self.assertFalse(
                    extra_matches_conversation({"scope": marker}, "current", include_legacy=True)
                )

    def test_item_respects_global_exclusion(self):
        item = {"extra": {"scope": "global"}}
        self.assertTrue(item_matches_conversation(item, "current"))
        self.assertFalse(item_matches_conversation(item, "current", include_global=False))
