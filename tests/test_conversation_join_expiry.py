"""Regression checks for joining conversations before expiry cleanup."""

import unittest
from datetime import datetime, timezone
from tempfile import TemporaryDirectory
from unittest.mock import patch

from kindex import coordination
from kindex.config import Config
from kindex.store import Store


class ConversationJoinExpiry(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.store = Store(Config(data_dir=directory.name))
        self.addCleanup(self.store.close)
        clock = patch.object(coordination, "_now_dt", return_value=datetime(2026, 1, 1, 10))
        self.now = clock.start()
        self.addCleanup(clock.stop)
        self.room = coordination.create_conversation(
            self.store, "handoff", created_by="agent-a", ttl_minutes=5
        )

    def expire(self):
        self.now.return_value = datetime(2026, 1, 1, 10, 6)

    def members(self):
        return self.store.get_node(self.room)["extra"]["members"]

    def assert_join_rejected(self, ref):
        before = self.members()
        with self.assertRaisesRegex(ValueError, "Conversation expired"):
            coordination.join_conversation(self.store, ref, "agent-b")
        self.assertEqual(self.members(), before)

    def test_expired_by_name(self):
        self.expire()
        self.assert_join_rejected("handoff")

    def test_expired_by_id(self):
        self.expire()
        self.assert_join_rejected(self.room)

    def test_offset_expiry_by_name(self):
        self.store.atomic_extra_update(
            self.room, lambda extra: extra.update(expires_at="2026-01-01T10:05:00+00:00")
        )
        now = datetime(2026, 1, 1, 10, 6, tzinfo=timezone.utc)
        self.now.return_value = now.astimezone().replace(tzinfo=None)
        self.assert_join_rejected("handoff")

    def test_offset_expiry_by_id(self):
        self.store.atomic_extra_update(
            self.room, lambda extra: extra.update(expires_at="2026-01-01T10:05:00+00:00")
        )
        # The production clock returns local wall time without a timezone.
        start = datetime(2026, 1, 1, 10, tzinfo=timezone.utc)
        self.now.return_value = start.astimezone().replace(tzinfo=None)
        before = self.members()
        entry = coordination.join_conversation(self.store, self.room, "agent-b")
        self.assertEqual(self.members(), before + [entry])

        self.now.return_value = start.replace(minute=5).astimezone().replace(tzinfo=None)
        with self.assertRaisesRegex(ValueError, "Conversation expired"):
            coordination.join_conversation(self.store, self.room, "agent-c")
        self.assertEqual(self.members(), before + [entry])

    def test_expires_after_lookup(self):
        update = self.store.atomic_extra_update

        def delayed_update(node_id, mutate):
            self.expire()
            return update(node_id, mutate)

        with patch.object(self.store, "atomic_extra_update", delayed_update):
            self.assert_join_rejected("handoff")

    def test_expires_while_reading_members(self):
        self.now.return_value = datetime(2026, 1, 1, 10, 4, 59, 999999)
        members_of = coordination._members_of

        def delayed_members(extra):
            members = members_of(extra)
            self.now.return_value = datetime(2026, 1, 1, 10, 5, 1)
            return members

        with patch.object(coordination, "_members_of", delayed_members):
            self.assert_join_rejected("handoff")

    def test_live_join_is_idempotent(self):
        before = self.members()
        entry = coordination.join_conversation(self.store, "handoff", "agent-b")
        self.assertEqual(coordination.join_conversation(self.store, self.room, "agent-b"), entry)
        self.assertEqual(self.members(), before + [entry])


if __name__ == "__main__":
    unittest.main()
