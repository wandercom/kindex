"""Deterministic interleavings around the expiry transaction."""

import unittest
from datetime import datetime, timedelta
from tempfile import TemporaryDirectory
from unittest.mock import patch

from kindex import coordination as coord
from kindex.config import Config
from kindex.store import Store


class ConversationExpiry(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        config = Config(data_dir=directory.name)
        self.writer = Store(config)
        self.addCleanup(self.writer.close)
        self.sweeper = Store(config)
        self.addCleanup(self.sweeper.close)
        self.deadline = datetime(2030, 1, 1, 10)
        self.now = self.deadline - timedelta(hours=1)
        clock = patch.object(coord, "_now_dt", side_effect=lambda: self.now)
        clock.start()
        self.addCleanup(clock.stop)
        self.room = coord.create_conversation(
            self.writer, "sample", ttl_minutes=60, created_by="alice"
        )

    def test_post_commits_after_selection(self):
        def sweep():
            self.assertEqual(coord.cleanup_expired_conversations(self.sweeper), 0)

        self.assert_renewal_survives(sweep)

    def test_expired_post_cannot_archive_renewed_room(self):
        def late_post():
            with self.assertRaisesRegex(ValueError, "Conversation expired"):
                coord.post_message(self.sweeper, self.room, "bob", "late")

        self.assert_renewal_survives(late_post)

    def assert_renewal_survives(self, attempt_archive):
        self.now = self.deadline - timedelta(seconds=1)
        post_update = self.writer.atomic_extra_update
        sweep_update = self.sweeper.atomic_extra_update

        def pause_post(node_id, mutate):
            self.now = self.deadline + timedelta(seconds=1)

            def resume_post(selected, archive):
                self.assertEqual(selected, node_id)
                post_update(node_id, mutate)
                before = self.sweeper.conn.total_changes
                try:
                    return sweep_update(selected, archive)
                finally:
                    self.assertEqual(self.sweeper.conn.total_changes, before)

            with patch.object(self.sweeper, "atomic_extra_update", resume_post):
                attempt_archive()

        with patch.object(self.writer, "atomic_extra_update", pause_post):
            message = coord.post_message(self.writer, self.room, "alice", "hello")
        room = self.sweeper.peek_node(self.room)
        self.assertEqual(room["status"], "active")
        self.assertEqual(room["extra"]["coord_status"], "active")
        self.assertEqual(room["extra"]["messages"], [message])
        self.assertEqual(room["extra"]["expires_at"], "2030-01-01T11:00:01")

    def test_expired_post_cleans_up_already_archived_node_once(self):
        coord.post_message(self.writer, self.room, "alice", "hello")
        self.now = self.deadline
        self.writer.update_node(self.room, status="archived")

        for error in ("Conversation expired", "Conversation is not active"):
            with self.assertRaisesRegex(ValueError, error):
                coord.post_message(self.writer, self.room, "bob", "late")
            self.assertEqual(coord.cleanup_expired_conversations(self.sweeper), 0)
            room = self.sweeper.peek_node(self.room)
            self.assertEqual(room["status"], "archived")
            self.assertEqual(room["extra"]["coord_status"], "ended")
            self.assertEqual(room["extra"]["message_count"], 1)
            self.assertEqual(room["extra"]["messages"], [])

    def test_generic_archive_after_selection_clears_messages_without_counting(self):
        coord.post_message(self.writer, self.room, "alice", "hello")
        self.now = self.deadline
        update = self.sweeper.atomic_extra_update

        def archive_first(node_id, mutate):
            self.writer.update_node(node_id, status="archived", content="Prior summary")
            return update(node_id, mutate)

        with patch.object(self.sweeper, "atomic_extra_update", archive_first):
            self.assertEqual(coord.cleanup_expired_conversations(self.sweeper), 0)
        room = self.writer.peek_node(self.room)
        self.assertEqual(room["status"], "archived")
        self.assertEqual(room["content"], "Prior summary")
        self.assertEqual(room["extra"]["coord_status"], "ended")
        self.assertEqual(room["extra"]["message_count"], 1)
        self.assertEqual(room["extra"]["messages"], [])

    def test_only_winning_sweeper_counts_expiry(self):
        coord.post_message(self.writer, self.room, "alice", "hello")
        self.now = self.deadline + timedelta(seconds=1)
        update = self.sweeper.atomic_extra_update

        def sweep_first(node_id, mutate):
            self.assertEqual(coord.cleanup_expired_conversations(self.writer), 1)
            return update(node_id, mutate)

        with patch.object(self.sweeper, "atomic_extra_update", sweep_first):
            self.assertEqual(coord.cleanup_expired_conversations(self.sweeper), 0)
        room = self.writer.peek_node(self.room)
        self.assertEqual(room["status"], "archived")
        self.assertEqual(room["extra"]["coord_status"], "ended")
        self.assertEqual(room["extra"]["messages"], [])
        self.assertEqual(room["extra"]["message_count"], 1)

    def test_deleted_selection_does_not_count_or_abort_sweep(self):
        coord.create_conversation(self.writer, "second", ttl_minutes=60, created_by="alice")
        self.now = self.deadline
        rows = coord._conversation_rows
        selected = []

        def select_then_delete(*args, **kwargs):
            result = rows(*args, **kwargs)
            selected.extend(row["id"] for row in result)
            self.assertEqual(len(selected), 2)
            self.writer.delete_node(selected[0])
            return result

        with patch.object(coord, "_conversation_rows", select_then_delete):
            self.assertEqual(coord.cleanup_expired_conversations(self.sweeper), 1)
        self.assertIsNone(self.sweeper.peek_node(selected[0]))
        remaining = self.sweeper.peek_node(selected[1])
        self.assertEqual(remaining["status"], "archived")
        self.assertEqual(remaining["extra"]["coord_status"], "ended")

    def test_interruption_before_commit_rolls_back_and_allows_retry(self):
        message = coord.post_message(self.writer, self.room, "alice", "hello")
        self.now = self.deadline
        update = self.sweeper.atomic_extra_update

        def interrupt(node_id, mutate):
            def fail_after_mutation(extra):
                mutate(extra)
                raise OSError("interrupted")

            return update(node_id, fail_after_mutation)

        with patch.object(self.sweeper, "atomic_extra_update", interrupt):
            with self.assertRaisesRegex(OSError, "interrupted"):
                coord.cleanup_expired_conversations(self.sweeper)
        room = self.writer.peek_node(self.room)
        self.assertEqual(room["status"], "active")
        self.assertEqual(room["extra"]["coord_status"], "active")
        self.assertEqual(room["extra"]["messages"], [message])
        self.assertEqual(coord.cleanup_expired_conversations(self.writer), 1)
        self.assertEqual(self.writer.peek_node(self.room)["status"], "archived")

    def test_interruption_after_commit_leaves_complete_archive(self):
        coord.post_message(self.writer, self.room, "alice", "hello")
        self.now = self.deadline
        update = self.sweeper.atomic_extra_update

        def interrupt(node_id, mutate):
            update(node_id, mutate)
            raise OSError("interrupted")

        with patch.object(self.sweeper, "atomic_extra_update", interrupt):
            with self.assertRaisesRegex(OSError, "interrupted"):
                coord.cleanup_expired_conversations(self.sweeper)
        self.assertEqual(coord.cleanup_expired_conversations(self.writer), 0)
        room = self.writer.peek_node(self.room)
        self.assertEqual(room["status"], "archived")
        self.assertEqual(room["content"], "Expired coordination conversation.")
        self.assertEqual(room["extra"]["coord_status"], "ended")
        self.assertEqual(room["extra"]["messages"], [])
        self.assertEqual(room["extra"]["message_count"], 1)

    def test_deletion_after_commit_observes_counted_archive(self):
        self.now = self.deadline
        update = self.sweeper.atomic_extra_update
        observed = []

        def delete_after_commit(node_id, mutate):
            result = update(node_id, mutate)
            observed.append(self.writer.peek_node(node_id)["status"])
            self.writer.delete_node(node_id)
            return result

        with patch.object(self.sweeper, "atomic_extra_update", delete_after_commit):
            self.assertEqual(coord.cleanup_expired_conversations(self.sweeper), 1)
        self.assertEqual(observed, ["archived"])
        self.assertIsNone(self.sweeper.peek_node(self.room))

    def test_creator_can_end_live_room(self):
        coord.post_message(self.writer, self.room, "alice", "hello")
        room = coord.end_conversation(self.writer, self.room, actor="alice")
        self.assertEqual(room["status"], "archived")
        self.assertEqual(room["extra"]["ended_by"], "alice")
        self.assertEqual(room["extra"]["messages"], [])
        self.assertEqual(room["extra"]["message_count"], 1)


if __name__ == "__main__":
    unittest.main()
