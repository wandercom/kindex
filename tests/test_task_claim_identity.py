"""Run with PYTHONPATH=src python -B checks/task_claim_identity.py."""

import os
import time
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch

from kindex import tasks
from kindex.config import Config
from kindex.store import Store
from kindex.task_service import execute, repair_task_owners


class ClaimIdentityTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.store = Store(Config(data_dir=directory.name))
        self.addCleanup(self.store.close)
        self.owner = dict(project_path=directory.name, agent="alice", session_id="s1")
        self.other = dict(self.owner, agent="alice:s1", session_id="s2")
        created = execute(self.store, "create", {"title": "T", "operation_id": "create"},
                          self.owner, source_tool="kindex.task_execute")
        self.assertTrue(created["ok"], created)
        self.task_id = created["task"]["id"]

    def operate(self, operation, scope, **args):
        return execute(self.store, operation, dict(id=self.task_id, operation_id=operation, **args),
                       scope, source_tool="kindex.task_execute")

    def test_session_claim(self):
        result = self.operate("claim", self.owner, ttl_minutes=60)
        self.assertTrue(result["ok"], result)
        before = tasks.get_task(self.store, self.task_id)
        self.assertEqual(before["extra"]["claim"]["agent"], "alice:s1")
        for operation in ("release", "update", "complete", "cancel"):
            with self.subTest(operation=operation):
                args = {"title": "Changed"} if operation == "update" else {}
                result = self.operate(operation, self.other, **args)
                self.assertFalse(result["ok"], result)
                self.assertEqual(tasks.get_task(self.store, self.task_id), before)
        result = execute(self.store, "release", {"id": self.task_id, "operation_id": "own-release"},
                         self.owner, source_tool="kindex.task_execute")
        self.assertTrue(result["ok"], result)
        self.assertNotIn("claim", tasks.get_task(self.store, self.task_id)["extra"])

    def repair(self, owner, *, historical=False):
        tasks.claim_task(self.store, self.task_id, "claude")
        self.assertTrue(repair_task_owners(self.store, owner["agent"]))
        if historical:
            # Reproduce the old record while retaining its original audit row.
            self.remove_marker("repaired_from")

    def remove_marker(self, field):
        def remove(extra):
            extra["claim"].pop(field, None)

        self.store.atomic_extra_update(self.task_id, remove)

    def before_upgrade(self):
        self.remove_marker("session_id")
        with tasks.transaction(self.store):
            self.store.conn.execute(
                "UPDATE meta SET value=json_remove(value,'$.operation','$.result.task.claim.session_id') "
                "WHERE key GLOB 'task.operation.*'")

    def test_unmarked_service_claim_without_repair(self):
        self.assertTrue(self.operate("claim", self.owner)["ok"])
        self.before_upgrade()
        self.assertFalse(self.operate("release", self.other)["ok"])
        self.assertTrue(self.operate("release", self.owner)["ok"])

    def test_pre_upgrade_explicit_null_note(self):
        self.assertTrue(self.operate("claim", self.owner, note=None, ttl_minutes=60)["ok"])
        self.before_upgrade()
        before = tasks.get_task(self.store, self.task_id)
        self.assertIsNone(before["extra"]["claim"]["note"])
        self.assertFalse(self.operate("release", self.other)["ok"])
        self.assertEqual(tasks.get_task(self.store, self.task_id), before)
        self.assertTrue(self.operate("release", self.owner)["ok"])

    def test_unverified_historical_receipt_denies_both_identities(self):
        self.refresh_before_upgrade()
        with tasks.transaction(self.store):
            self.store.conn.execute(
                "UPDATE meta SET value=json_set(value,'$.request_digest',?) "
                "WHERE key GLOB 'task.operation.*' "
                "AND json_extract(value,'$.result.operation_id')='refresh-42'", ("0" * 64,))
        before = tasks.get_task(self.store, self.task_id)
        for scope in (self.other, self.owner):
            result = self.operate("release", scope)
            self.assertFalse(result["ok"], result)
            self.assertIn("Cannot verify historical claim", result["error"]["message"])
            self.assertEqual(tasks.get_task(self.store, self.task_id), before)

    def test_claim_written_once_with_session(self):
        before = tasks.get_task(self.store, self.task_id)
        persist = tasks._write_task

        def check_marker(store, node):
            self.assertEqual(node["extra"]["claim"]["session_id"], "s1")
            return persist(store, node)

        with patch.object(tasks, "_write_task", side_effect=check_marker) as write:
            result = self.operate("claim", self.owner)
        self.assertTrue(result["ok"], result)
        write.assert_called_once()
        self.assertEqual(result["task"]["version"], before["extra"]["task_version"] + 1)
        self.assertEqual(tasks.get_task(self.store, self.task_id)["extra"]["claim"],
                         result["task"]["claim"])

    def test_direct_colon_holder(self):
        tasks.claim_task(self.store, self.task_id, self.other["agent"])
        self.assertFalse(self.operate("release", self.owner)["ok"])
        self.assertTrue(self.operate("release", self.other)["ok"])

    def test_global_repair_after_edit_in_another_session(self):
        tasks.update_task(self.store, self.task_id, scope="global")
        self.repair(self.other, historical=True)
        self.assertTrue(self.operate("update", self.other, priority=1)["ok"])
        later = dict(self.other, session_id="later", include_global=True,
                     project_path=os.path.join(self.owner["project_path"], "second"))
        self.assertTrue(self.operate("release", later)["ok"])

    def test_reconcile_cannot_cancel_repaired_claim(self):
        created = execute(self.store, "reconcile", {
            "operation_id": "initial", "items": [{"title": "Item", "external_id": "item"}]
        }, self.owner, source_tool="kindex.task_execute")
        self.task_id = created["tasks"][0]["id"]
        self.repair(self.other)
        before = tasks.get_task(self.store, self.task_id)
        result = execute(self.store, "reconcile", {
            "operation_id": "remove", "items": [], "cancel_missing": True
        }, self.owner, source_tool="kindex.task_execute")
        self.assertFalse(result["ok"], result)
        self.assertEqual(tasks.get_task(self.store, self.task_id), before)

    def test_expired_global_claim_can_be_taken_over(self):
        self.task_id = tasks.create_task(self.store, "Shared", scope="global")
        self.owner["include_global"] = True
        self.refresh_before_upgrade()
        other = dict(self.other, include_global=True,
                     project_path=os.path.join(self.owner["project_path"], "second"))
        with patch.object(tasks, "_claim_expired", return_value=True):
            result = self.operate("claim", other)
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["task"]["claim"]["agent"], "alice%3As1:s2")

    def test_pre_marker_owner(self):
        self.repair(self.owner, historical=True)
        result = self.operate("release", self.owner)
        self.assertTrue(result["ok"], result)
        self.assertNotIn("claim", tasks.get_task(self.store, self.task_id)["extra"])

    def test_pre_marker_colon_owner(self):
        self.repair(self.other, historical=True)
        self.assertFalse(self.operate("release", self.owner)["ok"])
        self.assertTrue(self.operate("update", self.other, title="Edited")["ok"])
        self.assertTrue(self.operate("release", self.other)["ok"])

    def test_pre_marker_colon_owner_after_storage_edits(self):
        self.repair(self.other, historical=True)
        tasks.update_task(self.store, self.task_id, title="Edited")
        before = tasks.update_task(self.store, self.task_id, priority=1)
        self.assertNotIn("repaired_from", before["extra"]["claim"])
        self.assertFalse(self.operate("release", self.owner)["ok"])
        self.assertEqual(tasks.get_task(self.store, self.task_id), before)
        self.assertTrue(self.operate("release", self.other)["ok"])
        self.assertNotIn("claim", tasks.get_task(self.store, self.task_id)["extra"])

    def test_old_repair_does_not_authorize_a_replacement_claim(self):
        self.repair(self.other, historical=True)
        self.assertTrue(self.operate("release", self.other)["ok"])
        self.assertTrue(self.operate("claim", self.owner)["ok"])
        result = execute(self.store, "release", {"id": self.task_id, "operation_id": "another"},
                         self.other, source_tool="kindex.task_execute")
        self.assertFalse(result["ok"], result)
        self.assertTrue(self.operate("release", self.owner)["ok"])

    def test_pre_upgrade_same_second_replacement(self):
        with patch.object(tasks, "_now", return_value=tasks._now()):
            self.repair(self.other, historical=True)
            self.assertTrue(self.operate("release", self.other)["ok"])
            self.assertTrue(self.operate("claim", self.owner)["ok"])
        # Old receipts and claims lacked explicit provenance.
        self.before_upgrade()
        before = tasks.get_task(self.store, self.task_id)
        for operation in ("release", "update", "complete", "cancel"):
            with self.subTest(operation=operation):
                args = {"id": self.task_id, "operation_id": "fresh-" + operation}
                if operation == "update":
                    args["title"] = "Changed"
                result = execute(self.store, operation, args, self.other,
                                 source_tool="kindex.task_execute")
                self.assertFalse(result["ok"], result)
                self.assertEqual(tasks.get_task(self.store, self.task_id), before)
        self.assertTrue(self.operate("release", self.owner)["ok"])

    def refresh_before_upgrade(self):
        with patch.object(tasks, "_now", return_value=tasks._now()):
            self.repair(self.other, historical=True)
            result = execute(self.store, "claim", {
                "id": self.task_id, "operation_id": "refresh-42",
                "ttl_minutes": 60, "force": True,
            }, self.owner, source_tool="kindex.task_execute")
            self.assertTrue(result["ok"], result)
        # Retain the original request digest and result fields.
        self.before_upgrade()

    def test_pre_upgrade_priority_edit_keeps_repaired_owner(self):
        self.repair(self.other, historical=True)
        claim = tasks.get_task(self.store, self.task_id)["extra"]["claim"]
        with patch("kindex.task_service._bare_claim", return_value=False):
            result = self.operate("update", self.owner, priority=1)
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["task"]["claim"], claim)
        self.before_upgrade()
        self.assertFalse(self.operate("release", self.owner)["ok"])
        self.assertTrue(self.operate("release", self.other)["ok"])

    def test_pre_upgrade_title_edit_keeps_repaired_owner(self):
        self.repair(self.other, historical=True)
        # The old service allowed title edits even by a colliding session.
        with patch("kindex.task_service._bare_claim", return_value=False):
            result = self.operate("update", self.owner, title="Edited")
        self.assertTrue(result["ok"], result)
        before = tasks.get_task(self.store, self.task_id)
        self.before_upgrade()
        self.assertEqual(before["title"], "Edited")
        self.assertFalse(self.operate("release", self.owner)["ok"])
        self.assertEqual(tasks.get_task(self.store, self.task_id), before)
        self.assertTrue(self.operate("release", self.other)["ok"])

    def test_pre_upgrade_multi_field_edit_keeps_repaired_owner(self):
        self.repair(self.other, historical=True)
        claim = tasks.get_task(self.store, self.task_id)["extra"]["claim"]
        with patch("kindex.task_service._bare_claim", return_value=False):
            result = self.operate("update", self.owner, title="Edited", priority=1)
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["task"]["claim"], claim)
        self.before_upgrade()
        before = tasks.get_task(self.store, self.task_id)
        self.assertFalse(self.operate("release", self.owner)["ok"])
        self.assertEqual(tasks.get_task(self.store, self.task_id), before)
        released = self.operate("release", self.other)
        self.assertTrue(released["ok"], released)
        self.assertIsNone(released["task"]["claim"])
        self.assertEqual(released["task"]["title"], "Edited")
        self.assertEqual(released["task"]["priority"], 1)

    def test_pre_upgrade_global_refresh_from_another_project(self):
        tasks.update_task(self.store, self.task_id, scope="global")
        self.check_global_refresh()

    def test_pre_upgrade_global_refresh_without_home_project(self):
        self.task_id = tasks.create_task(self.store, "Shared", scope="global")
        self.owner["include_global"] = True
        self.check_global_refresh()

    def check_global_refresh(self):
        self.refresh_before_upgrade()
        before = tasks.get_task(self.store, self.task_id)
        other_project = dict(self.other, include_global=True,
                             project_path=os.path.join(self.owner["project_path"], "second"))
        self.assertTrue(self.operate("get", other_project)["ok"])
        for _ in range(2):
            self.assertFalse(self.operate("release", other_project)["ok"])
            self.assertEqual(tasks.get_task(self.store, self.task_id), before)
        self.assertTrue(self.operate("release", self.owner)["ok"])

    def test_pre_upgrade_refresh_owner_release(self):
        self.refresh_before_upgrade()
        self.assertTrue(self.operate("release", self.owner)["ok"])
        self.assertNotIn("claim", tasks.get_task(self.store, self.task_id)["extra"])

    def test_pre_upgrade_same_holder_refresh(self):
        self.refresh_before_upgrade()
        before = tasks.get_task(self.store, self.task_id)
        for operation in ("update", "complete", "cancel", "release"):
            with self.subTest(operation=operation):
                args = {"title": "Changed"} if operation == "update" else {}
                result = self.operate(operation, self.other, **args)
                self.assertFalse(result["ok"], result)
                self.assertEqual(tasks.get_task(self.store, self.task_id), before)
        self.assertTrue(self.operate("release", self.owner)["ok"])
        self.assertNotIn("claim", tasks.get_task(self.store, self.task_id)["extra"])

    def test_pre_upgrade_release_across_time_zones(self):
        if not hasattr(time, "tzset"):
            # Simulate the clock shift on platforms without POSIX TZ support.
            self.repair(self.other, historical=True)
            with patch.object(tasks, "_now", return_value="2000-01-01T00:00:00"):
                self.check_release_replay()
            return
        self.addCleanup(time.tzset)
        with patch.dict(os.environ, TZ="UTC"):
            time.tzset()
            self.repair(self.other, historical=True)
            os.environ["TZ"] = "America/Chicago"
            time.tzset()
            self.check_release_replay()

    def check_release_replay(self):
        result = self.operate("release", self.other)
        self.assertTrue(result["ok"], result)
        self.assertTrue(self.operate("release", self.other)["replayed"])
        self.assertNotIn("claim", tasks.get_task(self.store, self.task_id)["extra"])

    def test_repaired_claim(self):
        self.repair(self.other)
        before = tasks.get_task(self.store, self.task_id)
        for operation in ("release", "update", "complete", "cancel", "claim"):
            with self.subTest(operation=operation):
                args = {"title": "Changed"} if operation == "update" else {}
                result = self.operate(operation, self.owner, **args)
                self.assertFalse(result["ok"], result)
                self.assertEqual(tasks.get_task(self.store, self.task_id), before)
        result = self.operate("release", self.other)
        self.assertTrue(result["ok"], result)
        self.assertNotIn("claim", tasks.get_task(self.store, self.task_id)["extra"])


if __name__ == "__main__":
    unittest.main()
