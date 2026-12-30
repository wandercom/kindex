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
            with tasks.transaction(self.store):
                self.store.conn.execute(
                    "UPDATE nodes SET extra=json_remove(extra,'$.claim.repaired_from') WHERE id=?",
                    (self.task_id,))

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
        # Pre-upgrade service writes had operation results but no claim event.
        with tasks.transaction(self.store):
            self.store.conn.execute(
                "DELETE FROM activity_log WHERE target_id=? AND action='claim_task'",
                (self.task_id,))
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
        # The old service retained the receipt but wrote no claim event.
        with tasks.transaction(self.store):
            self.store.conn.execute(
                "DELETE FROM activity_log WHERE target_id=? AND action='claim_task'",
                (self.task_id,))

    def test_pre_upgrade_title_edit_keeps_repaired_owner(self):
        self.repair(self.other, historical=True)
        # The old service allowed title edits even by a colliding session.
        with patch("kindex.task_service._bare_claim", return_value=False):
            result = self.operate("update", self.owner, title="Edited")
        self.assertTrue(result["ok"], result)
        before = tasks.get_task(self.store, self.task_id)
        self.assertEqual(before["title"], "Edited")
        self.assertFalse(self.operate("release", self.owner)["ok"])
        self.assertEqual(tasks.get_task(self.store, self.task_id), before)
        self.assertTrue(self.operate("release", self.other)["ok"])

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
        self.addCleanup(time.tzset)
        with patch.dict(os.environ, TZ="UTC"):
            time.tzset()
            self.repair(self.other, historical=True)
            os.environ["TZ"] = "America/Chicago"
            time.tzset()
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
