"""Run with PYTHONPATH=src python -B checks/task_claim_identity.py."""

import unittest
from tempfile import TemporaryDirectory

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

    def test_repaired_claim(self):
        tasks.claim_task(self.store, self.task_id, "claude")
        repair_task_owners(self.store, self.other["agent"])
        result = self.operate("release", self.other)
        self.assertTrue(result["ok"], result)
        self.assertNotIn("claim", tasks.get_task(self.store, self.task_id)["extra"])


if __name__ == "__main__":
    unittest.main()
