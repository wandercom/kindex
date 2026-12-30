"""CLI reconciliation must retain damaged outcomes for operator repair."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from kindex.integrations import open_project_store


class ReconcileOutcomeStatus(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        home = Path(temp.name).resolve()
        self.project = home / "project"
        env = patch.dict(os.environ, HOME=str(home), XDG_CONFIG_HOME=str(home / "config"))
        env.start()
        self.addCleanup(env.stop)
        # A parent Git hook can redirect both git init and project store discovery.
        for name in list(os.environ):
            if name.startswith("GIT_"):
                del os.environ[name]
        subprocess.run(["git", "init", "-q", self.project], check=True)
        root = subprocess.check_output(
            ["git", "-C", self.project, "rev-parse", "--show-toplevel"], text=True
        )
        self.assertEqual(Path(root.strip()).resolve(), self.project)
        self.scope = {"project_path": str(self.project), "session_id": "demo", "agent": "human"}

    def check_outcome(self, scope, *, invalid):
        key = "task.outcome.abc"
        value = json.dumps({"scope": scope, "acknowledged": False, "operation_id": "demo",
                            "authorization_receipt": {}, "result": {}})
        store = open_project_store(self.scope)
        try:
            store.set_meta(key, value)
        finally:
            store.close()

        run = subprocess.run(
            [sys.executable, "-m", "kindex.cli", "integration-reconcile",
             "--project-path", str(self.project)],
            capture_output=True, text=True,
        )
        self.assertEqual(run.returncode, 2 if invalid else 0, run.stderr + run.stdout)
        report = json.loads(run.stdout)
        self.assertIs(report["ok"], not invalid)
        self.assertIs(report["complete"], not invalid)
        self.assertEqual(report["pending"], 1 if invalid else 0)
        self.assertEqual(report["errors"], [{"code": "invalid_outcome", "record": key[-12:]}] if invalid else [])
        self.assertEqual(report["attempted"], 0)
        self.assertEqual(report["delivered"], 0)
        store = open_project_store(self.scope)
        try:
            self.assertEqual(store.get_meta(key), value)
        finally:
            store.close()

    def test_missing_path(self):
        self.check_outcome({}, invalid=True)

    def test_numeric_path(self):
        self.check_outcome({"project_path": 42}, invalid=True)

    def test_empty_path(self):
        self.check_outcome({"project_path": ""}, invalid=True)

    def test_nul_in_path(self):
        self.check_outcome({"project_path": "/bad\x00path"}, invalid=True)

    def test_overlong_path(self):
        self.check_outcome({"project_path": "/" + "a" * 4096}, invalid=True)

    def test_relative_path(self):
        self.check_outcome({"project_path": "relative"}, invalid=True)

    def test_other_worktree(self):
        other = self.project.parent / "other"
        subprocess.run(["git", "init", "-q", other], check=True)
        self.check_outcome(dict(self.scope, project_path=str(other)), invalid=False)
