"""Collect the standalone launcher fixture and check restrictive file creation."""

import runpy
import subprocess
import sys
import unittest
from pathlib import Path

FIXTURE = Path(__file__).resolve().parents[1] / "qa/mcp_profile_io.py"


class TestMcpProfileIO(runpy.run_path(str(FIXTURE))["TestMcpProfileIO"]):
    """Run the standalone cases under repository test discovery."""


class TestFixtureEnvironment(unittest.TestCase):
    def test_restrictive_umask(self):
        result = subprocess.run(
            [sys.executable, "-IB", FIXTURE],
            umask=0o177,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
