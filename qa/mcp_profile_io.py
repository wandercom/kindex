"""Exercise the plugin launcher directly with an isolated HOME and PATH."""

import os
import subprocess
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from pathlib import Path

LAUNCHER = Path(__file__).resolve().parents[1] / "scripts/claude-plugin/kin-mcp"


def create_file(path, mode, content):
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode), "w") as stream:
        stream.write(content)


class TestMcpProfileIO(unittest.TestCase):
    def setUp(self):
        # Preserve owner traversal and execution for the scratch HOME and server.
        previous_mask = os.umask(0o077)
        self.addCleanup(os.umask, previous_mask)
        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        self.home = Path(home.name)
        self.profile = self.home / ".profile"
        create_file(
            self.home / "kin-mcp",
            0o700,
            """#!/bin/sh
echo started
if [ "$#" -gt 0 ]; then
    printf '<%s>\\n' "$@"
fi
exit "${SERVER_STATUS:-0}"
""",
        )

    def launch(self, *args, **env):
        return subprocess.run(
            [LAUNCHER, *args],
            env={"HOME": str(self.home), "PATH": str(self.home), **env},
            capture_output=True,
            text=True,
            timeout=5,
        )

    def test_unreadable_profile(self):
        create_file(self.profile, 0o000, "")
        result = self.launch()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "started\n")
        self.assertEqual(self.profile.stat().st_mode & 0o777, 0)

    def test_profile_replaced_during_launch(self):
        readable = self.home / "readable"
        unreadable = self.home / "unreadable"
        pending = self.home / "pending"
        create_file(readable, 0o600, "")
        create_file(unreadable, 0o000, "")
        os.link(readable, self.profile)
        stop = Event()

        def replace_profile():
            while not stop.is_set():
                for source in (unreadable, readable):
                    os.link(source, pending)
                    os.replace(pending, self.profile)

        def launch_repeatedly():
            for _ in range(60):
                result = self.launch(SERVER_STATUS="37")
                self.assertEqual(result.returncode, 37, result.stderr)
                self.assertEqual(result.stdout, "started\n")
                self.assertEqual(result.stderr, "")

        with ThreadPoolExecutor(max_workers=3) as pool:
            writer = pool.submit(replace_profile)
            try:
                workers = [pool.submit(launch_repeatedly) for _ in range(2)]
                for worker in workers:
                    worker.result()
            finally:
                stop.set()
                writer.result()

    def test_missing_profile(self):
        result = self.launch()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "started\n")

    def test_readable_profile_and_server_arguments(self):
        create_file(
            self.profile,
            0o600,
            "echo loading\necho diagnostic >&2\nexport SERVER_STATUS=23\n",
        )
        result = self.launch("--example", "two words", "")
        self.assertEqual(result.returncode, 23, result.stderr)
        self.assertEqual(result.stdout, "started\n<--example>\n<two words>\n<>\n")
        self.assertEqual(result.stderr, "")


if __name__ == "__main__":
    unittest.main()
