"""Process and pipe behavior of the plugin hook launcher."""

import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import tempfile
import time
import unittest


WRAPPER = Path(__file__).resolve().parents[1] / "scripts/claude-plugin/kin"


class HookCancelTests(unittest.TestCase):
    def test_closed_stdin_warns_but_exits_zero(self):
        result = subprocess.run(
            ["/bin/sh", "-c", 'exec "$1" prompt-check <&-', "sh", WRAPPER],
            env={"PATH": "/bin"},
            capture_output=True,
            timeout=5,
        )
        self.assertIn(b"cat", result.stderr)
        self.assertIn(b"closed stdin", result.stderr)
        self.assertEqual(result.returncode, 0)

    def test_nonblocking_read_error_is_nonfatal(self):
        reader, writer = os.pipe()
        with os.fdopen(reader, "rb") as source, os.fdopen(writer, "wb") as sink:
            os.set_blocking(reader, False)
            sink.write(b'{"prompt":"complete"}')
            sink.flush()
            result = subprocess.run(
                [WRAPPER, "prompt-check"],
                env={"PATH": "/bin"},
                stdin=source,
                capture_output=True,
                timeout=5,
            )
            self.assertIsNone(source.read(1))
            self.assertEqual(result.returncode, 0)

    def test_missing_cat_warns_but_exits_zero(self):
        result = subprocess.run(
            [WRAPPER, "prompt-check"],
            env={"PATH": "/nonexistent"},
            input=b"{}",
            capture_output=True,
            timeout=5,
        )
        self.assertIn(b"cat", result.stderr)
        self.assertEqual(result.returncode, 0)

    def test_cancel_releases_pipes_with_input_still_open(self):
        self.assert_cancel_releases_pipes(signal.SIGTERM)

    def test_group_sigint_releases_pipes_with_input_still_open(self):
        self.assert_cancel_releases_pipes(signal.SIGINT)

    def test_hangup_releases_pipes_with_input_still_open(self):
        self.assert_cancel_releases_pipes(signal.SIGHUP)

    def test_group_sigquit_releases_pipes_with_input_still_open(self):
        self.assert_cancel_releases_pipes(signal.SIGQUIT)

    def assert_cancel_releases_pipes(self, sig):
        command = [WRAPPER, "prompt-check"]
        # Detached runners can inherit ignored HUP and QUIT. Restore the
        # normal disposition in the child only, keeping the same hook PID.
        if signal.getsignal(sig) == signal.SIG_IGN:
            command = [
                sys.executable, "-c",
                "import os, signal, sys; signal.signal(int(sys.argv[1]), signal.SIG_DFL); "
                "os.execv(sys.argv[2], sys.argv[2:])",
                str(int(sig)), *command,
            ]
        with subprocess.Popen(
            command,
            env={"PATH": "/bin"},
            start_new_session=True,
            stdin=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        ) as hook:
            try:
                hook.stdin.write(b'{"prompt":"unfinished')
                time.sleep(0.5)
                self.assertIsNone(hook.poll())
                if sig in (signal.SIGINT, signal.SIGQUIT):
                    os.killpg(hook.pid, sig)
                else:
                    hook.send_signal(sig)
                ready, _, _ = select.select([hook.stderr], [], [], 1)
                self.assertTrue(ready, f"stderr stayed open after {sig.name}")
                self.assertEqual(hook.stderr.read(1), b"")
                self.assertEqual(hook.wait(timeout=1), -sig)
                with self.assertRaises(BrokenPipeError):
                    hook.stdin.write(b'x')
            finally:
                hook.stdin.close()
                if hook.poll() is None:
                    hook.kill()

    def test_fallback_drains_complete_prompt(self):
        # Exceed pipe capacity so an early exit breaks the writer.
        payload = b'{"prompt":"' + b"x" * (2 * 1024 * 1024) + b'"}'
        with subprocess.Popen(
            [WRAPPER, "prompt-check"], env={"PATH": "/bin"}, stdin=subprocess.PIPE
        ) as hook:
            hook.stdin.write(payload)
            hook.stdin.close()
            self.assertEqual(hook.wait(timeout=5), 0)

    def test_installed_cli_gets_arguments_and_controls_exit_status(self):
        with tempfile.TemporaryDirectory() as directory:
            stub = Path(directory) / "kin"
            stub.write_text("""#!/bin/sh
printf '%s\\n' "$@"
exit 37
""")
            stub.chmod(0o755)
            args = ["prompt-check", "--label", "two words", "", "*"]
            result = subprocess.run(
                [WRAPPER, *args], env={"PATH": directory + ":/bin"},
                capture_output=True, text=True, timeout=5,
            )
            self.assertEqual(result.stdout.splitlines(), args)
            self.assertEqual(result.returncode, 37)
