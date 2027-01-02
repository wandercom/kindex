"""The _run_process contract with commands that run on every platform.

test_reminder_action_safety.py states the same contract in POSIX sh; these
use the running interpreter instead of a shell, so Windows exercises it too.
"""

import os
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from kindex import platform_io
from kindex.actions import _NotLaunched, _run_process


def _alive(pid: int) -> bool:
    if os.name == "nt":
        listed = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH", "/FO", "CSV"],
                                capture_output=True, text=True).stdout
        return f'"{pid}"' in listed
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _gone_within(pid: int, seconds: float) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if not _alive(pid):
            return True
        time.sleep(0.1)
    return not _alive(pid)


def _spawner(pidfile, *, then: str) -> str:
    return (
        "import subprocess, sys, time\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        f"open({str(pidfile)!r}, 'w').write(str(child.pid))\n"
        f"{then}\n"
    )


def test_a_timed_out_run_takes_its_children_with_it(tmp_path):
    pidfile = tmp_path / "child.pid"
    started = time.monotonic()
    returncode, _, _ = _run_process([sys.executable, "-c", _spawner(pidfile, then="time.sleep(60)")], timeout=3)
    assert returncode is None
    assert time.monotonic() - started < 20
    assert _gone_within(int(pidfile.read_text()), 10)


def test_a_shell_command_line_is_posix_shell():
    # The config's commands are split with shlex; a quoted Windows path must run too.
    words = ["a b", "$HOME", "*", "@words", "C:\\\\Users\\\\me 'q' \"dq\"\nnext"]
    command = shlex.join([sys.executable, "-c", "import sys; print(repr(sys.argv[1:]))", *words]) + " | cat"
    returncode, stdout, _ = _run_process(command, shell=True, timeout=30)
    assert returncode == 0
    assert stdout.strip() == repr(words)


def test_a_shell_command_line_keeps_its_exit_status():
    returncode, stdout, _ = _run_process("echo one; exit 7; echo two", shell=True, timeout=30)
    assert returncode == 7
    assert stdout.strip() == "one"


def test_a_timed_out_shell_command_takes_its_children_with_it(tmp_path):
    pidfile = tmp_path / "child.pid"
    command = shlex.join([sys.executable, "-c", _spawner(pidfile, then="time.sleep(60)")])
    returncode, _, _ = _run_process(command + "; true", shell=True, timeout=3)
    assert returncode is None
    assert _gone_within(int(pidfile.read_text()), 10)


def test_a_command_that_leaves_a_background_child_finishes(tmp_path):
    pidfile = tmp_path / "child.pid"
    started = time.monotonic()
    returncode, stdout, _ = _run_process(
        [sys.executable, "-c", _spawner(pidfile, then="print('started', flush=True)")], timeout=30, grace=1)
    try:
        assert returncode == 0
        assert "started" in stdout
        assert time.monotonic() - started < 15
    finally:
        try:
            platform_io.kill_tree(int(pidfile.read_text()))
        except (ProcessLookupError, PermissionError):
            pass


def test_a_large_prompt_does_not_deadlock_a_chatty_child():
    script = ("import sys; sys.stdout.write('x' * 200000); sys.stdout.flush(); "
              "data = sys.stdin.read(); print(len(data))")
    started = time.monotonic()
    returncode, stdout, _ = _run_process([sys.executable, "-c", script], input_text="y" * 300000, timeout=30)
    assert returncode == 0
    assert stdout.endswith("300000\n") or stdout.endswith("300000\r\n")
    assert time.monotonic() - started < 15


def test_max_bytes_keeps_the_head_and_still_drains_the_rest():
    script = "import sys; sys.stdout.write('a' * 100 + 'b' * 1000000); sys.stdout.flush()"
    returncode, stdout, _ = _run_process([sys.executable, "-c", script], timeout=30, max_bytes=100)
    assert returncode == 0
    assert stdout == "a" * 100


def test_undecodable_output_is_not_a_failure():
    script = "import sys; sys.stdout.buffer.write(b'done\\xff\\n'); sys.stdout.flush()"
    returncode, stdout, _ = _run_process([sys.executable, "-c", script], timeout=30)
    assert returncode == 0
    assert stdout.startswith("done�")


@pytest.mark.parametrize("shell", [False, True])
def test_the_command_runs_in_the_requested_directory(tmp_path, shell):
    command = [sys.executable, "-c", "import os; print(os.getcwd())"]
    returncode, stdout, stderr = _run_process(
        shlex.join(command) if shell else command, shell=shell, timeout=30, cwd=str(tmp_path))
    assert returncode == 0, stderr
    assert Path(stdout.strip()).samefile(tmp_path)


@pytest.mark.parametrize("missing", ["program", "directory"])
def test_a_command_that_cannot_start_was_not_launched(tmp_path, missing):
    """Callers resend only what certainly never ran."""
    absent = str(tmp_path / "absent")
    with pytest.raises(_NotLaunched):
        if missing == "program":
            _run_process([absent], timeout=30)
        else:
            _run_process([sys.executable, "-c", "pass"], timeout=30, cwd=absent)


def test_the_grace_for_late_output_ends_at_the_deadline(tmp_path):
    pidfile = tmp_path / "child.pid"
    script = _spawner(pidfile, then="pass").replace("time.sleep(60)'])", "time.sleep(60)'], stdout=sys.stdout)")
    started = time.monotonic()
    returncode, _, _ = _run_process([sys.executable, "-c", script], timeout=5, grace=50)
    try:
        assert returncode == 0
        assert time.monotonic() - started < 20
    finally:
        platform_io.kill_tree(int(pidfile.read_text())) if os.name == "nt" else os.kill(int(pidfile.read_text()), 9)


def test_nothing_reads_a_background_child_after_the_run_returns(tmp_path):
    """Its output used to pile up in this process for as long as it ran."""
    closed = tmp_path / "closed"
    child = (
        "import os, time\n"
        "end = time.monotonic() + 60\n"
        "try:\n"
        "    while time.monotonic() < end:\n"
        "        os.write(1, b'x' * 4096)\n"
        "except OSError:\n"
        f"    open({str(closed)!r}, 'w').close()\n"
    )
    script = f"import subprocess, sys; subprocess.Popen([sys.executable, '-c', {child!r}], stdout=sys.stdout)"
    threads = threading.active_count()
    returncode, stdout, _ = _run_process([sys.executable, "-c", script], timeout=30, grace=2, max_bytes=100)
    assert returncode == 0
    assert stdout == "x" * 100
    assert threading.active_count() == threads
    deadline = time.monotonic() + 20
    while not closed.exists() and time.monotonic() < deadline:
        time.sleep(0.1)
    assert closed.exists(), "the pipe is still open at this end"


def test_a_prompt_nobody_reads_does_not_outlive_the_run():
    child = "import time; time.sleep(8)"
    script = f"import subprocess, sys; subprocess.Popen([sys.executable, '-c', {child!r}], stdin=sys.stdin)"
    threads = threading.active_count()
    returncode, _, _ = _run_process([sys.executable, "-c", script], input_text="y" * 3000000, timeout=30, grace=1)
    assert returncode == 0
    assert threading.active_count() == threads
