"""Exercise the missing-conversation contract with slow native startup."""
from functools import partialmethod
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from unittest.mock import Mock

import pytest

from kindex import subscription_review as native

# Importlib collection doesn't add tests/ to sys.path. Scope the lookup to
# this import so pytest can still rewrite the shared contract's assertions.
with pytest.MonkeyPatch.context() as _imports:
    _imports.syspath_prepend(Path(__file__).parent)
    import test_subscription_transport_contract as transport


# Use the same worker-safe pytest directory for both modules.
tmp_path = transport.tmp_path


def prepare_launcher(monkeypatch):
    """Without tmux, launch the same worker command in a child process."""
    find_command = shutil.which
    if find_command("tmux"):
        return

    def which(command, *args, **kwargs):
        return "tmux" if command == "tmux" else find_command(command, *args, **kwargs)

    run_command = subprocess.run
    worker = None

    def run(argv, **kwargs):
        nonlocal worker
        if argv[0] != "tmux":
            return run_command(argv, **kwargs)
        if "new-session" in argv:
            assert worker is None
            worker = subprocess.Popen(shlex.split(argv[-1]), cwd=argv[argv.index("-c") + 1],
                                      env=kwargs["env"])
        else:
            assert argv[-1] == "kill-server"
            if worker is not None:
                try:
                    worker.wait(timeout=kwargs["timeout"])
                except subprocess.TimeoutExpired:
                    worker.kill()
                    worker.wait()
                    raise
                finally:
                    worker = None
        return subprocess.CompletedProcess(argv, 0)

    # Keep subprocess exception classes intact for run_review's error mapping.
    monkeypatch.setattr(shutil, "which", which)
    monkeypatch.setattr(subprocess, "run", run)


@pytest.fixture
def direct_worker(tmp_path, monkeypatch):
    """Exercise the fallback even on hosts with system tmux and ps."""
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    monkeypatch.setenv("KIN_HEALTH_DIR", str(tmp_path / "health"))
    run = subprocess.run

    def deny_ps(argv, **kwargs):
        if Path(argv[0]).name == "ps":
            raise PermissionError("Process inspection unavailable")
        return run(argv, **kwargs)

    monkeypatch.setattr(subprocess, "run", deny_ps)
    # Some runners install tmux in /usr/bin.
    which = shutil.which

    def without_tmux(command, *args, **kwargs):
        return None if command == "tmux" else which(command, *args, **kwargs)

    monkeypatch.setattr(shutil, "which", without_tmux)
    prepare_launcher(monkeypatch)


def unicode_directory(decode):
    """Use a literal UTF-8 filename only when it survives filesystem decoding."""
    name = "試験"
    raw = name.encode("utf-8")
    # POSIX ASCII decoding produces surrogate escapes. WorkerJob needs valid
    # Unicode for both the executable and the workspace, even in that locale.
    return name if decode(raw) == name else raw.hex()


@pytest.fixture(params=[
    pytest.param(".", id="plain"),
    pytest.param("job__SESSION__-__SLOW_ADMISSION__2031-12-31T12:34:56", id="timestamp"),
    pytest.param(unicode_directory(os.fsdecode), id="unicode"),
    pytest.param(unicode_directory(lambda raw: raw.decode("ascii", "surrogateescape")), id="ascii-filesystem"),
    # Exercise both a recoverable --basetemp spelling and a POSIX filename
    # whose bytes still have no Unicode spelling on a UTF-8 host.
    pytest.param("job__SLOW_ADMISSION__42-12:30-試験/case".encode("utf-8").decode("ascii", "surrogateescape"),
                 id="escaped-parent"),
    pytest.param(os.fsdecode(b"job-\xff/case"), id="undecodable-parent"),
])
def launch_root(tmp_path, request, monkeypatch):
    # Exercise an ASCII write default independently of filename decoding.
    monkeypatch.setattr(Path, "write_text", partialmethod(Path.write_text, encoding="ascii"))
    root = transport.worker_directory(tmp_path / request.param, request)
    root.mkdir(parents=True, exist_ok=True)

    # Neither the direct worker nor the failing tmux stand-in opens a socket.
    # Keep their socket directories in pytest's writable scratch space, leaving
    # the real tmux tests and the worker's attempt directories alone.
    temp = native.tempfile

    def mkdtemp(*, prefix, dir):
        if prefix == "kin-tmux-":
            dir = root
        assert Path(dir).is_relative_to(tmp_path), "Launcher must not require system temp access"
        return temp.mkdtemp(prefix=prefix, dir=dir)

    monkeypatch.setattr(native, "tempfile", Mock(wraps=temp, mkdtemp=mkdtemp))
    return root


@pytest.mark.parametrize("launcher", ["symlink", "forwarder"])
def test_stand_in_uses_literal_interpreter_path(tmp_path, monkeypatch, launcher):
    """A virtual environment may live under a directory with shell metacharacters."""
    interpreter = tmp_path / "venv py's $bin" / "python"
    interpreter.parent.mkdir()
    if launcher == "symlink":
        interpreter.symlink_to(sys.executable)
    else:
        interpreter.write_bytes(os.fsencode(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} "$@"\n'))
        interpreter.chmod(0o700)
    executable = tmp_path / "provider"
    source = "import json, sys\nprint(json.dumps([sys.executable, sys.argv[1:], sys.stdin.read()]))"
    transport.install_executable(executable, source, monkeypatch, interpreter=str(interpreter))
    args = ["--resume", "two words", "", "$literal"]

    def invoke(argv):
        result = subprocess.run(argv, input="synthetic prompt", encoding="utf-8",
                                capture_output=True, timeout=10, check=True)
        return json.loads(result.stdout)

    # A forwarding launcher can report its target as sys.executable.
    direct = invoke([interpreter, "-c", source, *args])
    assert direct[1:] == [args, "synthetic prompt"]
    assert invoke([executable, *args]) == direct


def test_missing_conversation_without_tmux(launch_root, monkeypatch, utc_calendar, direct_worker):
    original_path = sys.path.copy()
    transport.check_missing_conversation(launch_root, monkeypatch)
    assert sys.path == original_path, "Worker registration must not expose temporary directories to imports"


def test_direct_worker_teardown_timeout_maps_to_review_failure(launch_root, monkeypatch, direct_worker):
    """A worker can publish its result before the teardown wait expires."""
    cfg, receipts, _, _ = transport.install_fake(launch_root, monkeypatch)
    wait = subprocess.Popen.wait
    timed_out = []

    def expire_teardown(process, timeout=None):
        if (timeout is not None and "--worker" in process.args
                and (Path(process.args[-1]) / "result.json").is_file()):
            timed_out.append(process)
            raise subprocess.TimeoutExpired(process.args, timeout)
        return wait(process, timeout=timeout)

    monkeypatch.setattr(subprocess.Popen, "wait", expire_teardown)
    result = native.run_review(cfg, "late-worker-exit", "Synthetic review")
    assert len(transport.rows(receipts / "calls.jsonl")) == 1
    assert len(timed_out) == 1 and timed_out[0].returncode is not None
    assert result.get("status") == "subscription_review_failed", result


def test_installed_tmux_keeps_normal_dispatch(launch_root, monkeypatch):
    """A failed socket launch must surface even when a direct worker could run."""
    executable = launch_root / "tmux"
    transport.install_executable(executable, "exit 1\n", monkeypatch, interpreter="/bin/sh")
    monkeypatch.setenv("KIN_HEALTH_DIR", str(launch_root / "health"))
    run = subprocess.run
    prepare_launcher(monkeypatch)
    assert native.shutil.which("tmux") == str(executable)
    assert native.subprocess.run is run
    cfg, receipts, _, _ = transport.install_fake(launch_root, monkeypatch)
    result = native.run_review(cfg, "tmux-launch-failure", "Synthetic review")
    assert result.get("status") == "subscription_tmux_failed", result
    assert not (receipts / "calls.jsonl").exists()


@transport.requires_tmux
@pytest.mark.parametrize("slow_admission", [1, 2, 3])
def test_slow_start_preserves_each_admission(tmp_path, monkeypatch, utc_calendar, slow_admission):
    """Delay one dispatch before the fake can log argv or emit init."""
    monkeypatch.setenv("KIN_HEALTH_DIR", str(tmp_path / "health"))
    receipts = tmp_path / "fake-claude-receipts"
    attempts = []
    dispatch = native._run_provider

    def provider(config, session_id, prompt, workspace):
        executable = shutil.which("claude")
        assert executable and tmp_path in Path(executable).parents
        result = dispatch(config, session_id, prompt, workspace)
        if attempts:
            argv = transport.rows(receipts / "calls.jsonl")[-1]["argv"]
            assert session_id and "--resume" in argv
            assert argv[argv.index("--resume") + 1] == session_id
            assert not {"--continue", "--last"}.intersection(argv)
        attempts.append(session_id)
        return result

    monkeypatch.setattr(native, "_run_provider", provider)
    transport.check_missing_conversation(tmp_path, monkeypatch, slow_admission)
    assert (receipts / "delayed").read_text(encoding="utf-8") == str(slow_admission)
    assert transport.rows(receipts / "exit-codes") == [1, 1]
    assert len(attempts) == 3
    assert attempts[0] is None
    assert attempts[1] == attempts[2]


@pytest.mark.parametrize("directory", ["job__SLOW_ADMISSION__42", "job42"])
def test_receipts_path_is_literal(tmp_path, directory):
    receipts = tmp_path / directory / "fake-claude-receipts"
    receipts.mkdir(parents=True)
    source = transport.missing_conversation_source(receipts, "test")
    # Seed the first attempt so the stand-in takes its immediate resume exit.
    calls = receipts / "calls.jsonl"
    calls.write_text('{"argv": []}\n', encoding="utf-8")
    result = subprocess.run([sys.executable, "-c", source, "--resume", "test"], input="", encoding="utf-8",
                            capture_output=True, timeout=10)
    assert result.returncode == 1
    assert transport.rows(calls)[1]["argv"] == ["--resume", "test"]
