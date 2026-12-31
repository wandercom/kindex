"""Exercise the missing-conversation contract with slow native startup."""
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from unittest.mock import Mock

import pytest

from kindex import subscription_review as native
import test_subscription_transport_contract as transport


def prepare_launcher(monkeypatch):
    """Without tmux, launch the same worker command in a child process."""
    if shutil.which("tmux"):
        return

    def which(command, **kwargs):
        return "tmux" if command == "tmux" else shutil.which(command, **kwargs)

    worker = None

    def run(argv, **kwargs):
        nonlocal worker
        if argv[0] != "tmux":
            return subprocess.run(argv, **kwargs)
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
                worker = None
        return subprocess.CompletedProcess(argv, 0)

    local_shutil = Mock(wraps=shutil)
    local_shutil.which.side_effect = which
    local_subprocess = Mock(wraps=subprocess)
    local_subprocess.run.side_effect = run
    monkeypatch.setattr(native, "shutil", local_shutil)
    monkeypatch.setattr(native, "subprocess", local_subprocess)


def test_missing_conversation_without_tmux(tmp_path, monkeypatch, utc_calendar):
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

    def without_tmux(command, **kwargs):
        return None if command == "tmux" else which(command, **kwargs)

    monkeypatch.setattr(shutil, "which", without_tmux)
    prepare_launcher(monkeypatch)
    transport.check_missing_conversation(tmp_path, monkeypatch)


def test_installed_tmux_keeps_normal_dispatch(tmp_path, monkeypatch):
    """A failed socket launch must surface even when a direct worker could run."""
    executable = tmp_path / "tmux"
    executable.write_text("#!/bin/sh\nexit 1\n")
    executable.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("KIN_HEALTH_DIR", str(tmp_path / "health"))
    prepare_launcher(monkeypatch)
    assert native.shutil.which("tmux") == str(executable)
    assert native.subprocess.run is subprocess.run
    cfg, receipts, _, _ = transport.install_fake(tmp_path, monkeypatch)
    result = native.run_review(cfg, "tmux-launch-failure", "Synthetic review")
    assert result.get("status") == "subscription_tmux_failed", result
    assert not (receipts / "calls.jsonl").exists()


@pytest.mark.parametrize("slow_admission", [1, 2, 3])
def test_slow_start_preserves_each_admission(tmp_path, monkeypatch, utc_calendar, slow_admission):
    """Delay one dispatch before the fake can log argv or emit init."""
    prepare_launcher(monkeypatch)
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
    assert (receipts / "delayed").read_text() == str(slow_admission)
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
    calls.write_text('{"argv": []}\n')
    result = subprocess.run([sys.executable, "-c", source, "--resume", "test"], input="", text=True,
                            capture_output=True, timeout=10)
    assert result.returncode == 1
    assert transport.rows(calls)[1]["argv"] == ["--resume", "test"]
