"""Exercise the missing-conversation contract with slow native startup."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import Mock

import pytest

from kindex import subscription_review as native
import test_subscription_transport_contract as transport


@pytest.mark.parametrize("slow_admission", [1, 2, 3])
def test_slow_start_preserves_each_admission(tmp_path, monkeypatch, utc_calendar, slow_admission):
    """Delay one dispatch before the fake can log argv or emit init."""
    monkeypatch.setenv("KIN_HEALTH_DIR", str(tmp_path / "health"))
    attempts = []

    def check_cleanup(argv, **kwargs):
        if argv[:2] != ["ps", "-p"]:
            return subprocess.run(argv, **kwargs)
        # With direct dispatch the fake is our child. _bounded_process must
        # already have reaped it, so cleanup needs no system process listing.
        pid = int((tmp_path / "fake-claude-receipts" / "provider.pid").read_text())
        assert argv == ["ps", "-p", str(pid), "-o", "command="]
        with pytest.raises(ChildProcessError):
            os.waitpid(pid, os.WNOHANG)
        return subprocess.CompletedProcess(argv, 1, stdout="", stderr="")

    local_subprocess = Mock(wraps=subprocess)
    local_subprocess.run.side_effect = check_cleanup
    monkeypatch.setattr(transport, "subprocess", local_subprocess)

    def provider(config, session_id, prompt, workspace):
        sim = config.sim
        executable = shutil.which("claude")
        assert executable and tmp_path in Path(executable).parents
        argv, stdin = native._arguments(sim.backend, executable, session_id, sim.agent_model,
                                        sim.agent_effort, prompt, workspace, sim.agent_timeout)
        if attempts:
            assert session_id and "--resume" in argv
            assert argv[argv.index("--resume") + 1] == session_id
            assert not {"--continue", "--last"}.intersection(argv)
        attempts.append(session_id)
        if len(attempts) == slow_admission:
            # Startup is inside the process deadline, before the first receipt.
            delay = "import os, sys, time; time.sleep(1.5); os.execv(sys.argv[1], sys.argv[1:])"
            argv = [sys.executable, "-c", delay, *argv]
        try:
            code, _, error = native._bounded_process(argv, stdin, native._environment(), workspace,
                                                     sim.agent_timeout, sim.backend)
        except ValueError as exc:
            assert str(exc) == "subscription_timeout"
            return {"status": "subscription_timeout"}
        assert code == 1, error
        return {"status": "subscription_provider_failed"}

    # The timing bug belongs to the test fixture. Exercise that exact scenario
    # and its assertions, replacing only the outer tmux dispatch.
    monkeypatch.setattr(native, "_run_provider", provider)
    transport.test_claude_missing_native_conversation_preserves_checkpoint_without_new_identity_fallback(
        tmp_path, monkeypatch, utc_calendar,
    )
    assert len(attempts) == 3
    assert attempts[0] is None
    assert attempts[1] == attempts[2]
