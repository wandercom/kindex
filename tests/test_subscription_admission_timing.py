"""Exercise the missing-conversation contract with slow native startup."""
from pathlib import Path
import shutil
import subprocess
from unittest.mock import Mock

import pytest

from kindex import subscription_review as native
import test_subscription_transport_contract as transport


@pytest.mark.parametrize("slow_admission", [1, 2, 3])
def test_slow_start_preserves_each_admission(tmp_path, monkeypatch, utc_calendar, slow_admission):
    """Delay one dispatch before the fake can log argv or emit init."""
    monkeypatch.setenv("KIN_HEALTH_DIR", str(tmp_path / "health"))
    receipts = tmp_path / "fake-claude-receipts"
    attempts = []
    dispatch = native._run_provider

    def check_cleanup(argv, **kwargs):
        if argv[:2] == ["ps", "-p"]:
            pid = int((receipts / "provider.pid").read_text())
            assert argv == ["ps", "-p", str(pid), "-o", "command="]
        return subprocess.run(argv, **kwargs)

    local_subprocess = Mock(wraps=subprocess)
    local_subprocess.run.side_effect = check_cleanup
    monkeypatch.setattr(transport, "subprocess", local_subprocess)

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
