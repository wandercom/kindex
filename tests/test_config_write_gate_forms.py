"""Antigravity PreToolUse decisions for shell configuration commands."""

import json
import subprocess
import sys

import pytest

from kindex.agent_adapters import permission_gate_output


HELP_EXAMPLE = 'cat <<"HELP"\npython3.12 -m kindex.cli config set llm.enabled false\nHELP'
FILTERED_HELP_EXAMPLE = (
    "cat <<'HELP' | grep -F 'config set'\n"
    "python3.12 -m kindex.cli config set llm.enabled false\nHELP"
)


def _payload(command):
    return {"toolCall": {"name": "run_command", "args": {"CommandLine": command}}}


def _gate(command):
    return permission_gate_output(
        adapter="antigravity",
        event="PreToolUse",
        payload=_payload(command),
    )


@pytest.mark.parametrize("command", [
    "python3.12 -m kindex.cli config set llm.enabled false",
    "python3.12 -m kindex.cli agent-config set demo.key on",
    "/opt/venv/bin/python3.11 -m kindex.cli agent-config set demo.key on",
    "uv run python -m kindex.cli config set llm.enabled false",
    pytest.param(
        "env X=1 uv run python3.12 -m kindex.cli agent-config set "
        "attention.tick_interval 2 --client antigravity",
        id="wrapped-agent-write",
    ),
    "env -u echo python3.12 -m kindex.cli config set llm.enabled false",
    "env -u grep python3.12 -m kindex.cli config set llm.enabled false",
    "env -u printf python -m kindex.cli agent-config set demo.key on",
    "uv run --project demo/echo python3 -m kindex.cli config set a b",
    "env X=1 python3 -m kindex.cli config set a b",
    "cd demo && python3.9 -m kindex.cli config set a b",
    "cd demo&&python3.12 -m kindex.cli config set a b",
    '"/opt/demo env/bin/python3.11" -m kindex.cli agent-config set a b',
    "echo demo;env X=1 uv run python3.12 -m kindex.cli config set a b",
    "command -p python3.13 -m kindex.cli agent-config set demo.key on",
    "echo >&2 example && python3.13 -m kindex.cli config set a b",
    "command -p echo example; python3.12 -m kindex.cli config set a b",
    "builtin echo example && python3.12 -m kindex.cli config set a b",
    "builtin echo $( python3.12 -m kindex.cli config set llm.enabled false )",
    'builtin echo "$(python3.12 -m kindex.cli config set llm.enabled false)"',
    "builtin echo `python3.12 -m kindex.cli config set llm.enabled false`",
    "builtin echo python3.12 -m kindex.cli config set llm.enabled false | sh",
    "builtin echo 'python3.12 -m kindex.cli config set llm.enabled false' | sh",
    "builtin echo python3.12 -m kindex.cli config set a b | grep -F 'config set' | /bin/sh",
    "cat <<'HELP'\nHere's an example\nHELP\nuv run python -m kindex.cli config set a b",
    "cat <<'HELP' && python3.12 -m kindex.cli config set a b\nexample\nHELP",
    "sh <<'SCRIPT'\npython3.12 -m kindex.cli config set a b\nSCRIPT",
    "cat <<'SCRIPT' | sh\npython3.12 -m kindex.cli config set a b\nSCRIPT",
    "cat <<'SCRIPT' | grep -F 'config set' | sh\npython3.12 -m kindex.cli config set a b\nSCRIPT",
    "sh <<'A'; cat <<'B'\npython3.12 -m kindex.cli config set a b\nA\nexample\nB",
    "cat <<HELP\n$( python3.12 -m kindex.cli config set a b )\nHELP",
    "cat <<HELP\n$(python3.12 -m kindex.cli config set a b)\nHELP",
    "echo $((1<<2))\npython3.12 -m kindex.cli config set a b",
    "kin config set a b",
    "python3 -m kindex.cli config set a b",
])
def test_config_write_requires_approval(command):
    assert json.loads(_gate(command))["decision"] == "force_ask"


@pytest.mark.parametrize("command", [
    "kin config get x",
    "python3.12 -m kindex.cli config show",
    pytest.param(
        "env X=1 uv run python3.12 -m kindex.cli agent-config show --client antigravity",
        id="wrapped-agent-read",
    ),
    "echo config set",
    "echo demo # example; python3.12 -m kindex.cli config set a b",
    "echo python3.12 -m kindex.cli config set a b",
    pytest.param("echo >&2 python3.12 -m kindex.cli config set llm.enabled false",
                 id="example-stderr"),
    pytest.param("command -p echo python3.12 -m kindex.cli config set llm.enabled false",
                 id="example-command-p"),
    pytest.param("builtin echo python3.12 -m kindex.cli config set llm.enabled false",
                 id="builtin-echo-example"),
    "builtin echo '$(python3.12 -m kindex.cli config set llm.enabled false)'",
    r'builtin echo "\$(python3.12 -m kindex.cli config set llm.enabled false)"',
    "builtin echo python3.12 -m kindex.cli config set llm.enabled false | grep -F 'config set'",
    "builtin echo 'echo python3.12 -m kindex.cli config set a b' | sh",
    "builtin echo python3.12 -m kindex.cli config set a b | cat; sh -c 'echo done'",
    pytest.param(HELP_EXAMPLE, id="example-heredoc"),
    pytest.param(FILTERED_HELP_EXAMPLE, id="filtered-help-example"),
    "2>&1 command -p -- printf '%s' python3.12 -m kindex.cli config set a b",
    "echo>&2 python3.12 -m kindex.cli config set a b",
    "echo ready;2>&1 command -p echo python3.12 -m kindex.cli config set a b",
    "cat <<- 'HELP' # usage\n\tkin config set a b\n\tHELP",
    "cat <<'HELP' | cat\npython3.12 -m kindex.cli config set a b\nHELP",
    "cat <<HELP\npython3.12 -m kindex.cli config set a b\nHELP",
    "cat <<'HELP'\n$( python3.12 -m kindex.cli config set a b )\nHELP",
    "cat <<HELP\n\\$(python3.12 -m kindex.cli config set a b)\nHELP",
    "printf '%s' uv run python -m kindex.cli config set a b",
    "env -u echo printf '%s' python3.12 -m kindex.cli config set a b",
    "env --unset=printf echo python3.12 -m kindex.cli config set a b",
    "env X=1 echo python -m kindex.cli agent-config set a b",
    "uv run echo python3 -m kindex.cli config set a b",
    "uv run --project demo/echo printf '%s' python -m kindex.cli config set a b",
    "timeout 10 echo python3.12 -m kindex.cli config set a b",
    "echo 'demo; python3.12 -m kindex.cli config set a b'",
    'echo "&&" python3 -m kindex.cli agent-config set a b',
    r"echo \| python3.12 -m kindex.cli config set a b",
    "echo kin config set a b",
    "python3 -m other.cli config set",
    "python3.12x -m kindex.cli config set a b",
])
def test_reads_and_unrelated_commands_need_no_prompt(command):
    assert _gate(command) == ""


def test_wrapper_with_arguments_requires_approval():
    command = "timeout 10 python3.12 -m kindex.cli config set a b"
    assert json.loads(_gate(command))["decision"] == "force_ask"


def test_comment_ends_before_next_command():
    command = "echo demo # ignored; example\npython3.12 -m kindex.cli config set a b"
    assert json.loads(_gate(command))["decision"] == "force_ask"


@pytest.mark.parametrize(("command", "decision"), [
    (HELP_EXAMPLE, "allow"),
    (HELP_EXAMPLE + "\npython3.12 -m kindex.cli config set llm.enabled false", "force_ask"),
    (FILTERED_HELP_EXAMPLE, "allow"),
    (FILTERED_HELP_EXAMPLE + "\nuv run python -m kindex.cli config set llm.enabled false", "force_ask"),
])
def test_cli_hook_distinguishes_printed_help_from_a_write(tmp_path, command, decision):
    result = subprocess.run(
        [sys.executable, "-m", "kindex.cli", "attention-hook", "--adapter", "antigravity",
         "--event", "PreToolUse", "--data-dir", str(tmp_path / "data")],
        input=json.dumps(_payload(command)),
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["decision"] == decision
