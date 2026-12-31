"""Antigravity PreToolUse decisions for shell configuration commands."""

import json

import pytest

from kindex.agent_adapters import permission_gate_output


def _gate(command):
    return permission_gate_output(
        adapter="antigravity",
        event="PreToolUse",
        payload={"toolCall": {"name": "run_command", "args": {"CommandLine": command}}},
    )


@pytest.mark.parametrize("command", [
    "python3.12 -m kindex.cli config set llm.enabled false",
    "python3.12 -m kindex.cli agent-config set demo.key on",
    "/opt/venv/bin/python3.11 -m kindex.cli agent-config set demo.key on",
    "uv run python -m kindex.cli config set llm.enabled false",
    "env -u echo python3.12 -m kindex.cli config set llm.enabled false",
    "env -u printf python -m kindex.cli agent-config set demo.key on",
    "uv run --project demo/echo python3 -m kindex.cli config set a b",
    "env X=1 python3 -m kindex.cli config set a b",
    "cd demo && python3.9 -m kindex.cli config set a b",
    "cd demo&&python3.12 -m kindex.cli config set a b",
    '"/opt/demo env/bin/python3.11" -m kindex.cli agent-config set a b',
    "echo demo;env X=1 uv run python3.12 -m kindex.cli config set a b",
    "kin config set a b",
    "python3 -m kindex.cli config set a b",
])
def test_config_write_requires_approval(command):
    assert json.loads(_gate(command))["decision"] == "force_ask"


@pytest.mark.parametrize("command", [
    "kin config get x",
    "python3.12 -m kindex.cli config show",
    "echo config set",
    "echo demo # example; python3.12 -m kindex.cli config set a b",
    "echo python3.12 -m kindex.cli config set a b",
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
