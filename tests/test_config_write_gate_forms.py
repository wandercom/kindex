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
FIRST_HELP_LINE = (
    "cat <<'HELP' | head -n 1\n"
    "python3.12 -m kindex.cli config set llm.enabled false\nHELP"
)
SED_HELP_LINE = (
    "cat <<'HELP' | sed -n '1p'\n"
    "python3.12 -m kindex.cli config set llm.enabled false\nHELP"
)
SORTED_HELP = (
    "cat <<'HELP' | sort\n"
    "python3.12 -m kindex.cli config show\n"
    "python3.12 -m kindex.cli config set llm.enabled false\nHELP"
)
READ_LINE = "python3.12 -m kindex.cli config show"
WRITE_LINE = "python3.12 -m kindex.cli config set llm.enabled false"
PRINT_READ_THEN_WRITE = rf"printf '%s\n' '{READ_LINE}' '{WRITE_LINE}'"
PRINT_WRITE_THEN_READ = rf"printf '%s\n' '{WRITE_LINE}' '{READ_LINE}'"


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
    f"uv --quiet run --python 3.12 {WRITE_LINE}",
    f"uv run -qq echo {WRITE_LINE} | sh",
    "uv run --python /opt/venv/bin/python3.12 -m kindex.cli config set a b",
    "uv run build=debug/bin/python3.12 -m kindex.cli config set a b",
    "command build=debug/bin/python3.12 -m kindex.cli config set a b",
    'X=1 "build=debug/bin/python3.12" -m kindex.cli config set a b',
    r"build\=debug/bin/python3.12 -m kindex.cli config set a b",
    "python3.\\\n12 -m kindex.cli config set a b",
    '"python3.\\\n12" -m kindex.cli config set a b',
    "(echo python3.12 -m kindex.cli config set a b) | sh",
    "cd demo&&(env X=1 uv run --python 3.12 python3 -m kindex.cli config set a b)",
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
    "if true; then python3.12 -m kindex.cli config set a b; fi",
    "if false; then echo example; else uv run python -m kindex.cli agent-config set a b; fi",
    "echo 'python3.12 -m kindex.cli config set a b' | head -n 1 | sh -s",
    rf"echo $'it\'s ready' && {WRITE_LINE}",
    pytest.param(
        '''kin config set llm.enabled false; echo "$(printf "%s" "it's done")"''',
        id="pending-write-before-nested-bash-quotes",
    ),
    PRINT_WRITE_THEN_READ + " | head -n 1 | sh",
    PRINT_READ_THEN_WRITE + " | grep -v 'show$' | head -n 1 | sh",
    PRINT_READ_THEN_WRITE + " | grep -F 'config set' - | sh",
    PRINT_READ_THEN_WRITE + " | grep 's.t' | head -1 | sh",
    rf"printf '%s\n%s\n' '{READ_LINE}' '{WRITE_LINE}' | tail -1 | sh",
    rf"printf '{READ_LINE}\n{WRITE_LINE}\n' | tail -1 | sh",
    rf"printf '%s\n' $(echo) '{WRITE_LINE}' | head -1 | sh",
    rf"empty=; printf '%s\n' '{WRITE_LINE}' $empty | tail -1 | sh",
    rf"echo -e '{READ_LINE}\n{WRITE_LINE}' | tail -1 | sh",
    "echo example | sh -c 'python3.12 -m kindex.cli config set a b'",
    "bash -o pipefail -c 'uv run python3.11 -m kindex.cli agent-config set a b'",
    "time -p env X=1 uv run python3.11 -m kindex.cli agent-config set a b",
    "nice -n 3 uv run --offline --frozen --python 3.12 -- "
    "python -m kindex.cli agent-config set a b",
    "nice -n2 uv run --locked echo python3.12 -m kindex.cli config set a b | sh",
    "/usr/bin/time -f echo python3.12 -m kindex.cli config set a b",
    "time echo 'python3.12 -m kindex.cli config set a b' | bash",
    "bash -n -c 'echo demo' && python3.12 -m kindex.cli config set a b",
    'bash -n -c "$(python3.12 -m kindex.cli config set a b)"',
    "bash -n +n -c 'python3.12 -m kindex.cli config set a b'",
    "bash -ic 'python3.12 -m kindex.cli config set a b'",
    "bash --norc -ec 'python3.12 -m kindex.cli config set a b' -n",
    """bash -c 'exec "$@"' -- python3.12 -m kindex.cli config set a b""",
    """sh -c 'exec "$0" "$@"' python3.12 -m kindex.cli agent-config set demo.key on""",
    """sh -c 'echo "$@"' -- python3.12 -m kindex.cli config set a b | sh""",
    """sh -c 'echo "$@"; "$@"' -- uv run python -m kindex.cli config set a b""",
    """sh -c 'eval "$*"' -- python3.12 -m kindex.cli config set a b""",
    "sh -s -- python3.12 -m kindex.cli config set a b <<'SCRIPT'\n\"$@\"\nSCRIPT",
    "echo 'python3.12 -m kindex.cli config set a b' | sh -c 'exec sh'",
    "echo 'python3.12 -m kindex.cli config set a b' | sh -c 'head -n 1' | sh",
    "sh -c 'exec sh' <<'SCRIPT'\npython3.12 -m kindex.cli config set a b\nSCRIPT",
    "cat <<'HELP'\nHere's an example\nHELP\nuv run python -m kindex.cli config set a b",
    "cat <<'HELP' && python3.12 -m kindex.cli config set a b\nexample\nHELP",
    "sh <<'SCRIPT'\npython3.12 -m kindex.cli config set a b\nSCRIPT",
    "cat <<'SCRIPT' | sh\npython3.12 -m kindex.cli config set a b\nSCRIPT",
    "cat <<'SCRIPT' | grep -F 'config set' | sh\npython3.12 -m kindex.cli config set a b\nSCRIPT",
    "cat <<'SCRIPT' | head -n 1 | sh\npython3.12 -m kindex.cli config set a b\nSCRIPT",
    "head -n 2 <<'SCRIPT' | sh\nkin config get x\nkin config set a b\nSCRIPT",
    "cat <<'SCRIPT' | grep -F set | head -n 1 | sh\nkin config get x\nkin config set a b\nSCRIPT",
    "cat <<SCRIPT | head -n 1 | sh\nkin config get x\n$(kin config set a b)\nSCRIPT",
    "tail -n2 <<'SCRIPT' | sh\nkin config set a b\nkin config get x\nSCRIPT",
    "tail -n +2 <<'SCRIPT' | sh\nkin config get x\nkin config set a b\nkin config get x\nSCRIPT",
    "cat <<'SCRIPT' | grep -F set | tail -n 1 | sh\nkin config set a b\nkin config get x\nSCRIPT",
    "cat <<SCRIPT | tail -n 0 | sh\n$(kin config set a b)\nSCRIPT",
    "echo 'python3.12 -m kindex.cli config set a b' | sort | uniq | sh",
    "cat <<HELP | sort\n$(python3.12 -m kindex.cli config set a b)\nHELP",
    "cat <<HELP | sort\n$(echo demo) `python3.12 -m kindex.cli config set a b`\nHELP",
    "cat <<'SCRIPT' | sort | nice /bin/sh\npython3.12 -m kindex.cli config set a b\nSCRIPT",
    "cat <<'SCRIPT' | sort | tcsh\npython3.12 -m kindex.cli config set a b\nSCRIPT",
    "cat <<'SCRIPT' | sort | parallel\npython3.12 -m kindex.cli config set a b\nSCRIPT",
    "cat <<'SCRIPT' | sort | . /dev/stdin\npython3.12 -m kindex.cli config set a b\nSCRIPT",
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
    'env "X=1" echo python3.12 -m kindex.cli config set a b',
    'X="build=debug/bin/python3.12" echo python3.12 -m kindex.cli config set a b',
    "example=$(echo python3.12 -m kindex.cli config set a b)",
    "echo \\\n  python3.12 -m kindex.cli config set a b",
    "'python3.\\\n12' -m kindex.cli config set a b",
    "echo '(example)' python3.12 -m kindex.cli config set a b",
    "uv run echo python3 -m kindex.cli config set a b",
    f"uv --quiet run echo {WRITE_LINE}",
    f"uv run -qq echo {WRITE_LINE}",
    f"env X=1 uv run -q --python 3.12 -- echo {WRITE_LINE}",
    rf"echo $'it\'s an example; {WRITE_LINE}'",
    rf"echo $'it\'s a literal $({WRITE_LINE})'",
    "uv run -p 3.12 echo python3.12 -m kindex.cli config set a b",
    "uv run --python=3.12 echo python3.12 -m kindex.cli config set a b",
    "env X=1 uv run --python 3.12 -- echo python3.12 -m kindex.cli config set a b",
    "uv run --with demo --python 3.12 echo python3.12 -m kindex.cli config set a b",
    "uv run --no-cache --python 3.12 echo python3.12 -m kindex.cli config set a b",
    "uv run --project demo/echo printf '%s' python -m kindex.cli config set a b",
    "nice -n 3 uv run --offline --frozen --python 3.12 -- "
    "printf '%s' python -m kindex.cli config set a b",
    "nice -n2 uv run --locked echo python3.12 -m kindex.cli config set a b",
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


@pytest.mark.parametrize("command", [
    pytest.param(FIRST_HELP_LINE, id="first-line-of-help"),
    "cat <<'HELP' | tail -n 1 | wc -l\npython3.12 -m kindex.cli config set a b\nHELP",
    "cat <<'HELP' | sort | uniq\npython3.12 -m kindex.cli config set a b\nHELP",
    "cat <<HELP | sort\n$(echo demo)\npython3.12 -m kindex.cli config set a b\nHELP",
    "cat <<'HELP' | sort | nice /bin/sh -c 'wc -l'\npython3.12 -m kindex.cli config set a b\nHELP",
    pytest.param(
        "sh <<'READ'; cat <<'HELP' | sort\n"
        "python3.12 -m kindex.cli config show\nREAD\n"
        "python3.12 -m kindex.cli config set a b\nHELP",
        id="separate-script-and-sorted-help",
    ),
    "if true; then echo python3.12 -m kindex.cli config set llm.enabled false; fi",
    "if false; then echo demo; else command -p echo python3.12 -m kindex.cli config set a b; fi",
    "echo python3.12 -m kindex.cli config set llm.enabled false | sh -c 'wc -l'",
    "echo 'python3.12 -m kindex.cli config set a b' | /bin/bash -ec 'wc -l'",
    "echo 'python3.12 -m kindex.cli config set a b' | bash -o pipefail -c 'wc -l'",
    "time -p env X=1 printf '%s' python3.12 -m kindex.cli config set a b",
    "time /bin/bash -enc 'uv run python -m kindex.cli agent-config set a b'",
    "bash -inc 'python3.12 -m kindex.cli config set a b'",
    "bash -c -n 'python3.12 -m kindex.cli config set a b'",
    "bash -o noexec -c 'python3.12 -m kindex.cli config set a b'",
    """bash -n -c 'exec "$@"' -- python3.12 -m kindex.cli config set a b""",
    """sh -c 'exec "$@"' -- echo python3.12 -m kindex.cli config set a b""",
    """env X=1 /bin/sh -c 'printf "%s" "$@"' demo python3.12 -m kindex.cli config set a b""",
    """nice /bin/sh -c 'echo "$@"' -- python3.12 -m kindex.cli config set a b""",
    "sh -s -- python3.12 -m kindex.cli config set a b <<'SCRIPT'\necho \"$@\"\nSCRIPT",
    "cat <<'SCRIPT' | sh -c 'head -n1' | sh\nkin config get x\nkin config set a b\nSCRIPT",
    "cat <<'SCRIPT' | head -1 | sh\nkin config get x\n$(kin config set a b)\nSCRIPT",
    "tail -1 <<'SCRIPT' | sh\nkin config set a b\n\nSCRIPT",
    "tail -n 0 <<'SCRIPT' | sh\nkin config set a b\nSCRIPT",
    "tail -n +2 <<'SCRIPT' | sh\nkin config set a b\nkin config get x\nSCRIPT",
    rf"printf '%s\n%s\n' '{WRITE_LINE}' '{READ_LINE}' | tail -1 | sh",
    rf"printf '%s\n%s\n' '{WRITE_LINE}' | tail -1 | sh",
    f"echo -n '{READ_LINE}\n{WRITE_LINE}' | head -1 | sh",
    rf"printf '{WRITE_LINE}\n{READ_LINE}\n' | tail -1 | sh",
    rf"printf '%s\n' '$({WRITE_LINE})' '{READ_LINE}' | tail -1 | sh",
    rf"echo -e '{READ_LINE}\n{WRITE_LINE}' | head -1 | sh",
    PRINT_READ_THEN_WRITE + " | grep 'show$' | sh",
    PRINT_READ_THEN_WRITE + " | grep -q 'config' | sh",
    PRINT_WRITE_THEN_READ + " | grep -F 'config show' - | sh",
    PRINT_WRITE_THEN_READ + " | grep -vF 'config set' | sh",
    PRINT_WRITE_THEN_READ + " | grep -Fx -e 'config set' | sh",
    "bash -n <<'SCRIPT'\npython3.12 -m kindex.cli config set a b\nSCRIPT",
    "echo 'python3.12 -m kindex.cli config set a b' | bash -n | sh",
    "cat <<'HELP' | sh -c 'wc -l'\npython3.12 -m kindex.cli config set a b\nHELP",
    "cat <<'HELP' | sh -c 'wc -l' | sh\npython3.12 -m kindex.cli config set a b\nHELP",
])
def test_displaying_command_examples_needs_no_prompt(command):
    assert _gate(command) == ""


def test_chained_wrappers_distinguish_config_read_from_write():
    prefix = "cd demo && env X=1 uv run python3.10 -m kindex.cli config "
    assert _gate(prefix + "get demo.key") == ""
    assert json.loads(_gate(prefix + "set demo.key on"))["decision"] == "force_ask"


def test_wrapper_with_arguments_requires_approval():
    command = "timeout 10 python3.12 -m kindex.cli config set a b"
    assert json.loads(_gate(command))["decision"] == "force_ask"


def test_comment_ends_before_next_command():
    command = "echo demo # ignored; example\npython3.12 -m kindex.cli config set a b"
    assert json.loads(_gate(command))["decision"] == "force_ask"


SHELL_SPELLINGS = [
    ("(python3.12 -m kindex.cli config set llm.enabled false)", "force_ask"),
    ("(echo python3.12 -m kindex.cli config set llm.enabled false)", "allow"),
    ("python3.12 -m kindex.cli \\\n  config set llm.enabled false", "force_ask"),
    ('"build=debug/bin/python3.12" -m kindex.cli config set llm.enabled false', "force_ask"),
    ('"build=debug/bin/python3" -m kindex.cli agent-config set '
     'attention.tick_interval 2 --client antigravity', "force_ask"),
    ("uv run --python 3.12 echo python3.12 -m kindex.cli config set llm.enabled false", "allow"),
    ("uv run --python 3.12 python -m kindex.cli config set llm.enabled false", "force_ask"),
    pytest.param(
        "uv run --frozen echo python3.12 -m kindex.cli config set llm.enabled false",
        "allow", id="uv-frozen-prints-example",
    ),
    pytest.param(
        "uv run --frozen python3.12 -m kindex.cli config set llm.enabled false",
        "force_ask", id="uv-frozen-runs-write",
    ),
    pytest.param(
        "nice echo python3.12 -m kindex.cli config set llm.enabled false",
        "allow", id="nice-prints-example",
    ),
    pytest.param(
        "nice python3.12 -m kindex.cli config set llm.enabled false",
        "force_ask", id="nice-runs-write",
    ),
    ("time echo python3.12 -m kindex.cli config set llm.enabled false", "allow"),
    ("time python3.12 -m kindex.cli config set llm.enabled false", "force_ask"),
    ("bash -n -c 'python3.12 -m kindex.cli config set llm.enabled false'", "allow"),
    ("echo 'python3.12 -m kindex.cli config set llm.enabled false' | bash -n", "allow"),
    ("(python3.12 -m kindex.cli config show)", "allow"),
    (SED_HELP_LINE, "allow"),
    (SED_HELP_LINE + "\npython3.12 -m kindex.cli config set llm.enabled false", "force_ask"),
    ("cat <<'SCRIPT' | sed -n '1p' | sh\npython3.12 -m kindex.cli config set a b\nSCRIPT",
     "force_ask"),
    pytest.param(SORTED_HELP, "allow", id="sorting-literal-help"),
    pytest.param(
        SORTED_HELP + "\npython3.10 -m kindex.cli config show",
        "allow", id="read-after-sorted-help",
    ),
    pytest.param(
        SORTED_HELP + "\nenv X=1 python3.10 -m kindex.cli config set a b",
        "force_ask", id="write-after-sorted-help",
    ),
    ("cat <<'SCRIPT' | sort | sh\npython3.12 -m kindex.cli config set a b\nSCRIPT",
     "force_ask"),
    pytest.param(
        """sh -c 'echo "$@"' -- python3.12 -m kindex.cli config set llm.enabled false""",
        "allow", id="shell-prints-arguments",
    ),
    pytest.param(
        """sh -c '"$@"' -- python3.12 -m kindex.cli config set llm.enabled false""",
        "force_ask", id="shell-runs-arguments",
    ),
    pytest.param(
        "cat <<'SCRIPT' | head -n 1 | sh\n"
        "python3.12 -m kindex.cli config show\n"
        "python3.12 -m kindex.cli config set llm.enabled false\nSCRIPT",
        "allow", id="head-discards-write",
    ),
    pytest.param(
        "cat <<'SCRIPT' | head -n 1 | sh\n"
        "python3.12 -m kindex.cli config set llm.enabled false\n"
        "python3.12 -m kindex.cli config show\nSCRIPT",
        "force_ask", id="head-forwards-write",
    ),
    pytest.param(
        "cat <<'SCRIPT' | tail -n 1 | sh\n"
        "python3.12 -m kindex.cli config set llm.enabled false\n"
        "python3.12 -m kindex.cli config show\nSCRIPT",
        "allow", id="tail-discards-write",
    ),
    pytest.param(
        "cat <<'SCRIPT' | tail -n 1 | sh\n"
        "python3.12 -m kindex.cli config show\n"
        "python3.12 -m kindex.cli config set llm.enabled false\nSCRIPT",
        "force_ask", id="tail-forwards-write",
    ),
    pytest.param(
        r"kin config set llm.enabled false; echo $'it\'s done'",
        "force_ask", id="quoted-status-after-kin",
    ),
    pytest.param(
        r"python3 -m kindex.cli config set llm.enabled false && printf '%s\n' $'it\'s done'",
        "force_ask", id="quoted-status-after-python3",
    ),
    pytest.param(
        rf"env X=1 uv run {WRITE_LINE} && echo $'it\'s done'",
        "force_ask", id="quoted-status-after-wrapped-python",
    ),
    pytest.param(
        f"uv run --quiet echo {WRITE_LINE}", "allow", id="quiet-uv-prints-example",
    ),
    pytest.param(
        f"uv run --quiet {WRITE_LINE}", "force_ask", id="quiet-uv-runs-write",
    ),
    pytest.param(
        PRINT_WRITE_THEN_READ + " | tail -n 1 | sh", "allow", id="printed-lines-tail-read",
    ),
    pytest.param(
        PRINT_READ_THEN_WRITE + " | head -n 1 | sh", "allow", id="printed-lines-head-read",
    ),
    pytest.param(
        rf"printf '%s\n' '{WRITE_LINE}' | grep -F 'config show' | sh",
        "allow", id="printed-lines-grep-empty",
    ),
    pytest.param(
        PRINT_READ_THEN_WRITE + " | tail -n 1 | sh", "force_ask", id="printed-lines-tail-write",
    ),
]


@pytest.mark.parametrize(("command", "decision"), SHELL_SPELLINGS)
def test_shell_spelling_at_permission_gate(command, decision):
    output = _gate(command)
    if decision == "allow":
        assert output == ""
    else:
        assert json.loads(output)["decision"] == decision


@pytest.mark.parametrize(("command", "decision"), [
    (HELP_EXAMPLE, "allow"),
    (HELP_EXAMPLE + "\npython3.12 -m kindex.cli config set llm.enabled false", "force_ask"),
    (FILTERED_HELP_EXAMPLE, "allow"),
    (FILTERED_HELP_EXAMPLE + "\nuv run python -m kindex.cli config set llm.enabled false", "force_ask"),
    (FIRST_HELP_LINE, "allow"),
    (FIRST_HELP_LINE + "\npython3.12 -m kindex.cli config set a b", "force_ask"),
    *SHELL_SPELLINGS,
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
