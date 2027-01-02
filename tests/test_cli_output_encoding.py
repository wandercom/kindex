"""The CLI never dies on a character its output encoding cannot carry.

A Windows pipe takes the ANSI code page (cp1252), which has no ✓/✗; a strict
ASCII stream stands in for it on every platform.
"""

import json
import os
import subprocess
import sys

import pytest


def test_an_unencodable_character_is_replaced_not_fatal():
    script = (
        "import sys\n"
        "from kindex import cli\n"
        "sys.argv = ['kin', '--help']\n"
        "try:\n"
        "    cli.main()\n"
        "except SystemExit:\n"
        "    pass\n"
        "print('\\u2717 done')\n"
    )
    env = dict(os.environ, PYTHONIOENCODING="ascii:strict")
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, env=env)
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines()[-1] == b"? done"


@pytest.mark.parametrize("encoding", ["cp1252", "ascii", "utf-8"])
def test_json_output_keeps_every_character(encoding):
    """A replaced character is lost, and a reader expects UTF-8, not a code page."""
    value = {"title": "café ✓ 日本 😀", "note": 'a \\ "quote"'}
    script = (
        "import json, sys\n"
        "from kindex import cli\n"
        "sys.argv = ['kin', '--version']\n"
        "cli.main()\n"
        f"cli.print(json.dumps({ascii(value)}, ensure_ascii=False))\n"
    )
    env = dict(os.environ, PYTHONIOENCODING=f"{encoding}:strict")
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, env=env)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout.splitlines()[-1].decode("utf-8")) == value
