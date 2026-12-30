"""Review 143 R2. A process-wide binding must govern explicit tilde paths."""

import json
import subprocess
import sys

import pytest

from test_attach_review141_helpers_independent import Box

CHILD = """
import json
import os
import sys
from pathlib import Path

from kindex.attach import plan, read_config
from kindex.config import bound_root

home = Path.home()
bound = home.parent / "bound"
bound.mkdir()
case = sys.argv[1]
name = "ring.yaml" if case == "bound-loop" else "cfg.yaml"
valid = home if case == "bound-loop" else bound
(valid / name).write_text(json.dumps({"cursor_dir": str(valid / "custom")}))
if case != "absent":
    loop = bound if case == "bound-loop" else home
    os.symlink(name, loop / name)

with bound_root(bound):
    try:
        config = read_config("~/" + name, None)
    except ValueError as exc:
        print(json.dumps({"error": str(exc)}))
    else:
        report = plan(config, bound, 0, (), "~/" + name)
        print(json.dumps({
            "cursor_dir": str(config.cursor_dir),
            "configs": [step.command[-2:] for step in report.steps if step.command[0] == "kin"],
        }))
"""


@pytest.mark.parametrize("case", ["home-loop", "bound-loop", "absent"])
def test_bound_config(tmp_path, case):
    """Reject HOME prechecks, fallback to HOME and unhandled loop exceptions."""
    box = Box(tmp_path)
    result = subprocess.run(
        [sys.executable, "-c", CHILD, case], cwd=box.root, env=box.env(),
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "Traceback" not in result.stderr
    if case == "bound-loop":
        assert json.loads(result.stdout) == {"error": "Kindex config file not found: ~/ring.yaml"}
    else:
        data = json.loads(result.stdout)
        assert data["cursor_dir"] == str(box.root / "bound/custom")
        assert data["configs"]
        assert all(args == ["--config", str(box.root / "bound/cfg.yaml")] for args in data["configs"])
