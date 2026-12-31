"""The shared CI job must enforce Ruff on newly added Python code."""

import json
import re
import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]


def test_ruff_is_a_required_ci_step():
    workflow = yaml.load(
        (ROOT / ".github/workflows/ci.yml").read_text(), Loader=yaml.BaseLoader
    )
    steps = workflow["jobs"]["test"]["steps"]
    # The existing workflow test inspects only `run` steps. An action can also
    # run the linter, and removing that action must fail this check.
    for step in steps:
        command = step.get("run", "") or step.get("with", {}).get("script", "")
        action = step.get("uses", "")
        if "ruff-action@" in action or re.search(r"\bruff\W+check\b", command):
            assert "if" not in step
            assert "continue-on-error" not in step
            assert "--exit-zero" not in command
            return
    pytest.fail("No Ruff invocation in the shared test job")


def test_ruff_checks_clean_files_by_default():
    tools = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]
    assert "ruff" in tools
    lint = tools["ruff"]["lint"]
    assert {"E9", "F401", "F811"} <= set(lint["select"])
    for rule in ("E9", "F401", "F811"):
        assert not any(rule.startswith(prefix) for prefix in lint.get("ignore", []))


@pytest.mark.parametrize(
    ("filename", "source", "codes"),
    [
        ("tests/test_sample.py", "", []),
        ("tests/test_sample.py", "import fractions as samples\n", ["F401"]),
        (
            "tests/test_sample.py",
            "import fractions as samples\nunit = samples.Fraction(1, 4)\n",
            [],
        ),
        ("src/sample/module.py", "def calculate():\n    import fractions\n", ["F401"]),
        (
            "src/sample/module.py",
            "from fractions import Fraction\n__all__ = ['Fraction']\n",
            [],
        ),
        ("tests/test_sample.py", "def test_x(): pass\ndef test_x(): pass\n", ["F811"]),
        ("src/sample/module.py", "value =\n", ["invalid-syntax"]),
    ],
)
def test_ruff_diagnostics_for_new_code(filename, source, codes):
    ruff = shutil.which("ruff")
    if ruff is None:
        pytest.skip("Ruff is installed by the CI dev extra")
    result = subprocess.run(
        [
            ruff,
            "check",
            "--no-cache",
            "--output-format=json",
            "--stdin-filename",
            filename,
            "-",
        ],
        cwd=ROOT,
        input=source,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == int(bool(codes)), result.stderr or result.stdout
    assert [finding["code"] for finding in json.loads(result.stdout)] == codes
