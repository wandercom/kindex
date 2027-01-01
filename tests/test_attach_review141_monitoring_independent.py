"""Finding 10: a non-regular monitoring settings file (ruling R10).

Authority: normative. Contract: when `config` + `.json` in the registry
directory is anything but a regular file it is not opened;
`registry.monitoring_enabled` is null and the command returns at once.
User expectation: a stray named pipe in the health directory cannot hang a
read-only report. Falsifier: the command opens the pipe and blocks (the test
fails by timeout after ten seconds; nothing here ever opens the pipe).
"""

import os
import subprocess

import pytest

from test_attach_review141_helpers_independent import (
    NOW, attach, box, ok_json)  # noqa: F401

NAME = "config" + ".json"


def _make_fifo(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    os.mkfifo(path)


def _make_dir(path):
    path.mkdir(parents=True)


@pytest.mark.parametrize("make", [_make_fifo, _make_dir], ids=["fifo", "directory"])
def test_non_regular_monitoring_file_gives_null_setting_without_blocking(box, make):
    make(box.health / NAME)
    try:
        result = attach(box, "--check", "--now", NOW, timeout=10)
    except subprocess.TimeoutExpired:
        pytest.fail("kin attach --check blocked on the non-regular monitoring settings file")
    data = ok_json(result, "check")
    assert data["registry"]["monitoring_enabled"] is None


def test_plan_mode_is_unaffected_by_a_pipe_in_the_registry_directory(box):
    _make_fifo(box.health / NAME)
    try:
        result = attach(box, "--plan", "--now", NOW, timeout=10)
    except subprocess.TimeoutExpired:
        pytest.fail("kin attach --plan blocked on the registry directory")
    ok_json(result, "plan")
