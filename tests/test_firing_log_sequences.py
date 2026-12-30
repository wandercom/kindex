"""Collect the standalone firing log regression in the normal pytest suite."""
from pathlib import Path
from runpy import run_path

import pytest

run_seed = run_path(str(Path(__file__).resolve().parents[1] / "checks" / "firing_log_sequences.py"))["run_seed"]


@pytest.mark.parametrize("seed", range(10))
def test_firing_log(seed):
    run_seed(seed)
