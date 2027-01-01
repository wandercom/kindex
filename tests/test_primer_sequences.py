"""Collect the standalone QA cases under the repository's pytest testpaths."""

from pathlib import Path
from runpy import run_path

_cases = run_path(str(Path(__file__).parents[1] / "qa" / "primer_sequences.py"))
test_style_round_trip = _cases["test_style_round_trip"]
test_primer_sequence = _cases["test_primer_sequence"]
