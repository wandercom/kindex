"""Collect the standalone seating guide cases in the default pytest suite."""

from pathlib import Path
from runpy import run_path

_cases = run_path(str(Path(__file__).parents[1] / "qa" / "choir_fingerprint_sequences.py"))
test_reused_notes = _cases["test_reused_notes"]
test_choir_sequence = _cases["test_choir_sequence"]
test_overlapping_preparations = _cases["test_overlapping_preparations"]
