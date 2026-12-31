"""Collect the standalone seating guide cases in the default pytest suite."""

from pathlib import Path
from runpy import run_path

_cases = run_path(str(Path(__file__).parents[1] / "qa" / "choir_fingerprint_sequences.py"))
test_reused_notes = _cases["test_reused_notes"]
test_choir_sequence = _cases["test_choir_sequence"]
test_overlapping_preparations = _cases["test_overlapping_preparations"]
test_preview_does_not_affect_standalone_parse = _cases["test_preview_does_not_affect_standalone_parse"]
test_shallow_copy_has_independent_preparation = _cases["test_shallow_copy_has_independent_preparation"]
test_subclass_metadata_stays_out_of_snapshot = _cases["test_subclass_metadata_stays_out_of_snapshot"]
test_snapshot_metadata_field = _cases["test_snapshot_metadata_field"]
