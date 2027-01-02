"""Collect the standalone transcript parser cases in the default pytest suite."""

from pathlib import Path
from runpy import run_path

_cases = run_path(str(Path(__file__).parents[1] / "qa" / "transcript_page_notes.py"))
TestTranscriptPageNotes = _cases["TestTranscriptPageNotes"]
