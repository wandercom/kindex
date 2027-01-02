"""Run the claim identity suite without requiring pytest."""

from pathlib import Path
from runpy import run_path

if __name__ == "__main__":
    run_path(str(Path(__file__).resolve().parents[1] / "tests/test_task_claim_identity.py"),
             run_name="__main__")
