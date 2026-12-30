"""Expose the lease checks to pytest and unittest discovery under tests/."""
from pathlib import Path
from runpy import run_path

_checks = Path(__file__).resolve().parents[1] / "checks" / "notification_lease_status.py"
NotificationLeaseStatus = run_path(str(_checks))["NotificationLeaseStatus"]
