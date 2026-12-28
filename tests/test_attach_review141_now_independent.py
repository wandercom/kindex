"""Finding 12: `--now` offsets and the UTC range (ruling R12).

Authority: normative. Contract: an offset is +HH:MM or -HH:MM with HH 00-23 and
MM 00-59; the UTC time must lie in 0001-01-01T00:00:00Z .. 9999-12-31T23:59:59Z
inclusive; anything else is a usage error (exit 2, text on stderr, nothing on
stdout) in both modes. Expected `at` values are derived by hand from the offset
arithmetic written beside each case. Falsifiers: accepting `+01:75` (offset
silently normalized), or crashing / accepting a time whose UTC form is outside
the year range.
"""

import pytest

from test_attach_review141_helpers_independent import (
    attach, box, ok_json, usage_error)  # noqa: F401

REJECTED = [
    "2026-12-28T10:00:00+01:75",   # minutes 75
    "2026-12-28T10:00:00-01:75",
    "2026-12-28T10:00:00+01:60",   # minutes 60
    "2026-12-28T10:00:00+00:99",
    "2026-12-28T10:00:00+24:00",   # hours 24
    "2026-12-28T10:00:00-24:00",
    "0001-01-01T00:00:00+00:01",   # UTC is 0000-12-31T23:59:00
    "0001-01-01T00:00:00+23:59",
    "9999-12-31T23:59:59-00:01",   # UTC is 10000-01-01T00:00:59
    "9999-12-31T23:59:59-23:59",
]

ACCEPTED = [
    ("2026-12-28T10:00:00+23:59", "2026-12-27T10:01:00+00:00"),  # 10:00 - 23:59
    ("2026-12-28T10:00:00-23:59", "2026-12-29T09:59:00+00:00"),  # 10:00 + 23:59
    ("0001-01-01T00:00:00Z", "0001-01-01T00:00:00+00:00"),
    ("0001-01-01T00:00:00-00:01", "0001-01-01T00:01:00+00:00"),
    ("0001-01-01T23:59:59+23:59", "0001-01-01T00:00:59+00:00"),  # 23:59:59 - 23:59
    ("9999-12-31T23:59:59Z", "9999-12-31T23:59:59+00:00"),
    ("9999-12-31T23:59:59+00:01", "9999-12-31T23:58:59+00:00"),
    ("9999-12-31T00:00:00-23:59", "9999-12-31T23:59:00+00:00"),  # 00:00 + 23:59
]


@pytest.mark.parametrize("mode", ["check", "plan"])
@pytest.mark.parametrize("now", REJECTED)
def test_invalid_offset_or_unrepresentable_utc_is_a_usage_error(box, mode, now):
    usage_error(attach(box, "--" + mode, "--now", now))


@pytest.mark.parametrize("mode", ["check", "plan"])
@pytest.mark.parametrize("now,at", ACCEPTED)
def test_valid_offsets_and_inclusive_range_ends_are_accepted_and_reported_in_utc(
    box, mode, now, at,
):
    data = ok_json(attach(box, "--" + mode, "--now", now), mode)
    assert data["at"] == at
