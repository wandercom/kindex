"""A commit must be strictly before expiry even after rounding the wall clock."""

import math
from fractions import Fraction
from random import Random
from types import SimpleNamespace

import pytest

from kindex import commit_proof as cp

# UTC midnights following 2032-02-29 and 2031-12-31.
MARCH_1 = 1_961_712_000
JANUARY_1 = 1_956_528_000


def _sample(wall, monotonic, uncertainty):
    clock = SimpleNamespace(time=lambda: wall, monotonic=lambda: monotonic)
    return cp.sample(clock, uncertainty)


@pytest.mark.parametrize("seed", range(1, 11))
def test_wall_ceiling_at_expiry(seed):
    rng = Random(seed)
    # The middle float is 1/8192 ms above the boundary. Both neighbors
    # already rounded correctly before the fix.
    actions = [
        (MARCH_1, 1961711999.972, 27),
        (MARCH_1, 1961711999.9720001, 27),
        (MARCH_1, 1961711999.9720004, 27),
        (JANUARY_1, JANUARY_1 - 1, 999),
        (JANUARY_1, JANUARY_1 - 1, 1000),
        (JANUARY_1, JANUARY_1 - 0.125, 125),
        (JANUARY_1, math.nextafter(JANUARY_1, -math.inf), 0),
    ]
    while len(actions) < 50:
        expiry = rng.choice((JANUARY_1, MARCH_1))
        uncertainty = rng.randint(0, 1000)
        # Probe either side of the last millisecond that can qualify.
        boundary = expiry - (uncertainty + 1) / 1000
        wall = rng.choice((
            math.nextafter(boundary, -math.inf), boundary, math.nextafter(boundary, math.inf),
        ))
        actions.append((expiry, wall, uncertainty))

    for expiry, wall, uncertainty in actions:
        expected_ms = math.ceil(Fraction(wall) * 1000) + uncertainty
        observation = _sample(wall, 1, uncertainty)
        assert observation == {"wall_upper_ms": expected_ms, "monotonic_ns": 1_000_000_000}, wall
        # Replay the exact binary timestamp with floating-point clock readings.
        assert _sample(float.fromhex(float(wall).hex()), 1.0, uncertainty) == observation

        # The admission carries only a digest of the source task description.
        for description in ("", "x" * 4096):
            binding = {
                "admission": {
                    "expires_at": expiry,
                    "source_input_digest": cp.digest({"subject": "Collage", "description": description}),
                },
                "capability_valid_until": expiry + 1,
                "expires_monotonic_ns": 2_000_000_000,
            }
            assert cp.before_deadline(observation, binding) is (expected_ms < expiry * 1000)
