import math
import random
import sys
from decimal import Decimal, localcontext
from pathlib import Path
from unittest.mock import patch

import pytest

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]), *sys.path]):
    from scripts.bench_ask_speed import summary


@pytest.mark.parametrize(("upper", "expected"), [
    (0.4999999999999999, 0.37),
    (0.49999999999999994, 0.37),
    (0.5, 0.38),
])
def test_four_timings_near_the_rounding_boundary(upper, expected):
    assert summary([0.25, upper, 0.25, 0.75], 2) == {
        "n": 4, "min": 0.25, "median": expected, "p90": 0.75, "max": 0.75,
    }


def test_repeating_one_timing_preserves_its_rounded_value():
    assert summary([0.155] * 4, 2) == {
        "n": 4, "min": 0.15, "median": 0.15, "p90": 0.15, "max": 0.15,
    }


def test_odd_sample_keeps_middle_value_and_distinct_p90():
    assert summary([0.5, 0.125, 0.625, 0.375, 0.875, 0.25, 0.375], 2) == {
        "n": 7, "min": 0.12, "median": 0.38, "p90": 0.62, "max": 0.88,
    }


@pytest.mark.parametrize("seed", [9, 20, 27, 80, 119, 121, 132, 155, 727, 959])
def test_repeated_pairs_in_random_order_at_each_precision(seed):
    rng = random.Random(seed)
    for action in range(50):
        digits = action % 5
        # Consecutive multiples of 2**-digits have a midpoint on a decimal tie.
        # Probe that tie and the floats immediately to either side of the upper sample.
        spacing = 2.0 ** -digits
        lower = rng.randint(1, 8) * spacing
        upper = lower + spacing
        upper = math.nextafter(upper, rng.choice([0.0, upper, math.inf]))
        samples = [lower, upper] * rng.randint(1, 5)
        rng.shuffle(samples)

        with localcontext() as ctx:
            ctx.prec = 80  # Enough for the exact decimal expansions of these floats.
            midpoint = (Decimal.from_float(lower) + Decimal.from_float(upper)) / 2
            expected = float(round(midpoint, digits))
        assert summary(samples, digits) == {
            "n": len(samples), "min": round(lower, digits), "median": expected,
            "p90": round(upper, digits), "max": round(upper, digits),
        }
