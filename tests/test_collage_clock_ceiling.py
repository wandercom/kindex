"""A commit must be strictly before expiry even after rounding the wall clock."""

import math
from fractions import Fraction
from random import Random
from types import SimpleNamespace

import pytest

import test_p1b_commit_proof_independent as permits
from kindex import commit_proof as cp
from kindex import integrations, tasks

# Reuse the permit tests' isolated store, policy stub and controlled clocks.
env = permits.env
task_scenario = permits.scenario

# UTC midnights following 2032-02-29 and 2031-12-31.
MARCH_1 = 1_961_712_000
JANUARY_1 = 1_956_528_000
DESCRIPTIONS = ("", "x" * 4096)


def _sample(wall, monotonic, uncertainty):
    clock = SimpleNamespace(time=lambda: wall, monotonic=lambda: monotonic)
    return cp.sample(clock, uncertainty)


def _check_task_creation(scenario, index, expiry, wall, uncertainty, expected_ms):
    store, scope, policy, clock = scenario
    clock.wall, clock.mono = wall, 1
    policy.receipt_edit.update(authorized_at=expiry - 30, expires_at=expiry)
    policy.describe_edit["valid_until"] = expiry + 1

    for description in DESCRIPTIONS:
        source = {"subject": "Collage", "description": description}
        args = {
            "operation_id": f"clock-{index}-{len(description)}",
            "scope": "contextual",
            "title": source["subject"],
            "content": source["description"],
        }
        result = integrations.execute_task(
            store, "create", args, scope, source_tool="TaskCreate", source_input=source,
            expected_owner="signet-eval", expected_policy_revision=policy.revision,
            pre_effect_admission=lambda _: True, require_commit_proof=True,
            final_permit_guard=permits.guard(args, {"clock_uncertainty_ms": uncertainty}, expiry=2),
        )
        proof = permits.lookup(scenario, item=args)
        assert result["ok"] is (expected_ms < expiry * 1000), (wall, len(description), result)
        if result["ok"]:
            assert result["task"]["content"] == description
            assert result["commit_proof_state"] == "committed"
            assert proof["state"] == "committed"
            assert proof["marker_state"] == "present"
            assert proof["binding"]["admission"]["source_input_digest"] == cp.digest(source)
            assert proof["observation"]["wall_upper_ms"] == expected_ms
        else:
            assert result["error"]["code"] == "authorization_mismatch"
            assert proof is None


@pytest.mark.parametrize("seed", range(1, 11))
def test_wall_ceiling_at_expiry(seed, task_scenario):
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

    expected_contents = []
    for index, (expiry, wall, uncertainty) in enumerate(actions):
        expected_ms = math.ceil(Fraction(wall) * 1000) + uncertainty
        observation = _sample(wall, 1, uncertainty)
        assert observation == {"wall_upper_ms": expected_ms, "monotonic_ns": 1_000_000_000}, wall
        # Replay the exact binary timestamp with floating-point clock readings.
        assert _sample(float.fromhex(float(wall).hex()), 1.0, uncertainty) == observation

        binding = {
            "admission": {"expires_at": expiry},
            "capability_valid_until": expiry + 1,
            "expires_monotonic_ns": 2_000_000_000,
        }
        allowed = expected_ms < expiry * 1000
        assert cp.before_deadline(observation, binding) is allowed
        _check_task_creation(task_scenario, index, expiry, wall, uncertainty, expected_ms)
        if allowed:
            expected_contents.extend(DESCRIPTIONS)

    # An expired attempt must not leave a task behind, even without a proof.
    stored = tasks.list_tasks(task_scenario[0], status="all", limit=None)
    assert sorted(task["content"] for task in stored) == sorted(expected_contents)
