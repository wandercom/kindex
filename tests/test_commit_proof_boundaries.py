"""Boundary checks for local commit evidence."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from kindex import commit_proof as cp


def make_binding():
    proof = cp.FinalPermitProof(
        tenant="tenant", request_id="request", request_version=1,
        effect_digest=cp.digest("effect"), source_ref=cp.digest("source"),
        attempt_id="attempt", fence=1, runner_subject="runner", runner_epoch=1,
        host_id="host", host_epoch=1, boot_id="boot", key_id="key", key_epoch=1,
        adapter_sha=cp.digest("adapter"), project_digest=cp.digest("project"),
        store_digest=cp.digest("store"), store_incarnation="instance",
        account_digest=cp.digest("account"), args_digest=cp.digest("args"),
        clock_epoch="clock-1", clock_uncertainty_ms=0,
        guard_proof_digest=cp.digest("guard"),
    )
    admission = {
        "protocol_version": 1, "owner": "signet-eval", "operation": "create",
        "operation_id": "operation", "source_tool": "test.create",
        "target_tool": "kindex.task.create", "policy_revision": "v1",
        "adapter_revision": "v1", "scope_digest": cp.digest("scope"),
        "input_digest": proof.args_digest, "source_input_digest": cp.digest("input"),
        "receipt_digest": cp.digest("receipt"), "authorized_at": 100, "expires_at": 130,
    }
    admitted = {"wall_upper_ms": 100_000, "monotonic_ns": 0}
    seed = SimpleNamespace(
        proof=proof, permit_digest=cp.digest("permit"), expires_monotonic_ns=60_000_000_000,
        admission=tuple(admission.items()), capability_valid_until=140,
        admission_anchor=tuple(admitted.items()),
    )
    return cp.create_binding(
        seed, cp.digest("request"), admission["scope_digest"], admitted,
        {"wall_upper_ms": 101_000, "monotonic_ns": 1_000_000_000},
        {"operation_id": admission["operation_id"], "task": {"id": "task"}},
        cp.digest("persisted"),
    )


class TestSampling(unittest.TestCase):
    def test_fractional_start_preserves_the_full_sampling_bracket(self):
        # Both intervals last exactly 1 ms. Enclosing each endpoint in
        # whole nanoseconds expands the bracket by 1 ns.
        for start, end in [(1.25000000025, 1.25100000025),
                           (1.25000000075, 1.25100000075)]:
            with self.subTest(start=start):
                clock = Mock()
                clock.monotonic.side_effect = [start, end]
                clock.time.return_value = 100
                self.assertEqual(
                    cp.sample(clock, uncertainty_ms=0),
                    {"wall_upper_ms": 100_002, "monotonic_ns": 1_251_000_001},
                )

    def test_fractional_wall_time_rounds_up_without_elapsed_time(self):
        clock = Mock()
        clock.monotonic.side_effect = [1, 1]
        clock.time.return_value = 100.2501
        self.assertEqual(cp.sample(clock, uncertainty_ms=0)["wall_upper_ms"], 100_251)

    def test_rounds_interval_up_to_whole_milliseconds(self):
        for elapsed, added_ms in [(0, 0), (1e-9, 1), (0.0001, 1), (0.001, 1),
                                  (0.001000001, 2)]:
            with self.subTest(elapsed=elapsed):
                clock = Mock()
                clock.monotonic.side_effect = [1.25, 1.25 + elapsed]
                clock.time.return_value = 100
                self.assertEqual(cp.sample(clock, uncertainty_ms=2)["wall_upper_ms"],
                                 100_002 + added_ms)


class TestCommitEvidence(unittest.TestCase):
    def setUp(self):
        self.binding = make_binding()
        self.assertIs(cp.valid_binding(self.binding), True)

    def test_earlier_wall_deadline_is_exclusive(self):
        for capability, deadline_ms in [(140, 130_000), (120, 120_000)]:
            binding = dict(self.binding, capability_valid_until=capability)
            self.assertIs(cp.valid_binding(binding), True)
            for offset, expected in [(-1, True), (0, False), (1, False)]:
                with self.subTest(capability=capability, offset=offset):
                    observation = dict(binding["precommit_observation"],
                                       wall_upper_ms=deadline_ms + offset)
                    self.assertIs(cp.before_deadline(observation, binding), expected)

    def test_admission_lasts_at_most_thirty_seconds(self):
        admission = self.binding["admission"]
        admission["expires_at"] = admission["authorized_at"] + 30
        self.assertIs(cp.valid_binding(self.binding), True)
        admission["expires_at"] += 1
        self.assertIs(cp.valid_binding(self.binding), False)

    def test_args_digest_must_match_proof(self):
        other = cp.digest("other-args")
        self.assertTrue(cp.is_digest(other))
        self.assertNotEqual(other, self.binding["proof"]["args_digest"])
        self.binding["args_digest"] = other
        self.assertIs(cp.valid_binding(self.binding), False)

    def test_missing_proof_field_returns_false(self):
        del self.binding["proof"]["request_id"]
        self.assertIs(cp.valid_binding(self.binding), False)

    def test_malformed_binding_fields_return_false(self):
        for field, value in [("proof", None), ("admission", []),
                             ("capability_valid_until", "invalid")]:
            with self.subTest(field=field):
                malformed = {**self.binding, field: value}
                self.assertIs(cp.valid_binding(malformed), False)

    def test_observation_epoch_must_match_even_with_valid_digest(self):
        expected = cp.binding_digest(self.binding)
        observation = {
            **self.binding["precommit_observation"],
            "binding_digest": expected,
            "result_digest": self.binding["result_digest"],
            "clock_epoch": self.binding["proof"]["clock_epoch"],
        }
        for epoch, accepted in [(observation["clock_epoch"], True), ("clock-2", False)]:
            with self.subTest(epoch=epoch):
                fields = dict(observation, clock_epoch=epoch)
                evidence = dict(fields, observation_digest=cp.digest(fields))
                self.assertIs(cp.valid_observation(evidence, self.binding, expected), accepted)
