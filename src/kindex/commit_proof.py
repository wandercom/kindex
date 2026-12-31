"""Internal typed evidence for opted-in local permit execution; not authority."""
from dataclasses import asdict, dataclass, fields
import hashlib
import json
import math
import re


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def is_digest(value):
    return type(value) is str and re.fullmatch(r"[a-f0-9]{64}", value) is not None and value != "0" * 64


def is_id(value):
    return type(value) is str and re.fullmatch(r"[A-Za-z0-9_-]{1,128}", value) is not None


def is_int(value, minimum=0, maximum=2**63-1):
    return type(value) is int and minimum <= value <= maximum


@dataclass(frozen=True, slots=True)
class FinalPermitProof:
    tenant: str
    request_id: str
    request_version: int
    effect_digest: str
    source_ref: str
    attempt_id: str
    fence: int
    runner_subject: str
    runner_epoch: int
    host_id: str
    host_epoch: int
    boot_id: str
    key_id: str
    key_epoch: int
    adapter_sha: str
    project_digest: str
    store_digest: str
    store_incarnation: str
    account_digest: str
    args_digest: str
    clock_epoch: str
    clock_uncertainty_ms: int
    guard_proof_digest: str


_DIGEST_FIELDS = frozenset({"effect_digest", "source_ref", "adapter_sha", "project_digest",
                            "store_digest", "account_digest", "args_digest", "guard_proof_digest"})
_POSITIVE = frozenset({"request_version", "fence"})
_EPOCH = frozenset({"runner_epoch", "host_epoch", "key_epoch"})


def valid_proof(proof):
    if type(proof) is not FinalPermitProof:
        return False
    for field in fields(FinalPermitProof):
        name, value = field.name, getattr(proof, field.name)
        if name in _DIGEST_FIELDS:
            valid = is_digest(value)
        elif name in _POSITIVE:
            valid = is_int(value, 1)
        elif name in _EPOCH:
            valid = is_int(value)
        elif name == "clock_uncertainty_ms":
            valid = is_int(value, 0, 1000)
        else:
            valid = is_id(value)
        if not valid:
            return False
    return True


def sample(clock, uncertainty_ms, anchor=None):
    """Conservative upper sample; nonfinite/unrepresentable clocks refuse."""
    before, wall, after = clock.monotonic(), clock.time(), clock.monotonic()
    if (not all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in (before, wall, after))
            or after < before):
        raise ValueError("Invalid local clock")
    lower_ns = math.floor(before * 1_000_000_000)
    upper_ns = math.ceil(after * 1_000_000_000)
    # Scaling a float first can round a fractional millisecond down to an integer.
    numerator, denominator = wall.as_integer_ratio()
    wall_ms = (numerator * 1000 + denominator - 1) // denominator
    # The wall sample lies somewhere inside this interval. Attribute the
    # entire bracket to elapsed time; a scheduler stall cannot extend expiry.
    result = {"wall_upper_ms": wall_ms + uncertainty_ms
                            + (upper_ns - lower_ns + 999_999)//1_000_000,
              "monotonic_ns": upper_ns}
    if anchor is not None:
        elapsed = result["monotonic_ns"] - anchor["monotonic_ns"]
        if elapsed < 0 or lower_ns + 1 < anchor["monotonic_ns"]:
            raise ValueError("Local monotonic clock regressed")
        result["wall_upper_ms"] = max(result["wall_upper_ms"],
                                      anchor["wall_upper_ms"] + (elapsed + 999_999)//1_000_000)
    if not all(is_int(v) for v in result.values()):
        raise ValueError("Invalid local clock")
    return result


@dataclass(frozen=True, slots=True)
class _BindingSeed:
    proof: FinalPermitProof
    permit_digest: str
    expires_monotonic_ns: int
    admission: tuple
    capability_valid_until: int
    admission_anchor: tuple


def binding_digest(binding):
    return digest({"domain": "kindex-p1b-commit-binding-v1", "binding": binding})


def result_digest(result):
    return digest({"operation_id": result["operation_id"], "task": result["task"]})


def before_deadline(observation, binding):
    return (observation["wall_upper_ms"] < min(binding["admission"]["expires_at"], binding["capability_valid_until"])*1000
            and observation["monotonic_ns"] < binding["expires_monotonic_ns"])


def create_binding(seed, request_digest, scope_digest, admission_sample, precommit_sample, result, persisted_receipt_digest):
    return {"version": 1, "proof": asdict(seed.proof), "permit_digest": seed.permit_digest,
            "expires_monotonic_ns": seed.expires_monotonic_ns, "admission": dict(seed.admission),
            "capability_valid_until": seed.capability_valid_until, "request_digest": request_digest,
            "args_digest": seed.proof.args_digest, "target_scope_digest": scope_digest,
            "admission_observation": admission_sample, "precommit_observation": precommit_sample,
            "marker_task_id": result["task"]["id"], "result_digest": result_digest(result),
            "persisted_receipt_digest": persisted_receipt_digest}

_ADMISSION_FIELDS = frozenset({"protocol_version", "owner", "operation", "operation_id", "source_tool",
                               "target_tool", "policy_revision", "adapter_revision", "scope_digest",
                               "input_digest", "source_input_digest", "receipt_digest", "authorized_at", "expires_at"})
_BINDING_FIELDS = frozenset({"version", "proof", "permit_digest", "expires_monotonic_ns", "admission",
                             "capability_valid_until", "request_digest", "args_digest", "target_scope_digest",
                             "admission_observation", "precommit_observation", "marker_task_id", "result_digest", "persisted_receipt_digest"})


def _valid_sample(value):
    return type(value) is dict and set(value) == {"wall_upper_ms", "monotonic_ns"} and all(is_int(x) for x in value.values())


def anchored(observation, anchor):
    delta = observation["monotonic_ns"] - anchor["monotonic_ns"]
    return delta >= 0 and observation["wall_upper_ms"] >= anchor["wall_upper_ms"] + (delta+999_999)//1_000_000


def valid_binding(binding):
    try:
        if type(binding) is not dict or set(binding) != _BINDING_FIELDS or type(binding["version"]) is not int or binding["version"] != 1:
            return False
        proof = FinalPermitProof(**binding["proof"])
        admission = binding["admission"]
        return (valid_proof(proof) and type(admission) is dict and set(admission) == _ADMISSION_FIELDS
                and type(admission["protocol_version"]) is int and admission["protocol_version"] == 1
                and admission["owner"] == "signet-eval" and admission["operation"] == "create"
                and admission["target_tool"] == "kindex.task.create"
                and all(type(admission[k]) is str and 0 < len(admission[k]) <= 200
                        and re.fullmatch(r"[A-Za-z0-9_.:@/-]+", admission[k]) is not None
                        for k in ("operation_id", "source_tool", "policy_revision", "adapter_revision"))
                and all(is_digest(admission[k]) for k in ("scope_digest", "input_digest", "source_input_digest", "receipt_digest"))
                and is_int(admission["authorized_at"]) and is_int(admission["expires_at"])
                and 0 < admission["expires_at"] - admission["authorized_at"] <= 30
                and is_int(binding["capability_valid_until"], 1) and is_int(binding["expires_monotonic_ns"], 1)
                and all(is_digest(binding[x]) for x in ("permit_digest", "request_digest", "args_digest", "target_scope_digest", "result_digest", "persisted_receipt_digest"))
                and binding["args_digest"] == proof.args_digest and is_id(binding["marker_task_id"])
                and _valid_sample(binding["admission_observation"]) and _valid_sample(binding["precommit_observation"])
                and anchored(binding["precommit_observation"], binding["admission_observation"])
                and before_deadline(binding["admission_observation"], binding)
                and before_deadline(binding["precommit_observation"], binding))
    except (ValueError, TypeError, KeyError, AttributeError, OverflowError):
        return False


def valid_observation(observation, binding, expected_digest):
    return (type(observation) is dict
            and set(observation) == {"wall_upper_ms","monotonic_ns","binding_digest","result_digest","clock_epoch","observation_digest"}
            and is_int(observation["wall_upper_ms"]) and is_int(observation["monotonic_ns"])
            and observation["binding_digest"] == expected_digest
            and observation["result_digest"] == binding["result_digest"]
            and observation["clock_epoch"] == binding["proof"]["clock_epoch"]
            and observation["observation_digest"] == digest({k:v for k,v in observation.items() if k != "observation_digest"})
            and anchored(observation, binding["admission_observation"])
            and all(observation[k] >= binding["precommit_observation"][k] for k in ("wall_upper_ms", "monotonic_ns")))
