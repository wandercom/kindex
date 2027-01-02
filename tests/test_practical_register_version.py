"""Strict version checks and independent copies of practical register payloads."""

import json
import random

import pytest
from pydantic import ValidationError

from kindex.practical_memory import PracticalIndexRegister, PracticalMemoryRegister


def _wire(data):
    return json.dumps(data, separators=(",", ":"))


def _validate(model, raw, route):
    if route == "json":
        return model.model_validate_json(raw, strict=True)
    return model.model_validate(json.loads(raw), strict=True)


def _check_versions(model, data, route):
    for invalid in (True, 1.0, "1", 2):
        raw = _wire({**data, "version": invalid})
        with pytest.raises(ValidationError) as error:
            _validate(model, raw, route)
        assert [e["loc"] for e in error.value.errors()] == [("version",)]

    raw = _wire(data)
    register = _validate(model, raw, route)
    assert type(register.version) is int
    assert register.model_dump_json(round_trip=True) == raw
    return register


@pytest.mark.parametrize("seed", range(10))
def test_practical_register_version(seed):
    rng = random.Random(seed)
    memory = {"version": 1, "owner": {}, "retained": {}, "operations": {}, "projections": {}}
    index = {
        "version": 1, "node_id": "leaf", "graph_id": "g", "profile": "",
        "project_path": "/folio", "current": {}, "history": {}, "operations": {},
    }
    registers = (
        (PracticalMemoryRegister, memory, "retained"),
        (PracticalIndexRegister, index, "history"),
    )
    for model, data, field in registers:
        for route in ("json", "python"):
            _check_versions(model, data, route)
        # These maps hold arbitrary JSON at the register model boundary.
        data[field] = {
            "section-a": {"title": "Shore", "caption": "Low tide"},
            "section-b": {"title": "Shore", "caption": "High tide"},
        }

    for step in range(50):
        model, data, field = rng.choice(registers)
        original = _check_versions(model, data, rng.choice(("json", "python")))
        section_id = rng.choice(tuple(data[field]))
        caption = f"Revision {step}"
        edited = original.model_copy(deep=True)
        getattr(edited, field)[section_id]["caption"] = caption
        assert original.model_dump(round_trip=True) == data
        data[field][section_id]["caption"] = caption
        assert edited.model_dump(round_trip=True) == data
        assert edited.model_dump_json(round_trip=True) == _wire(data)
