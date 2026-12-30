"""Incoming evidence must have strictly ordered, valid provenance instants."""
from contextlib import closing
import json
import random

import pytest

from kindex import correction_references as api
from kindex.store import Store
from practical_memory.reference_support import context_shape, explicit_config


AT = "2026-11-09T00:00:00Z"
START = "2026-11-08T09:00:00Z"
NOON = "2026-11-08T12:00:00"
CASES = [
    (START, NOON + "+00:60", False),
    (START, NOON + "+00:59", True),
    (START, NOON + "-00:60", False),
    (START, NOON + "-00:59", True),
    ("2026-11-08T09:00:00+00:60", NOON + "Z", False),
    ("2026-11-08T09:00:00-00:59", NOON + "Z", True),
    (START, NOON + "+03:00", False),
    (START, "2026-11-09T00:00:01Z", False),
    (START, AT, True),
    (START, NOON + "+24:00", False),
]


@pytest.mark.parametrize("seed", range(10))
def test_incoming_provenance(tmp_path, seed):
    earlier, later, eligible = CASES[seed]
    rng = random.Random(seed)
    description = rng.randbytes(2048).hex() if seed % 2 else ""
    config = explicit_config(tmp_path, "chronology")
    project = str(tmp_path.resolve())
    with closing(Store(config, manage_project_storage=False)) as store:
        context = api.ReadContext(**context_shape(store.graph_id, project, "session"))
        store.add_node("Session", node_id="session", node_type="session",
                       extra={"project_path": project}, queue_embedding=False)
        for key, when in (("a", earlier), ("b", later)):
            store.add_node("Sample result", "The sample is blue." + description, node_id=key,
                           prov_when=when, prov_source=key, domains=[], queue_embedding=False,
                           extra={"project_path": project})
            store.verify_node(key, verified_by="fixture", prov_method="observation",
                              verified_at="2026-11-08T13:00:00Z")
        store.add_edge("b", "a", edge_type="context_of", bidirectional=False)
    with closing(Store(config, read_only=True, migrate=False, manage_project_storage=False)) as store:
        ref = api.capture_reference(store, "a", context=context, evaluation_time=AT)["reference"]

    request = {
        "schema": "expand-request/1", "evaluation_time": AT, "query": "",
        "entry_refs": [ref], "mode": "direct", "optional_limit": 8,
        "base_budget_bytes": 32768, "optional_budget_bytes": 24000, "include_history": False,
    }
    for encoding in ("full", "lossless_common"):
        for _ in range(2):
            with closing(Store(config, read_only=True, migrate=False, manage_project_storage=False)) as reader:
                result = api.expand_references(reader, request, context=context,
                                               incoming_later=True, metadata_encoding=encoding)
            assert result["counts"]["optional_candidates"] == int(eligible)
            sources = json.loads(result["optional_text"])["sources"] if result["optional_text"] else []
            assert [row["reference"]["node_id"] for row in sources] == (["b"] if eligible else [])
