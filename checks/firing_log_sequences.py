"""Run offline from the checkout with python checks/firing_log_sequences.py."""
import random
import sys
from pathlib import Path

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root / "src"), str(root / "tests")]

from practical_memory.test_memory_contract import (
    NOW, PracticalMemoryContract, annotated_group, api, whole_group,
)


def literal_bytes(groups):
    return {(span["start_byte"] + offset, byte)
            for group in groups for span in group["spans"]
            for offset, byte in enumerate(span["text"].encode())}


def run_seed(seed):
    rng = random.Random(seed)
    case = PracticalMemoryContract()
    try:
        case.setUp()
        bodies = {"firing": "Firing ①. Firing ②.",
                  "cooling": f"Cooling {rng.randrange(1000)}. Cooling complete."}
        retained = {}
        groups = {}
        for name, body in bodies.items():
            case.add_source(name, body, node_type="constraint")
            prepared = case.prepare(case.prepare_request(query=name))
            entry, = prepared["components"]["sources"]["entries"]
            assert entry["group"] == whole_group(body)
            retained[name] = entry["entry_id"]
            api.persist(case.store, case.persist_request(
                prepared, "save-" + name, [retained[name]]))
            first, second = body.split(". ")
            pieces = [("claim", first + ". "), ("conditions", second)]
            if name == "cooling" and seed % 2 == 0:
                pieces = [("claim", body)]
            elif name == "cooling":
                pieces[0] = ("claim", first + ".")
            groups[name] = [annotated_group(body, pieces)]
            if name == "cooling" and seed % 2:
                groups[name].append(annotated_group(
                    body, [pieces[0], ("exceptions", second)], group_id="alternate"))
            source = entry["source"]
            api.index(case.store, {
                "scope": case.scope, "evaluation_time": NOW, "operation_id": "index-" + name,
                "node_id": name, "index_kind": "assertion", "groups": groups[name],
                "expected_source_sha256": source["source_sha256"],
                "expected_metadata_sha256": source["metadata_sha256"],
                "expected_index_sha256": None,
            })

        def check(name, stale=False):
            whole = whole_group(bodies[name])
            covered = literal_bytes([whole]) <= literal_bytes(groups[name])
            for compact in (False, True):
                request = case.prepare_request(query=name, retained_ids=[retained[name]])
                request["features"].update(assertion_index=True, continuity=True,
                                           compact_packing=compact)
                result = case.prepare(request)
                assert case.prepare(request) == result
                components = result["components"]
                if not stale:
                    actual = [e["group"] for e in components["sources"]["entries"]]
                    case.assertCountEqual(actual, groups[name])
                continuity = components["continuity"]
                reason = "retained_stale" if stale else "duplicate" if covered else None
                expected = [{"reason": reason, "count": 1}] if reason else []
                assert continuity["omissions"] == expected, (seed, name, compact, continuity["omissions"])
                assert [e["group"] for e in continuity["entries"]] == ([] if reason else [whole])

        for name in bodies:
            check(name)
        changed, untouched = rng.sample(list(bodies), 2)
        audit = {"scope": case.scope, "evaluation_time": NOW, "answer": "Check log",
                 "constraint_ids": [untouched], "total_max_bytes": 16384}
        before = case.audit(audit)
        assert not before["omissions"]
        case.store.update_node(changed, content=bodies[changed] + " Corrected.")
        check(changed, stale=True)
        check(untouched)
        assert case.audit(audit) == before
    finally:
        if hasattr(case, "store"):
            case.tearDown()
        case.doCleanups()


if __name__ == "__main__":
    for seed in range(10):
        run_seed(seed)
    print("10 seeds passed")
