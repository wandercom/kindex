"""Receipt-only persistence of compact directed links with opaque source IDs."""

from contextlib import closing
from hashlib import sha256
import random

import pytest

from kindex.practical_memory import persist, prepare
from practical_memory.contract_assertions import COMPONENTS, FLAGS
from practical_memory.native_fixture import make_store


@pytest.mark.parametrize("length", [256, 257])
@pytest.mark.parametrize("seed", range(10))
def test_mosaic_receipts(tmp_path, seed, length):
    rng = random.Random(seed)
    project = str(tmp_path.resolve())
    extra = {"project_path": project}
    source = "s" * length
    target = "target"
    bodies = {source: "mosaic tile", target: "mosaic base"}
    with closing(make_store(tmp_path)) as writer:
        assert not writer.node_ids()
        session = writer.add_node("session", node_type="session", extra=extra,
                                  queue_embedding=False)
        for key, body in bodies.items():
            writer.add_node(body, body, node_id=key, extra=extra, queue_embedding=False)
            writer.verify_node(key, verified_by="fixture", prov_method="synthetic",
                               verified_at="2026-10-01T00:00:00Z")
        writer.add_edge(source, target, "depends_on", provenance="fixture", bidirectional=False)
        scope = dict(graph_id=writer.graph_id, profile="", project_path=project,
                     client="codex", session_id=session)
        common = dict(scope=scope, evaluation_time="2026-10-19T12:00:00Z")
        request = dict(common, query="mosaic", top_k=2, retained_ids=[],
                       features={f: f in ("compact_packing", "typed_links") for f in FLAGS},
                       budgets={c: 16384 if c == "links" else 0 for c in COMPONENTS},
                       total_max_bytes=16384)

        actions = rng.choices(["edit", "reopen", "persist"], weights=[5, 3, 2], k=50)
        assert set(actions) == {"edit", "reopen", "persist"}
        for step, action in enumerate(actions):
            if action == "edit":
                key = rng.choice([source, target])
                bodies[key] = f"mosaic description {seed} {step}"
                writer.update_node(key, content=bodies[key])
            with closing(make_store(tmp_path, read_only=True)) as reader:
                assert reader.graph_id == scope["graph_id"]
                rows = reader.conn.execute("SELECT from_id, to_id, type, provenance FROM edges")
                assert list(map(tuple, rows)) == [(source, target, "depends_on", "fixture")]
                prepared = prepare(reader, request)
                assert prepared["components"]["sources"]["entries"] == []
                link, = prepared["components"]["links"]["entries"]
                assert link["type"] == "depends_on"
                assert link["direction"] == "stored_from_to"
                assert link["provenance"] == "fixture"
                for side, key in (("from", source), ("to", target)):
                    assert link[side]["node_id"] == key
                    assert link[side]["source_sha256"] == sha256(bodies[key].encode()).hexdigest()
            if action == "persist":
                result = persist(writer, dict(common, operation_id=str(step),
                                              prepared=prepared, entry_ids=[]))
                receipt = result["receipt"]
                assert receipt["persistence"] == "committed"
                assert receipt["target_sha256"] == prepared["projection_sha256"]
                register = writer.peek_node(session)["extra"]["practical_memory_v1"]
                assert register["retained"] == {}
                assert prepared["projection_sha256"] in register["projections"]


def test_retention_preserves_v056_register(tmp_path):
    from kindex.practical_memory import PracticalMemoryError

    project = str(tmp_path.resolve())
    extra = {"project_path": project}
    short = "é" * 128
    long = short + "x"
    with closing(make_store(tmp_path)) as writer:
        session = writer.add_node("session", node_type="session", extra=extra,
                                  queue_embedding=False)
        for key, body in ((short, "mosaic tile"), (long, "mosaic base")):
            writer.add_node(body, body, node_id=key, extra=extra, queue_embedding=False)
            writer.verify_node(key, verified_by="fixture", prov_method="synthetic",
                               verified_at="2026-10-01T00:00:00Z")
        scope = dict(graph_id=writer.graph_id, profile="", project_path=project,
                     client="codex", session_id=session)
        common = dict(scope=scope, evaluation_time="2026-10-19T12:00:00Z")
        request = dict(common, query="mosaic", top_k=2, retained_ids=[],
                       features={f: f == "continuity" for f in FLAGS},
                       budgets={c: 16384 for c in COMPONENTS}, total_max_bytes=16384)
        with closing(make_store(tmp_path, read_only=True)) as reader:
            prepared = prepare(reader, request)
        ids = {e["source"]["node_id"]: e["entry_id"]
               for e in prepared["components"]["sources"]["entries"]}
        persist(writer, dict(common, operation_id="keep", prepared=prepared,
                             entry_ids=[ids[short]]))
        before = writer.peek_node(session)["extra"]["practical_memory_v1"]
        with pytest.raises(PracticalMemoryError) as error:
            persist(writer, dict(common, operation_id="reject", prepared=prepared,
                                 entry_ids=[ids[long]]))
        assert error.value.code == "invalid_request"

    with closing(make_store(tmp_path, read_only=True)) as reader:
        register = reader.peek_node(session)["extra"]["practical_memory_v1"]
        assert register == before
        # v0.56.0 rejects the entire register if any retained ID exceeds 256 bytes.
        for record in register["retained"].values():
            assert len(record["entry"]["source"]["node_id"].encode("utf-8")) <= 256
        # Match only the other source so continuity isn't deduplicated.
        resumed = prepare(reader, dict(request, query="base", retained_ids=[ids[short]]))
        retained, = resumed["components"]["continuity"]["entries"]
        assert retained["entry_id"] == ids[short]
