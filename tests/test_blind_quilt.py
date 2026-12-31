import pytest
from kindex.config import Config
from kindex.store import Store
from kindex.graph_transfer import import_records
from kindex.retrieve import hybrid_search

@pytest.mark.parametrize("marker", ["y", "", ["y"]])
def test_neighbor(tmp_path, monkeypatch, marker):
    monkeypatch.setattr("kindex.vectors.enqueue_embedding", lambda *a, **kw: False)
    graph = Store(Config(data_dir=str(tmp_path)))
    try:
        graph.add_node(node_id="x", title="Earlier ruling", node_type="concept",
                       extra={"superseded_by": marker})
        import_records(graph, [{"id":"y","title":"Binding","edges":[{"to":"x","type":"relates_to"}]}])
        for historical in (True, False):
            results = hybrid_search(graph,"Binding",use_vectors=False,include_archived=historical)
            assert {n["id"] for n in results} == ({"x","y"} if historical or not marker else {"y"})
    finally:
        graph.close()
