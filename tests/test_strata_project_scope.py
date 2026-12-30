"""Stored source ownership must survive reopening a graph from another cwd."""
from contextlib import closing
from random import Random

from kindex.config import Config
from kindex.query_context import TrustedClientScope, open_query_store, prepare_query_context
from kindex.store import Store


def pytest_generate_tests(metafunc):
    metafunc.parametrize("seed", range(10))


def test_source_project_is_independent_of_reader_cwd(tmp_path, monkeypatch, seed):
    ridge, basin = tmp_path / "ridge", tmp_path / "basin"
    ridge.mkdir()
    basin.mkdir()
    monkeypatch.chdir(ridge)
    config = Config(data_dir=str(tmp_path / "graph"), embedding={"provider": "none"},
                    llm={"enabled": False})
    marker = "." if seed % 2 == 0 else str(ridge)
    documents = [(marker, "basalt contour"), (str(basin), "basalt terrace")]
    Random(seed).shuffle(documents)
    ids = {}
    with closing(Store(config, manage_project_storage=False)) as writer:
        for owner, body in documents:
            node_id = writer.add_node(
                body, content=body, node_type="document", extra={"project_path": owner},
                prov_who=["fixture author"], prov_activity="survey",
                prov_source="fixture://survey", prov_when="2025-01-01T00:00:00Z",
                queue_embedding=False,
            )
            writer.verify_node(
                node_id, verified_by="fixture reviewer", prov_method="literal comparison",
                verified_at="2025-01-02T00:00:00Z", valid_at="2025-01-01T00:00:00Z",
            )
            ids[body] = node_id

    config._project_path = basin
    with closing(open_query_store(config)) as reader:
        for cwd in (ridge, basin):
            monkeypatch.chdir(cwd)
            result = prepare_query_context(
                reader, query="basalt", project_path=str(basin),
                client_scope=TrustedClientScope(mode="unscoped_only"),
                evaluation_time="2030-01-02T12:00:00Z",
            )
            retrieval = result["retrieval"]
            assert [c["node_id"] for c in retrieval["candidates"]] == [ids["basalt terrace"]]
            assert "basalt terrace" in retrieval["text"]
            assert "basalt contour" not in str(result)
            assert ids["basalt contour"] not in str(result)
