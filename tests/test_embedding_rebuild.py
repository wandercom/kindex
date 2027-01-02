"""Public rebuild contract: real CLI and SQLite, HTTP replaced by a fake provider.

Written against the pre-feature base; no rebuild implementation helpers are used.
"""
import io
from contextlib import closing
import json
import shutil
import sqlite3
import sys
from pathlib import Path
from urllib.error import HTTPError

import pytest

from kindex import cli, vectors
from kindex.config import Config
from kindex.store import Store


class FakeProvider:
    def __init__(self):
        self.calls = []
        self.value = 0.1
        self.fail_text = None
        self.deny = False

    def __call__(self, request, **kwargs):
        body = json.loads(request.data)
        self.calls.append(body)
        if self.deny or (self.fail_text and self.fail_text in str(body["input"])):
            raise HTTPError(request.full_url, 401 if self.deny else 503,
                            "fake provider failure", {}, io.BytesIO(b'{}'))
        vector = [self.value] * body.get("dimensions", 2)
        return io.BytesIO(json.dumps({"data": [{"embedding": vector}]}).encode())


@pytest.fixture
def graph(tmp_path, monkeypatch, request):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "fake-key-for-offline-test")
    provider = FakeProvider()
    monkeypatch.setattr("urllib.request.urlopen", provider)
    cfg = Config(data_dir=str(tmp_path / "graph"), embedding={
        "provider": "openai", "model": "text-embedding-3-small",
        "dimensions": getattr(request, "param", 2), "strategy": "single"})
    store = Store(cfg, manage_project_storage=False)
    alpha = store.add_node("alpha", content="alpha durable graph evidence", queue_embedding=False)
    beta = store.add_node("beta", content="beta durable graph evidence", queue_embedding=False)
    store.add_edge(alpha, beta, "relates_to")
    store.set_meta("operator-sentinel", "retain this operational metadata")
    for node_id in (alpha, beta):
        node = store.get_node(node_id)
        assert vectors.upsert_embedding(store, node_id, node["title"] + "\n" + node["content"])
    durable = {table: [tuple(row) for row in store.conn.execute(f"SELECT * FROM {table} ORDER BY 1")]
               for table in ("nodes", "edges", "activity_log")}
    store.close()
    provider.calls.clear()
    config_path = tmp_path / "target.yaml"

    def configure(model="text-embedding-3-large", dimensions=3, **extra):
        target = cfg.model_copy(deep=True)
        target.embedding.model = model
        target.embedding.dimensions = dimensions
        for key, value in extra.items():
            setattr(target.embedding, key, value)
        config_path.write_text(json.dumps(target.model_dump(mode="json")))
        return target

    target = configure()
    return {"config": config_path, "configure": configure, "target": target,
            "durable": durable, "original": cfg, "provider": provider, "ids": {alpha, beta}, "root": tmp_path}


def invoke(graph, monkeypatch, capsys, *args, answer="", interactive=False, before_answer=None):
    class ConfirmationInput(io.StringIO):
        def readline(self, *args, **kwargs):
            if before_answer is not None:
                before_answer()
            return super().readline(*args, **kwargs)

    stdin = ConfirmationInput(answer)
    monkeypatch.setattr(stdin, "isatty", lambda: interactive)
    monkeypatch.setattr(sys, "stdin", stdin)
    monkeypatch.setattr(sys, "argv", ["kin", "embed", *args, "--config", str(graph["config"])])
    code = 0
    try:
        cli.main()
    except SystemExit as exc:
        code = exc.code
    captured = capsys.readouterr()
    return code, captured.out + captured.err


def state(config):
    with closing(Store(config, manage_project_storage=False)) as store:
        assert vectors.ensure_vec_table(store)
        return {name: [tuple(row) for row in store.conn.execute(f"SELECT * FROM {name} ORDER BY 1")]
                for name in ("node_vectors", "node_vector_meta", "vec_meta")}


def assert_graph_preserved(graph):
    with closing(Store(graph["target"], manage_project_storage=False)) as store:
        assert [tuple(row) for row in store.conn.execute("SELECT * FROM nodes ORDER BY 1")] == graph["durable"]["nodes"]
        assert [tuple(row) for row in store.conn.execute("SELECT * FROM edges ORDER BY 1")] == graph["durable"]["edges"]
        activity = {tuple(row) for row in store.conn.execute("SELECT * FROM activity_log")}
        assert set(graph["durable"]["activity_log"]).issubset(activity)
        assert store.get_meta("operator-sentinel") == "retain this operational metadata"
        assert store.conn.execute("SELECT count(*) FROM nodes_fts WHERE nodes_fts MATCH 'durable'").fetchone()[0] == 2


def backups(graph):
    # Find SQLite artifacts by file header, independent of backup naming/layout.
    found = []
    live = Path(graph["original"].data_dir)
    for path in graph["root"].rglob("*"):
        if path.is_file() and not path.is_relative_to(live):
            with path.open("rb") as stream:
                if stream.read(16) == b"SQLite format 3\x00":
                    found.append(path)
    return found


def assert_backup_preserved(graph, output, original_state):
    # XDG state is temporary (conftest); selected graph and state share tmp_path.
    import os
    roots = [graph["root"], Path(os.environ["XDG_STATE_HOME"])]
    paths = set(backups(graph))
    for root in roots:
        paths.update(root.rglob("*.sqlite3"))
    paths = [p for p in paths if str(p) in output]
    assert paths, "CLI must report the recoverable SQLite backup path"
    import sqlite_vec
    conn = sqlite3.connect(paths[0])
    try:
        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        for table, rows in original_state.items():
            assert conn.execute(f"SELECT * FROM {table} ORDER BY 1").fetchall() == rows
        assert conn.execute("SELECT * FROM nodes ORDER BY 1").fetchall() == graph["durable"]["nodes"]
        assert conn.execute("SELECT * FROM edges ORDER BY 1").fetchall() == graph["durable"]["edges"]
    finally:
        conn.close()
    return paths[0]


@pytest.mark.parametrize("answer,interactive", [("n\n", True), ("\n", True), ("", True), ("", False)])
def test_decline_or_missing_confirmation_preserves_index(graph, monkeypatch, capsys, answer, interactive):
    before = state(graph["original"])
    code, output = invoke(graph, monkeypatch, capsys, "rebuild", answer=answer, interactive=interactive)
    assert "invalid choice" not in output, "rebuild must be a registered CLI command"
    assert code != 0
    assert state(graph["original"]) == before
    assert graph["provider"].calls == []
    assert_graph_preserved(graph)
    assert "text-embedding-3-small" in output and "text-embedding-3-large" in output
    assert str(Path(graph["original"].data_dir)) in output
    assert "token" in output.lower() and "cost" in output.lower()
    assert "2" in output and "semantic" in output.lower()


@pytest.mark.parametrize("same_identity", [False, True])
def test_approved_rebuild_recomputes_and_keeps_recovery_backup(graph, monkeypatch, capsys, same_identity):
    before = state(graph["original"])
    if same_identity:
        graph["target"] = graph["configure"](model="text-embedding-3-small", dimensions=2)
    graph["provider"].value = 0.7
    config_bytes = graph["config"].read_bytes()
    code, output = invoke(graph, monkeypatch, capsys, "rebuild", "--yes")
    assert code == 0, output
    assert "Resume queued work:" not in output
    after = state(graph["target"])
    assert after["node_vectors"] != before["node_vectors"]
    assert len(after["node_vectors"]) == 2
    assert dict(after["vec_meta"])["embedding_fingerprint"] == vectors.embedding_fingerprint(graph["target"])
    assert dict(after["vec_meta"])["embedding_dim"] == str(graph["target"].embedding.dimensions)
    assert any("alpha" in str(call["input"]) for call in graph["provider"].calls)
    assert any("beta" in str(call["input"]) for call in graph["provider"].calls)
    assert graph["config"].read_bytes() == config_bytes
    assert_graph_preserved(graph)
    assert_backup_preserved(graph, output, before)


def test_backup_restores_the_graph_by_the_printed_steps(graph, monkeypatch, capsys):
    """Follow the restore hint on the real files: graph, index and calibration
    come back, and the original configuration searches them again."""
    from kindex.grounding import load_calibration
    from kindex.snapshots import RESTORE_HINT

    graph["target"] = graph["configure"](model="text-embedding-3-small", dimensions=3)
    calibrations = seed_calibrations(graph)
    with closing(Store(graph["original"], manage_project_storage=False)) as store:
        queued = store.add_node("gamma", content="gamma waits for its vector", queue_embedding=True)
        live = store.db_path.resolve()
        nodes = [tuple(row) for row in store.conn.execute("SELECT * FROM nodes ORDER BY 1")]
        edges = [tuple(row) for row in store.conn.execute("SELECT * FROM edges ORDER BY 1")]
        queue = store.get_meta(vectors.EMBED_QUEUE_META)
        assert queued in queue
    before = state(graph["original"])
    graph["provider"].value = 0.7
    code, output = invoke(graph, monkeypatch, capsys, "rebuild", "--yes")
    assert code == 0, output
    assert RESTORE_HINT in output
    backup = Path(next(line for line in output.splitlines()
                       if line.startswith("Backup: ")).removeprefix("Backup: "))

    # Edit after the backup on a connection that is never checkpointed, as a
    # killed client leaves it: a stale -wal beside the live file.
    later = sqlite3.connect(live)
    later.execute("PRAGMA wal_autocheckpoint=0")
    later.execute("INSERT INTO meta(key, value) VALUES ('after-the-backup', 'x')")
    later.commit()
    left_behind = {path.name: path.read_bytes() for path in live.parent.glob(live.name + "-*")}
    later.close()
    for name, data in left_behind.items():
        (live.parent / name).write_bytes(data)
    assert left_behind[live.name + "-wal"]

    for suffix in ("-wal", "-shm"):
        sidecar = live.with_name(live.name + suffix)
        sidecar.rename(graph["root"] / sidecar.name)
    shutil.copyfile(backup, live)

    graph["provider"].calls.clear()
    graph["provider"].value = 0.1
    assert state(graph["original"]) == before
    with closing(Store(graph["original"], manage_project_storage=False)) as store:
        assert [tuple(row) for row in store.conn.execute("SELECT * FROM nodes ORDER BY 1")] == nodes
        assert [tuple(row) for row in store.conn.execute("SELECT * FROM edges ORDER BY 1")] == edges
        assert store.get_meta("after-the-backup") is None
        assert store.get_meta(vectors.EMBED_QUEUE_META) == queue
        assert calibration_metadata(store.conn) == calibrations
        assert load_calibration(store, "openai", "text-embedding-3-small") is not None
        assert {hit["id"] for hit in vectors.vector_search(store, "durable evidence")} == graph["ids"]
        assert store.fts_search("durable")
    assert len(graph["provider"].calls) == 1  # The query alone: nothing was embedded again.


@pytest.mark.parametrize("failure", ["missing_key", "authentication", "backup"])
def test_readiness_and_backup_fail_closed(graph, monkeypatch, capsys, failure):
    before = state(graph["original"])
    if failure == "missing_key":
        monkeypatch.delenv("OPENAI_API_KEY")
    elif failure == "authentication":
        graph["provider"].deny = True
    else:
        # Existing supported backup storage is physically unwritable: fail even as root.
        blocker = graph["root"] / "not-a-directory"
        blocker.write_text("block backup directory creation")
        monkeypatch.setenv("XDG_STATE_HOME", str(blocker))
    code, output = invoke(graph, monkeypatch, capsys, "rebuild", "--yes")
    assert "invalid choice" not in output
    assert code != 0
    assert state(graph["original"]) == before
    assert_graph_preserved(graph)
    assert "fake-key-for-offline-test" not in output


def test_partial_failure_keeps_successful_work_and_queued_resume(graph, monkeypatch, capsys):
    before = state(graph["original"])
    graph["provider"].value = 0.7
    graph["provider"].fail_text = "beta"
    code, output = invoke(graph, monkeypatch, capsys, "rebuild", "--yes")
    assert "invalid choice" not in output
    assert code != 0
    assert_backup_preserved(graph, output, before)
    partial = state(graph["target"])
    assert len(partial["node_vectors"]) == 1
    assert_graph_preserved(graph)
    assert "kin embed drain" in output
    graph["provider"].fail_text = None
    graph["provider"].calls.clear()
    code, output = invoke(graph, monkeypatch, capsys, "drain")
    assert code == 0, output
    assert "Embedding rebuild progress" not in output
    complete = state(graph["target"])
    assert len(complete["node_vectors"]) == 2
    assert set(partial["node_vectors"]).issubset(set(complete["node_vectors"]))
    assert not any("alpha" in str(call["input"]) for call in graph["provider"].calls)
    assert any("beta" in str(call["input"]) for call in graph["provider"].calls)


@pytest.mark.parametrize("json_output", [False, True])
def test_rebuild_deferred_edit_exits_nonzero_and_preserves_pending_work(graph, monkeypatch, capsys, json_output):
    provider = graph["provider"]
    edited = []

    def edit_during_embedding(request, **kwargs):
        if "beta" in str(json.loads(request.data)["input"]) and not edited:
            with closing(Store(graph["target"], manage_project_storage=False)) as store:
                node_id = store.conn.execute("SELECT id FROM nodes WHERE title='beta'").fetchone()[0]
                store.edit_node(node_id, content="beta edited during the paid request")
                edited.append(node_id)
        return provider(request, **kwargs)

    monkeypatch.setattr("urllib.request.urlopen", edit_during_embedding)
    args = ["rebuild", "--yes", "--json"] if json_output else ["rebuild", "--yes"]
    code, output = invoke(graph, monkeypatch, capsys, *args)
    assert edited
    assert code == 1, output
    message = "Embedding work deferred: input_changed; pending nodes: 1."
    if json_output:
        result, _ = json.JSONDecoder().raw_decode(output)
        assert result["status"] == "failed"
        assert result["deferred_reason"] == "input_changed"
        assert result["queue_pending"] == 1
        assert result["coverage_complete"] is False
        assert result["resume"] == "kin embed drain --max-jobs 1 --time-budget inf"
        assert result["message"] == message
    else:
        assert "Embedding rebuild: failed; 1 embedded, 0 failed." in output
        assert message in output
        assert "Resume queued work: kin embed drain" in output
    with closing(Store(graph["target"], manage_project_storage=False)) as store:
        assert json.loads(store.get_meta(vectors.EMBED_QUEUE_META)) == edited
        assert vectors.embedding_status(store)["fresh_nodes"] == 1
    provider.calls.clear()
    code, output = invoke(graph, monkeypatch, capsys, "drain")
    assert code == 0, output
    assert len(provider.calls) == 1
    with closing(Store(graph["target"], manage_project_storage=False)) as store:
        assert vectors.embedding_status(store)["coverage_complete"] is True


def test_rebuild_unknown_pending_storage_failure_still_reports_recovery(graph, monkeypatch, capsys):
    before = state(graph["original"])
    drain = vectors.drain_embedding_queue
    denied = []

    def drain_with_storage_fault(store, *args, **kwargs):
        def authorize(action, table, detail, database, source):
            if action == sqlite3.SQLITE_READ and table == "sqlite_master":
                denied.append(table)
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        store.conn.set_authorizer(authorize)
        try:
            return drain(store, *args, **kwargs)
        finally:
            store.conn.set_authorizer(None)

    monkeypatch.setattr(vectors, "drain_embedding_queue", drain_with_storage_fault)
    code, output = invoke(graph, monkeypatch, capsys, "rebuild", "--yes", "--json")
    result, _ = json.JSONDecoder().raw_decode(output)
    assert denied
    assert code == 1, output
    assert result["status"] == "persistence_error"
    assert result["queue_pending"] is None
    assert result["resume"] == f"kin embed drain --max-jobs {sys.maxsize} --time-budget inf"
    assert "inspect kin embed status" in result["message"]
    assert_backup_preserved(graph, output, before)
    with closing(Store(graph["target"], manage_project_storage=False)) as store:
        assert set(json.loads(store.get_meta(vectors.EMBED_QUEUE_META))) == graph["ids"]
    monkeypatch.setattr(vectors, "drain_embedding_queue", drain)
    code, output = invoke(graph, monkeypatch, capsys, "drain")
    assert code == 0, output
    assert len(state(graph["target"])["node_vectors"]) == 2


@pytest.mark.parametrize("damage", ["unreadable", "{not json", '{"a": 1}', "[]"])
def test_rebuild_never_reports_success_when_its_queue_was_lost(graph, monkeypatch, capsys, damage):
    """The ordinary drain reads a damaged or unreadable queue as an empty one."""
    before = state(graph["original"])
    drain = vectors.drain_embedding_queue

    def drain_a_lost_queue(store, *args, **kwargs):
        if damage != "unreadable":
            store.set_meta(vectors.EMBED_QUEUE_META, damage)
            return drain(store, *args, **kwargs)
        read = store.get_meta

        def unreadable(key, *rest):
            if key == vectors.EMBED_QUEUE_META:
                raise sqlite3.OperationalError("disk I/O error")
            return read(key, *rest)

        store.get_meta = unreadable
        return drain(store, *args, **kwargs)

    monkeypatch.setattr(vectors, "drain_embedding_queue", drain_a_lost_queue)
    code, output = invoke(graph, monkeypatch, capsys, "rebuild", "--yes", "--json")
    result, _ = json.JSONDecoder().raw_decode(output)
    assert code == 1, output
    assert result["status"] == "persistence_error"
    assert result["queue_pending"] is None
    assert result["resume"] == f"kin embed drain --max-jobs {sys.maxsize} --time-budget inf"
    assert "inspect kin embed status" in result["message"]
    assert_backup_preserved(graph, output, before)


@pytest.mark.parametrize("moment", ["before the nodes are read", "after the nodes are read"])
def test_an_edit_during_planning_is_never_approved(graph, monkeypatch, capsys, moment):
    """A note another client saves while the plan is made must not be left out."""
    select = vectors.select_reindex_nodes

    def save_a_note():
        with closing(Store(graph["original"], manage_project_storage=False)) as other:
            other.add_node("gamma", content="gamma arrived during planning", queue_embedding=False)

    def select_with_a_concurrent_edit(store, **filters):
        if moment.startswith("before"):
            save_a_note()
        nodes = select(store, **filters)
        if moment.startswith("after"):
            save_a_note()
        return nodes

    monkeypatch.setattr(vectors, "select_reindex_nodes", select_with_a_concurrent_edit)
    code, output = invoke(graph, monkeypatch, capsys, "rebuild", "--yes", "--json")
    result, _ = json.JSONDecoder().raw_decode(output)
    assert code == 1, output
    assert result["status"] == "refused"
    assert "preview again" in result["message"]
    assert graph["provider"].calls == []
    assert backups(graph) == []
    assert len(state(graph["original"])["node_vectors"]) == 2


@pytest.mark.parametrize("prequarantined", [True, False])
@pytest.mark.parametrize("graph", [1536], indirect=True)
@pytest.mark.parametrize("json_output", [False, True])
def test_rebuild_tracks_terminal_input_without_unfinishable_resume(graph, monkeypatch, capsys, prequarantined, json_output):
    graph["target"] = graph["configure"](model="text-embedding-3-small", dimensions=1536)
    with closing(Store(graph["original"], manage_project_storage=False)) as store:
        bad = store.add_node("oversized", content="word " * 12000, queue_embedding=True)
        if prequarantined:
            vectors.quarantine_oversized_queue_items(store)
            record = json.loads(store.get_meta(vectors.EMBED_QUARANTINE_META))["items"][bad]
            assert record["kind"] == "input_too_large"
    provider = graph["provider"]

    def reject_oversized(request, **kwargs):
        if "word word" in str(json.loads(request.data).get("input")):
            provider.calls.append(json.loads(request.data))
            raise HTTPError(request.full_url, 400, "input too long", {},
                            io.BytesIO(b'{"error":{"code":"input_too_large"}}'))
        return provider(request, **kwargs)

    monkeypatch.setattr("urllib.request.urlopen", reject_oversized)
    args = ["rebuild", "--yes", "--json"] if json_output else ["rebuild", "--yes"]
    code, output = invoke(graph, monkeypatch, capsys, *args)
    assert code == 0, output
    if json_output:
        result, _ = json.JSONDecoder().raw_decode(output)
        assert result["status"] == "completed_with_quarantine"
        assert result["quarantined"] == 1
        assert result["coverage_complete"] is False
        assert result["queue_pending"] == 0
        assert "resume" not in result
        message = result["message"]
    else:
        assert "Embedding rebuild: completed_with_quarantine" in output
        message = output
    assert "Index was replaced" in message
    assert "Quarantined inputs not embedded: 1" in message
    assert "Inspect kin embed status" in message
    assert "Do not re-run rebuild" in message
    assert "kin embed reindex --stale" not in output
    assert "quarantin" in output.lower()
    with closing(Store(graph["target"], manage_project_storage=False)) as store:
        quarantine = json.loads(store.get_meta(vectors.EMBED_QUARANTINE_META))["items"]
        assert quarantine[bad]["kind"] == "input_too_large"
        assert quarantine[bad]["fingerprint"] == vectors.embedding_fingerprint(graph["target"])
        if prequarantined:
            assert quarantine[bad] == record
        assert len(state(graph["target"])["node_vectors"]) == 2
        assert json.loads(store.get_meta(vectors.EMBED_QUEUE_META)) == []
    assert sum("word word" in str(call.get("input")) for call in provider.calls) == (0 if prequarantined else 1)
    calls = len(provider.calls)
    code, output = invoke(graph, monkeypatch, capsys, "drain")
    assert len(provider.calls) == calls


def test_rebuild_missing_database_refuses_without_creating_it(graph, monkeypatch, capsys):
    target = graph["target"].model_copy(deep=True)
    target.data_dir = str(graph["root"] / "mistyped" / "graph")
    graph["config"].write_text(json.dumps(target.model_dump(mode="json")))
    code, output = invoke(graph, monkeypatch, capsys, "rebuild", "--yes")
    assert code == 1
    assert "existing database" in output.lower()
    assert not Path(target.data_dir).exists()
    assert graph["provider"].calls == []


def test_quarantine_does_not_hide_transient_pending_failure(graph, monkeypatch, capsys):
    graph["target"] = graph["configure"](model="text-embedding-3-small", dimensions=2)
    with closing(Store(graph["target"], manage_project_storage=False)) as store:
        store.add_node("oversized", content="word " * 12000, queue_embedding=True)
        vectors.quarantine_oversized_queue_items(store)
    graph["provider"].fail_text = "beta"
    code, output = invoke(graph, monkeypatch, capsys, "rebuild", "--yes", "--json")
    result, _ = json.JSONDecoder().raw_decode(output)
    assert code == 1
    assert result["status"] == "failed"
    assert result["queue_pending"] == 1
    assert result["quarantined"] == 1
    assert result["resume"] == "kin embed drain --max-jobs 1 --time-budget inf"


def test_late_arrivals_keep_success_and_full_backlog_hint(graph, monkeypatch, capsys):
    provider = graph["provider"]
    late = []

    def add_during_embedding(request, **kwargs):
        if "readiness probe" not in str(json.loads(request.data)["input"]) and not late:
            with closing(Store(graph["target"], manage_project_storage=False)) as store:
                late.append(store.add_node("late arrival", content="new work after selected rebuild",
                                           queue_embedding=True))
        return provider(request, **kwargs)

    monkeypatch.setattr("urllib.request.urlopen", add_during_embedding)
    code, output = invoke(graph, monkeypatch, capsys, "rebuild", "--yes", "--json")
    result, _ = json.JSONDecoder().raw_decode(output)
    assert code == 0
    assert result["status"] == "ok"
    assert result["queue_pending"] == 1
    assert result["resume"] == "kin embed drain --max-jobs 1 --time-budget inf"
    with closing(Store(graph["target"], manage_project_storage=False)) as store:
        assert json.loads(store.get_meta(vectors.EMBED_QUEUE_META)) == late


def test_rebuild_voyage_contextual_groups_use_contextual_endpoint(graph, monkeypatch, capsys):
    monkeypatch.setenv("VOYAGE_API_KEY", "fake-voyage-key-for-offline-test")
    graph["target"] = graph["configure"](
        provider="voyage", model="voyage-context-4", dimensions=3, strategy="contextual",
        chunk_chars=32, chunk_overlap_chars=0, max_group_chunks=2)
    calls = []

    def voyage(request, **kwargs):
        body = json.loads(request.data)
        calls.append((request.full_url, body))
        assert request.full_url == "https://api.voyageai.com/v1/contextualizedembeddings"
        assert body["model"] == "voyage-context-4"
        assert body["output_dimension"] == 3
        return io.BytesIO(json.dumps({"data": [{"data": [
            {"index": i, "embedding": [0.2, 0.3, 0.4]}
            for i, chunk in enumerate(body["inputs"][0])]}]}).encode())

    monkeypatch.setattr("urllib.request.urlopen", voyage)
    code, output = invoke(graph, monkeypatch, capsys, "rebuild", "--yes")
    assert code == 0, output
    assert len(calls) >= 3  # Readiness plus both documents' contextual groups.
    assert calls[0][1]["inputs"] == [["Kindex embedding rebuild readiness probe."]]
    assert all(body["input_type"] == "document" for _, body in calls)
    assert all(1 <= len(body["inputs"][0]) <= 2 for _, body in calls[1:])
    with closing(Store(graph["target"], manage_project_storage=False)) as store:
        status = vectors.embedding_status(store)
        assert status["fresh_nodes"] == status["eligible_nodes"] == 2
        assert status["vector_rows"] > 2
        rows = store.conn.execute("SELECT node_id, fingerprint FROM node_vector_meta").fetchall()
        assert {row["node_id"] for row in rows} == graph["ids"]
        assert {row["fingerprint"] for row in rows} == {vectors.embedding_fingerprint(graph["target"])}


def test_ordinary_cli_reindex_never_rebuilds_incompatible_index(graph, monkeypatch, capsys):
    before = state(graph["original"])
    code, output = invoke(graph, monkeypatch, capsys, "reindex")
    assert code != 0
    assert state(graph["original"]) == before
    assert graph["provider"].calls == []
    assert_graph_preserved(graph)
    assert "fingerprint" in output.lower()
    assert output.index("Restore the matching") < output.index("kin embed rebuild")
    assert "destructive replacement" in output


def test_explicit_interactive_approval_can_rebuild(graph, monkeypatch, capsys):
    before = state(graph["original"])
    graph["provider"].value = 0.7
    code, output = invoke(graph, monkeypatch, capsys, "rebuild", answer="y\n", interactive=True)
    assert code == 0, output
    assert len(state(graph["target"])["node_vectors"]) == 2
    assert_graph_preserved(graph)
    assert_backup_preserved(graph, output, before)



def test_concurrent_embedding_writer_refuses_rebuild_without_provider_calls(graph, monkeypatch, capsys):
    import fcntl

    before = state(graph["original"])
    with closing(Store(graph["original"], manage_project_storage=False)) as store:
        lock_path = store.db_path.resolve().with_suffix(".embedding.lock")
    # Real OS lock, using the established embedding-writer lock protocol.
    with lock_path.open("a+") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        code, output = invoke(graph, monkeypatch, capsys, "rebuild", "--yes")
    assert "invalid choice" not in output
    assert code != 0
    assert graph["provider"].calls == []
    assert state(graph["original"]) == before
    assert_graph_preserved(graph)


def test_index_identity_changed_during_confirmation_cannot_reuse_approval(graph, monkeypatch, capsys):
    before = state(graph["original"])
    concurrent = graph["original"].model_copy(deep=True)
    concurrent.embedding.model = "concurrent-operator-index"
    concurrent_fingerprint = vectors.embedding_fingerprint(concurrent)
    changed = []

    def another_operator_changes_index():
        with closing(Store(graph["original"], manage_project_storage=False)) as store:
            store.conn.execute("UPDATE vec_meta SET value=? WHERE key='embedding_fingerprint'",
                               (concurrent_fingerprint,))
            store.conn.commit()
        changed.append(True)

    code, output = invoke(graph, monkeypatch, capsys, "rebuild", answer="y\n", interactive=True,
                          before_answer=another_operator_changes_index)
    assert "invalid choice" not in output
    assert changed, "fixture must change the stored identity after preview and before approval"
    assert code != 0
    assert graph["provider"].calls == []
    after = state(concurrent)
    assert after["node_vectors"] == before["node_vectors"]
    assert after["node_vector_meta"] == before["node_vector_meta"]
    assert dict(after["vec_meta"])["embedding_fingerprint"] == concurrent_fingerprint
    assert_graph_preserved(graph)


def test_transient_workspace_policy_refuses_even_explicit_yes(graph, monkeypatch, capsys):
    before = state(graph["original"])
    # Public project-store policy marker: descendants cannot authorize paid indexing.
    (graph["root"] / ".kindex-no-index").touch()
    code, output = invoke(graph, monkeypatch, capsys, "rebuild", "--yes")
    assert "invalid choice" not in output
    assert code != 0
    assert "transient" in output.lower()
    assert graph["provider"].calls == []
    assert state(graph["original"]) == before
    assert_graph_preserved(graph)


def test_backup_path_is_reported_before_provider_interrupts_rebuild(graph, monkeypatch, capsys):
    before = state(graph["original"])
    provider = graph["provider"]
    notices = []

    def interrupt_document_request(request, **kwargs):
        body = json.loads(request.data)
        if any(word in str(body["input"]) for word in ("alpha", "beta")):
            # This happens during real document embedding, after readiness probing.
            captured = capsys.readouterr()
            notices.append(captured.out + captured.err)
            raise KeyboardInterrupt("offline interruption during document embedding")
        return provider(request, **kwargs)

    monkeypatch.setattr("urllib.request.urlopen", interrupt_document_request)
    try:
        code, output = invoke(graph, monkeypatch, capsys, "rebuild", "--yes")
        assert code != 0, output
    except KeyboardInterrupt:
        pass
    assert notices, "the test must reach post-approval document embedding"
    assert_backup_preserved(graph, notices[0], before)
    assert_graph_preserved(graph)


def test_interrupted_rebuild_reports_full_backlog_resume_without_repaying_fresh_nodes(graph, monkeypatch, capsys):
    with closing(Store(graph["original"], manage_project_storage=False)) as store:
        for i in range(10):
            store.add_node(f"document-{i}", content=f"distinct durable document {i}", queue_embedding=False)
        graph["durable"] = {table: [tuple(row) for row in store.conn.execute(f"SELECT * FROM {table} ORDER BY 1")]
                            for table in ("nodes", "edges", "activity_log")}
    before = state(graph["original"])
    provider = graph["provider"]
    documents = []

    def interrupt_seventh(request, **kwargs):
        text = str(json.loads(request.data)["input"])
        if "readiness probe" not in text:
            documents.append(text)
            if len(documents) == 7:
                raise KeyboardInterrupt("offline seventh document interruption")
        return provider(request, **kwargs)

    monkeypatch.setattr("urllib.request.urlopen", interrupt_seventh)
    with pytest.raises(KeyboardInterrupt):
        invoke(graph, monkeypatch, capsys, "rebuild", "--yes")
    captured = capsys.readouterr()
    assert "reset committed" in captured.err
    assert "pending nodes: 12" in captured.err
    command = "kin embed drain --max-jobs 12 --time-budget inf"
    assert command in captured.err
    assert_backup_preserved(graph, captured.out + captured.err, before)
    partial = state(graph["target"])
    assert len(partial["node_vectors"]) == 6
    with closing(Store(graph["target"], manage_project_storage=False)) as store:
        assert len(json.loads(store.get_meta(vectors.EMBED_QUEUE_META))) == 12
    provider.calls.clear()
    monkeypatch.setattr("urllib.request.urlopen", provider)
    code, output = invoke(graph, monkeypatch, capsys, "drain", "--max-jobs", "12", "--time-budget", "inf")
    assert code == 0, output
    assert len(provider.calls) == 6
    assert not {str(call["input"]) for call in provider.calls}.intersection(documents[:6])
    assert set(partial["node_vectors"]).issubset(set(state(graph["target"])["node_vectors"]))
    with closing(Store(graph["target"], manage_project_storage=False)) as store:
        assert vectors.embedding_status(store)["fresh_nodes"] == 12
        assert vectors.embedding_status(store)["queue_pending"] == 0


@pytest.mark.parametrize("phase", ["probe", "backup"])
def test_interrupt_before_reset_has_no_resume_advice(graph, monkeypatch, capsys, phase):
    before = state(graph["original"])

    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt("offline pre-reset interruption")

    if phase == "probe":
        monkeypatch.setattr("urllib.request.urlopen", interrupt)
    else:
        monkeypatch.setattr("kindex.snapshots.snapshot_connection", interrupt)
    with pytest.raises(KeyboardInterrupt):
        invoke(graph, monkeypatch, capsys, "rebuild", "--yes")
    captured = capsys.readouterr()
    assert "reset committed" not in captured.err
    assert "kin embed drain" not in captured.err
    assert state(graph["original"]) == before


def test_target_index_creation_failure_rolls_back_original_index(graph, monkeypatch, capsys):
    graph["target"] = graph["configure"](model="text-embedding-3-small", dimensions=3)
    calibration_before = seed_calibrations(graph)
    before = state(graph["original"])
    open_selected_store = cli._store
    storage_events = []

    def open_store_with_creation_fault(args):
        store = open_selected_store(args)

        def authorize(action, table, detail, database, source):
            if table == "node_vectors":
                if action == sqlite3.SQLITE_DROP_VTABLE:
                    storage_events.append("drop original index")
                elif action == sqlite3.SQLITE_CREATE_VTABLE:
                    storage_events.append("reject target index creation")
                    return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        store.conn.set_authorizer(authorize)
        return store

    # Keep CLI config/scope resolution and the real SQLite connection. Only the
    # database's permission to create the replacement virtual table is denied.
    monkeypatch.setattr(cli, "_store", open_store_with_creation_fault)
    code, output = invoke(graph, monkeypatch, capsys, "rebuild", "--yes")
    assert "invalid choice" not in output
    assert storage_events == ["drop original index", "reject target index creation"], storage_events
    assert code != 0
    assert state(graph["original"]) == before
    assert_graph_preserved(graph)
    backup = assert_backup_preserved(graph, output, before)
    assert "Resume queued work:" not in output
    from kindex.grounding import load_calibration
    with closing(Store(graph["original"], manage_project_storage=False)) as store:
        assert calibration_metadata(store.conn) == calibration_before
        assert load_calibration(store, "openai", "text-embedding-3-small") is not None
    with closing(sqlite3.connect(backup)) as conn:
        assert calibration_metadata(conn) == calibration_before


def test_json_verbose_rebuild_keeps_stdout_machine_readable(graph, monkeypatch, capsys):
    before = state(graph["original"])
    provider = graph["provider"]
    notices = []
    documents = []

    def observe_progress(request, **kwargs):
        if "readiness probe" not in str(json.loads(request.data)["input"]):
            documents.append(True)
            if len(documents) == 2:
                during = capsys.readouterr()
                assert during.out == ""
                notices.append(during.err)
                assert "Embedding rebuild progress: 1/2" in during.err
        return provider(request, **kwargs)

    monkeypatch.setattr("urllib.request.urlopen", observe_progress)
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    monkeypatch.setattr(sys, "argv", [
        "kin", "embed", "rebuild", "--yes", "--json", "--verbose",
        "--config", str(graph["config"]),
    ])
    code = 0
    try:
        cli.main()
    except SystemExit as exc:
        code = exc.code
    captured = capsys.readouterr()
    captured = captured._replace(err="".join(notices) + captured.err)
    assert code == 0, captured.out + captured.err
    result = json.loads(captured.out)
    assert result["status"] == "ok"
    assert "text-embedding-3-small" in captured.err
    assert "text-embedding-3-large" in captured.err
    assert_backup_preserved(graph, captured.err, before)


def test_access_metadata_change_during_confirmation_explains_quiescence(graph, monkeypatch, capsys):
    before = state(graph["original"])
    touches = []
    node_id = next(iter(graph["ids"]))
    with closing(Store(graph["original"], manage_project_storage=False)) as store:
        store.conn.execute("UPDATE nodes SET last_accessed = '2000-01-01' WHERE id = ?", (node_id,))
        store.conn.commit()

    def concurrent_read():
        with closing(Store(graph["original"], manage_project_storage=False)) as store:
            assert store.get_node(node_id)
        touches.append(True)

    code, output = invoke(graph, monkeypatch, capsys, "rebuild", answer="y\n", interactive=True,
                          before_answer=concurrent_read)
    assert touches
    assert code != 0
    assert "pause other Kindex clients/daemons" in output
    assert graph["provider"].calls == []
    assert state(graph["original"]) == before


@pytest.mark.parametrize("confirmed", [False, True])
def test_auxiliary_sqlite_connections_close_on_return(graph, monkeypatch, capsys, confirmed):
    connect = sqlite3.connect
    auxiliary = []

    def track_connection(database, *args, **kwargs):
        connection = connect(database, *args, **kwargs)
        if str(database) == ":memory:" or str(database).endswith("?mode=ro"):
            auxiliary.append(connection)
        return connection

    monkeypatch.setattr(sqlite3, "connect", track_connection)
    args = ["rebuild", "--yes"] if confirmed else ["rebuild"]
    code, output = invoke(graph, monkeypatch, capsys, *args)
    assert code == (0 if confirmed else 1), output
    assert auxiliary
    if confirmed:
        assert len(auxiliary) > 1  # Probe(s) and the actual backup reader ran.
    for connection in auxiliary:
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            connection.execute("SELECT 1")



def calibration_metadata(connection):
    return dict(connection.execute(
        "SELECT key, value FROM meta WHERE key LIKE 'grounding.calibration.%'"))


def seed_calibrations(graph):
    from kindex.grounding import CalibrationRecord, save_calibration

    with closing(Store(graph["original"], manage_project_storage=False)) as store:
        # Two historical generations for the rebuilding model and an unrelated
        # model's active record must remain independently auditable.
        for model, timestamp, floor in (
            ("text-embedding-3-small", "2026-01-01T00:00:00", 0.8),
            ("text-embedding-3-small", "2026-02-01T00:00:00", 0.9),
            ("text-embedding-3-large", "2026-03-01T00:00:00", 0.7),
        ):
            save_calibration(store, CalibrationRecord(
                provider="openai", model=model, floor=floor, percentile=95,
                sample_size=20, corpus_node_count=2, embedding_count=2,
                calibrated_at=timestamp))
        return calibration_metadata(store.conn)


def test_rebuild_invalidates_only_target_model_active_calibration(graph, monkeypatch, capsys):
    from kindex.grounding import (CALIBRATION_META_PREFIX, UNCALIBRATED,
                                  evaluate, load_calibration)

    # A dimension change retains the provider/model key and final vector count,
    # so coverage counts alone cannot establish that the old floor is obsolete.
    graph["target"] = graph["configure"](model="text-embedding-3-small", dimensions=3)
    graph["target"].grounding.enforce = True
    graph["config"].write_text(json.dumps(graph["target"].model_dump(mode="json")))
    calibration_before = seed_calibrations(graph)
    before = state(graph["original"])
    hits = [(next(iter(graph["ids"])), 0.5)]
    with closing(Store(graph["original"], manage_project_storage=False)) as store:
        verdict = evaluate(store, graph["target"], hits,
                           provider="openai", model="text-embedding-3-small")
        assert verdict.enforced and verdict.dropped == 1

    code, output = invoke(graph, monkeypatch, capsys, "rebuild", "--yes")
    assert code == 0, output
    assert len(state(graph["target"])["node_vectors"]) == 2
    with closing(Store(graph["target"], manage_project_storage=False)) as store:
        assert load_calibration(store, "openai", "text-embedding-3-small") is None
        expected = dict(calibration_before)
        del expected[f"{CALIBRATION_META_PREFIX}openai:text-embedding-3-small"]
        assert calibration_metadata(store.conn) == expected
        verdict = evaluate(store, graph["target"], hits,
                           provider="openai", model="text-embedding-3-small")
        assert verdict.verdict == UNCALIBRATED
        assert not verdict.enforced and verdict.dropped == 0
    assert_graph_preserved(graph)
    backup = assert_backup_preserved(graph, output, before)
    with closing(sqlite3.connect(backup)) as conn:
        assert calibration_metadata(conn) == calibration_before
