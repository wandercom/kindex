"""What an agent or a session hands Kindex is kept, or refused out loud."""
from __future__ import annotations

import asyncio
import contextlib
import io
import json
import sqlite3
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

pytest.importorskip("mcp", reason="mcp not installed")

from kindex import cli, mcp_lite, mcp_server
from kindex.config import Config
from kindex.store import Store


@pytest.fixture
def graph(tmp_path, monkeypatch):
    config = Config(data_dir=str(tmp_path / "data"), llm={"enabled": False})
    store = Store(config)
    monkeypatch.setattr(mcp_server, "_config", config)
    monkeypatch.setattr(mcp_server, "_store", store)
    yield store
    store.close()


def call(server, tool, **arguments):
    """A tool call as a client makes it: through the framework's argument check."""
    result = asyncio.run(server.call_tool(tool, arguments))
    blocks = result[0] if isinstance(result, tuple) else result
    return "\n".join(block.text for block in blocks)


def only_node(store):
    nodes = store.all_nodes(limit=10)
    assert len(nodes) == 1, nodes
    return nodes[0]


def test_add_keeps_an_end_date(graph):
    said = call(mcp_server.mcp, "add", text="Freeze deploys for the audit",
                node_type="constraint", expires="2099-01-31")
    assert "holds until 2099-01-31" in said
    assert only_node(graph)["extra"]["expires"] == "2099-01-31"


@pytest.mark.parametrize("day", ["tomorrow", "2099-02-30", "2099-1-1"])
def test_add_refuses_an_end_date_it_cannot_read(graph, day):
    assert call(mcp_server.mcp, "add", text="Freeze deploys", expires=day).startswith("Error:")
    assert graph.all_nodes(limit=10) == []


@pytest.mark.parametrize("tool, arguments", [
    ("add", {"text": "Freeze deploys", "expiry": "2099-01-31"}),
    ("edit", {"node_id": "rule", "title": "New title", "expiry": "2099-01-31"}),
    ("supersede", {"node_id": "rule", "new_text": "New rule", "why": "it moved"}),
    ("invalidate", {"node_id": "rule", "note": "lifted"}),
    ("verify", {"node_id": "rule", "note": "checked"}),
    ("link", {"node_a": "rule", "node_b": "other", "kind": "supports"}),
    ("learn", {"text": "We chose Postgres because it is boring.", "tag": "db"}),
])
def test_an_unknown_field_is_refused_and_nothing_changes(graph, tool, arguments):
    for title in ("rule", "other"):
        graph.add_node(title=title, content=f"the {title}", node_id=title)
    before = [graph.get_node(title) for title in ("rule", "other")]
    unknown = [name for name in arguments
               if name in ("expiry", "why", "note", "kind", "tag")][0]
    with pytest.raises(Exception, match=f"{tool} has no field '{unknown}'") as refused:
        call(mcp_server.mcp, tool, **arguments)
    assert "It takes:" in str(refused.value)
    assert arguments[unknown] not in str(refused.value)
    assert len(graph.all_nodes(limit=10)) == 2
    keep = ("title", "content", "status", "invalid_at", "extra")
    after = [graph.get_node(title) for title in ("rule", "other")]
    assert [[n[k] for k in keep] for n in after] == [[n[k] for k in keep] for n in before]


def test_the_schema_says_unknown_fields_are_refused():
    tools = {tool.name: tool for tool in asyncio.run(mcp_server.mcp.list_tools())}
    for name in mcp_server.NOTE_WRITE_TOOLS:
        assert tools[name].inputSchema["additionalProperties"] is False


def test_the_repository_server_refuses_them_too(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    server = mcp_lite.create_server(repo, no_kinbase=True)
    with pytest.raises(Exception, match="add has no field 'expiry'"):
        call(server, "add", text="Freeze deploys", expiry="2099-01-31")
    assert "holds until 2099-01-31" in call(
        server, "add", text="Freeze deploys", expires="2099-01-31")


def add_args(tmp_path, *argv):
    return cli.build_parser().parse_args(["add", *argv, "--data-dir", str(tmp_path / "data")])


def test_kin_add_keeps_an_end_date_on_any_note(graph, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("KIN_NO_LLM", "1")
    text = "We chose the old queue because the audit is open"
    cli.cmd_add(add_args(tmp_path, text, "--type", "decision", "--expires", "2099-01-31"))
    assert "holds until 2099-01-31" in capsys.readouterr().out
    [node] = graph.all_nodes(node_type="decision", limit=10)
    assert (node["content"], node["extra"]["expires"]) == (text, "2099-01-31")


def test_kin_add_refuses_a_date_it_cannot_read(graph, tmp_path):
    with pytest.raises(SystemExit):
        cli.cmd_add(add_args(tmp_path, "Watch the queue", "--type", "watch",
                             "--expires", "tomorrow"))
    assert graph.all_nodes(limit=10) == []


@pytest.mark.parametrize("node_type", ["watch", "decision"])
def test_kin_add_refuses_an_empty_date(graph, tmp_path, node_type):
    """An unset shell variable must not save a note that never ends."""
    with pytest.raises(SystemExit):
        cli.cmd_add(add_args(tmp_path, "Watch the queue", "--type", node_type, "--expires", ""))
    assert graph.all_nodes(limit=10) == []


def test_the_remote_server_keeps_a_date_and_refuses_an_unknown_field(graph, monkeypatch):
    pytest.importorskip("jwt")
    from kindex import mcp_remote

    server = mcp_remote.create_server(public_host="app.example.com", port=8767)
    # Its worker thread is the one that opens this store's database, and closes it.
    served = Store(graph.config)
    monkeypatch.setattr(mcp_server, "_store", served)
    try:
        with pytest.raises(Exception, match="add has no field 'expiry'"):
            call(server, "add", text="Freeze deploys", expiry="2099-01-31")
        assert graph.all_nodes(limit=10) == []
        assert "holds until 2099-01-31" in call(
            server, "add", text="Freeze deploys", expires="2099-01-31")
        assert only_node(graph)["extra"]["expires"] == "2099-01-31"
    finally:
        mcp_remote._WORKER.submit(served.close).result()


def staged(tmp_path, monkeypatch, text="", stdin=""):
    monkeypatch.setattr("sys.stdin", io.StringIO(stdin))
    args = SimpleNamespace(text=text, emit_context=False, adapter=None,
                           data_dir=str(tmp_path / "data"), config=None, profile=None)
    cli.cmd_compact_hook(args)
    store = Store(Config(data_dir=str(tmp_path / "data")))
    try:
        rows = [store.get_capture_candidate(row["id"])
                for row in store.list_capture_candidates(limit=50)]
    finally:
        store.close()
    return {row["node_type"]: row for row in rows}


def test_a_shortened_session_keeps_decisions_and_questions(graph, tmp_path, monkeypatch):
    found = staged(tmp_path, monkeypatch, (
        "We decided to keep the payment webhooks on the old queue until the "
        "quarterly audit closes because replays are cheap there.\n"
        "Who owns the retry limit after the audit?\n"))
    assert found["decision"]["content"] == (
        "keep the payment webhooks on the old queue until the quarterly audit "
        "closes because replays are cheap there")
    assert found["question"]["content"] == "Who owns the retry limit after the audit?"


def test_a_model_extraction_keeps_all_three(graph, tmp_path, monkeypatch):
    monkeypatch.setattr("kindex.extract.extract", lambda *a, **k: {
        "concepts": [{"title": "Webhook replay", "content": "Replays are cheap."}],
        "decisions": [{"title": "Keep the old queue", "rationale": "The audit is open"},
                      "not a decision", {"title": None, "rationale": None}],
        "questions": [{"question": "Who owns the retry limit?", "context": "It came up twice"},
                      {"question": None}],
    })
    found = staged(tmp_path, monkeypatch, "a long enough stretch of session text to extract from")
    assert {kind: row["content"] for kind, row in found.items()} == {
        "concept": "Replays are cheap.",
        "decision": "The audit is open",
        "question": "Who owns the retry limit?\n\nIt came up twice",
    }


EXTRACTED = {
    "decisions": [{"title": "Keep the old queue", "rationale": "The audit is open"}],
    "questions": [{"question": "Who owns the retry limit?"}],
}


@pytest.fixture
def stop(tmp_path, monkeypatch):
    """A Stop hook on one transcript; returns what is staged, and counts the extractions."""
    transcript = tmp_path / "session.jsonl"

    def turn(text):
        with transcript.open("a") as out:
            out.write(json.dumps({"type": "assistant", "message": {
                "role": "assistant", "content": [{"type": "text", "text": text}]}}) + "\n")

    def run():
        return staged(tmp_path, monkeypatch, stdin=json.dumps({
            "hook_event_name": "Stop", "session_id": "s", "transcript_path": str(transcript)}))

    run.extractions = []

    def extract(text, *args, **kwargs):
        run.extractions.append(text)
        return EXTRACTED

    monkeypatch.setattr("kindex.extract.extract", extract)
    run.turn = turn
    turn("We keep the old queue until the audit closes, and nobody owns the retry limit yet.")
    return run


@pytest.mark.parametrize("fails", [{"decision"}, {"question"}, {"decision", "question"}])
def test_a_note_the_store_could_not_take_is_staged_by_the_next_run(monkeypatch, capsys, stop, fails):
    real = Store.add_capture_candidate

    def flaky(self, **note):
        if note["node_type"] in fails:
            raise OSError("disk full")
        return real(self, **note)

    monkeypatch.setattr(Store, "add_capture_candidate", flaky)
    assert set(stop()) == {"decision", "question"} - fails
    assert f"{len(fails)} captured note(s) could not be stored yet" in capsys.readouterr().out
    # Still failing, with a new turn on top: nothing already found is dropped.
    monkeypatch.setitem(EXTRACTED, "concepts", [{"title": "Replay", "content": "Replays are cheap."}])
    stop.turn("Replays are cheap on the old queue, which is why it stays where it is for now.")
    assert set(stop()) == {"concept", "decision", "question"} - fails
    monkeypatch.setattr(Store, "add_capture_candidate", real)
    assert set(stop()) == {"concept", "decision", "question"}
    assert len(stop.extractions) == 2, "a note that waits must not be extracted again"
    ids = {kind: row["id"] for kind, row in stop().items()}
    assert ids == {kind: row["id"] for kind, row in stop().items()}


def test_a_cursor_that_cannot_be_saved_loses_nothing(monkeypatch, capsys, stop):
    """Nothing is staged, and the text is read again."""
    real = Store.set_meta

    def refuse(self, key, value):
        if key.startswith("compact_hook.read."):
            raise sqlite3.OperationalError("database is locked")
        return real(self, key, value)

    monkeypatch.setattr(Store, "set_meta", refuse)
    assert not stop() and "2 captured note(s) could not be stored yet" in capsys.readouterr().out
    monkeypatch.setattr(Store, "set_meta", real)
    assert set(stop()) == {"decision", "question"} and len(stop.extractions) == 2


@pytest.mark.parametrize("outcome", ["rejected", "erased"])
def test_a_reviewed_note_is_not_staged_again(tmp_path, monkeypatch, stop, outcome):
    """However the hook's own saves fail, and with another note still to retry."""
    save, stage = Store.set_meta, Store.add_capture_candidate

    def only_the_cursor(self, key, value):
        if key.startswith("compact_hook.read.") and self.get_meta(key):
            raise sqlite3.OperationalError("database is locked")
        return save(self, key, value)

    def no_questions(self, **note):
        if note["node_type"] == "question":
            raise OSError("disk full")
        return stage(self, **note)

    monkeypatch.setattr(Store, "set_meta", only_the_cursor)
    monkeypatch.setattr(Store, "add_capture_candidate", no_questions)
    decision = stop()["decision"]["id"]
    with contextlib.closing(Store(Config(data_dir=str(tmp_path / "data")))) as store:
        store.reject_capture_candidate(decision, reviewed_by="Tester", disposition_code="not_useful")
        if outcome == "erased":
            store.erase_capture_candidate(decision)
        kept = store.get_meta(next(key for (key,) in store.conn.execute(
            "SELECT key FROM meta WHERE key LIKE 'compact_hook.read.%'")))
    assert "Keep the old queue" not in kept, "what a person rejected stayed in the hook's own notes"
    monkeypatch.setattr(Store, "add_capture_candidate", stage)
    assert {kind for kind, row in stop().items() if row["status"] == "pending"} == {"question"}
    assert len(stop.extractions) == 1


@pytest.mark.parametrize("behind", ["the waiting list", "the transcript"])
@pytest.mark.parametrize("outcome", ["rejected", "erased"])
def test_a_run_that_fell_behind_stages_nothing_again(tmp_path, monkeypatch, stop, outcome, behind):
    """A Stop and a PreCompact hook at once: one reads its work, the other does
    it, and a person turns the decision down before the first goes on."""
    stage = Store.add_capture_candidate
    if behind == "the waiting list":
        monkeypatch.setattr(Store, "add_capture_candidate", Mock(side_effect=OSError("disk full")))
        assert not stop()
        monkeypatch.setattr(Store, "add_capture_candidate", stage)
    # The step before which this run is overtaken.
    step = "_stage_captured" if behind == "the waiting list" else "_captured_notes"
    real = getattr(cli, step)
    after = []

    def overtaken(*args):
        monkeypatch.setattr(cli, step, real)
        decision = stop()["decision"]["id"]
        # The other run went on to a later turn, which this one has not seen.
        monkeypatch.setitem(EXTRACTED, "concepts", [{"title": "Replay", "content": "Replays are cheap."}])
        stop.turn("Replays are cheap on the old queue, which is why it stays where it is for now.")
        assert "concept" in stop()
        with contextlib.closing(Store(Config(data_dir=str(tmp_path / "data")))) as store:
            store.reject_capture_candidate(decision, reviewed_by="Tester", disposition_code="not_useful")
            if outcome == "erased":
                store.erase_capture_candidate(decision)
            after.extend(rows(store))
        return real(*args)

    def rows(store):
        return ([row["id"] for row in store.list_capture_candidates(limit=50)],
                {name: value for name, value in json.loads(store.conn.execute(
                    "SELECT value FROM meta WHERE key LIKE 'compact_hook.read.%'").fetchone()[0]).items() if value})

    monkeypatch.setattr(cli, step, overtaken)
    stop()
    with contextlib.closing(Store(Config(data_dir=str(tmp_path / "data")))) as store:
        assert rows(store) == tuple(after), "the late run undid what the other had done"


def test_a_note_the_store_refuses_is_reported_and_not_tried_again(monkeypatch, capsys, stop):
    monkeypatch.setitem(EXTRACTED, "decisions", [{"title": "Too long", "rationale": "x" * 5000}])
    assert set(stop()) == {"question"}
    assert "1 captured note(s) were not saved; `kin doctor` says why" in capsys.readouterr().out
    assert set(stop()) == {"question"}
    assert "captured note(s)" not in capsys.readouterr().out


def test_a_note_refused_on_a_later_run_is_reported_too(monkeypatch, capsys, stop):
    """That run has no new text to read."""
    real = Store.add_capture_candidate
    monkeypatch.setitem(EXTRACTED, "decisions", [{"title": "Too long", "rationale": "x" * 5000}])
    monkeypatch.setattr(Store, "add_capture_candidate", Mock(side_effect=OSError("disk full")))
    assert not stop()
    assert "2 captured note(s) could not be stored yet" in capsys.readouterr().out
    monkeypatch.setattr(Store, "add_capture_candidate", real)
    assert set(stop()) == {"question"}
    said = capsys.readouterr().out
    assert "1 captured note(s) were not saved; `kin doctor` says why" in said and "staged 1" in said
    assert set(stop()) == {"question"} and "Kindex:" not in capsys.readouterr().out


def test_a_long_question_over_two_lines_keeps_its_text_and_links(tmp_path, monkeypatch):
    question = "Who owns the retry limit\nafter the audit, " + "given the old queue " * 40 + "?"
    other = question.replace("after the audit", "before the audit")
    monkeypatch.setattr("kindex.extract.extract", lambda *a, **k: {
        "questions": [{"question": question}],
        "connections": [{"from_title": question, "to_title": "Old queue", "type": "relates_to", "why": "same"}],
    })
    row = staged(tmp_path, monkeypatch, "a long enough stretch of session text to extract from")["question"]
    assert row["content"] == question
    assert "\n" not in row["title"] and row["title"] != cli._capture_title(other)
    assert [link["to_title"] for link in row["connections"]] == ["Old queue"]
    assert row["connections"][0]["from_title"] == row["title"]
