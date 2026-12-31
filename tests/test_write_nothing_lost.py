"""What an agent or a session hands Kindex is kept, or refused out loud."""
from __future__ import annotations

import asyncio
import io
from types import SimpleNamespace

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


def staged(tmp_path, monkeypatch, text):
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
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
