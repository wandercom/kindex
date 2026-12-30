"""A task that another tool plans is kept here as a labelled copy, to read and nothing more."""

from __future__ import annotations

import io
import json

import pytest

from kindex import tasks
from kindex.config import Config
from kindex.store import Store
from kindex.task_service import execute


@pytest.fixture
def store(tmp_path):
    graph = Store(Config(data_dir=str(tmp_path / "data")))
    yield graph
    graph.close()


def message(**changes):
    return dict(dict(schema="planned-task/1", source="planner", id="t1", version=4,
                     as_of="2030-01-01T10:00:00Z", repo="shop", title="Show the fee",
                     state="in_progress", held_by="w1"), **changes)


def test_a_copy_can_be_read_and_never_decided_from(store):
    node = tasks.keep_copy(store, message())
    before = tasks.get_task(store, node["id"])
    for act in (
        lambda: tasks.claim_task(store, node["id"], "w2", force=True),
        lambda: tasks.release_task_claim(store, node["id"], agent="w1", force=True),
        lambda: tasks.complete_task(store, node["id"], actor="w1", force=True),
        lambda: tasks.cancel_task(store, node["id"], force=True),
        lambda: tasks.update_task(store, node["id"], priority=1),
    ):
        with pytest.raises(tasks.TaskCopyError, match="ask planner"):
            act()
    assert tasks.get_task(store, node["id"]) == before
    for shown in (tasks.format_task(before), tasks.format_task_list([before])):
        assert "planner" in shown and "2030-01-01T10:00:00+00:00" in shown and "w1" in shown


def test_the_highest_version_wins_whichever_arrives_last(store):
    """The planner's clock can stand still or step back between two changes."""
    node = tasks.keep_copy(store, message())
    for clock in ("2030-01-01T10:00:00Z", "2030-01-01T09:00:00Z"):
        version = tasks.get_task(store, node["id"])["extra"]["copy_of"]["version"] + 1
        kept = tasks.keep_copy(store, message(version=version, as_of=clock, held_by=None))
        assert kept["extra"]["copy_of"]["version"] == version
    done = tasks.keep_copy(store, message(version=10, state="done", held_by=None))
    saved = tasks.get_task(store, node["id"])
    assert (done["id"], saved["extra"]["task_status"]) == (node["id"], "done")
    for late in (message(version=10, state="open"), message(version=10, state="done", held_by=None),
                 message(version=9, as_of="2031-01-01T10:00:00Z")):
        tasks.keep_copy(store, late)
        assert tasks.get_task(store, node["id"]) == saved
    # The same version read again later says only that it still holds.
    again = tasks.keep_copy(store, message(version=10, as_of="2030-01-01T12:00:00+01:00",
                                           state="done", held_by=None))
    assert again["extra"]["copy_of"]["as_of"] == "2030-01-01T12:00:00+01:00"
    assert len(tasks.list_tasks(store, status="all")) == 1


def test_each_project_keeps_its_own_copy(store, tmp_path):
    one, two = str(tmp_path / "one"), str(tmp_path / "two")
    first = tasks.keep_copy(store, message(), project_path=one)
    assert tasks.keep_copy(store, message(version=5), project_path=two)["id"] != first["id"]
    assert tasks.get_task(store, first["id"]) == first


def test_another_planners_task_of_the_same_name_is_another_copy(store):
    assert (tasks.keep_copy(store, message())["id"]
            != tasks.keep_copy(store, message(source="other"))["id"])


@pytest.mark.parametrize("changes", [
    {"schema": "planned-task/2"}, {"priority": 1}, {"as_of": "2030-01-01T10:00:00"},
    {"state": "mine"}, {"title": " "}, {"held_by": 7}, {"version": "4"},
    {"id": "sk-ant-" + "a1B2" * 12},
])
def test_a_message_it_does_not_know_is_refused_whole(store, changes):
    with pytest.raises(ValueError):
        tasks.keep_copy(store, message(**changes))
    assert tasks.list_tasks(store, status="all") == []


def test_the_task_service_answers_with_the_label(store, tmp_path):
    project = str(tmp_path)
    node = tasks.keep_copy(store, message(), project_path=project)
    scope = {"project_path": project, "session_id": "s1", "agent": "claude"}
    shown = execute(store, "get", {"id": node["id"]}, scope)
    assert shown["task"]["copy_of"]["source"] == "planner"
    refused = execute(store, "claim", {"id": node["id"], "operation_id": "o1"}, scope)
    assert refused["error"]["code"] == "task_copy"


def test_the_command_takes_a_planners_whole_answer(tmp_path, monkeypatch, capsys):
    from kindex.cli import main
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(
        {"ok": True, "copies": [message(), message(id="t2", held_by=None, state="open")]})))
    monkeypatch.setattr("sys.argv", ["kin", "task", "copy", "--data-dir", str(tmp_path / "data")])
    main()
    assert capsys.readouterr().out.count("Copy of planner") == 2


def test_the_mcp_tool_keeps_the_same_copy(store, monkeypatch):
    from kindex import mcp_server
    monkeypatch.setattr(mcp_server, "_get_store", lambda: (store, store.config))
    kept = mcp_server.task_copy([message()])
    assert kept["tasks"][0]["copy_of"]["version"] == 4
    assert mcp_server.task_copy([message(state="mine")])["error"]["code"] == "invalid_argument"
    assert mcp_server.task_get(tasks.create_task(store, "Our own"))["task"].keys().isdisjoint({"copy_of"})


def test_a_copy_is_not_outstanding_work_here(store):
    from kindex.sim import build_sim_grounding
    tasks.create_task(store, "Our own task")
    tasks.keep_copy(store, message(state="open"))
    known = build_sim_grounding(store, "what is left to do", store.config)
    assert "[outstanding task] Our own task" in known
    assert "[outstanding task] Show the fee" not in known
