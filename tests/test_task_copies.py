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
    return dict(dict(schema="planned-task/1", source="planner", id="t1", version="4",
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
        assert "planner" in shown and "2030-01-01T10:00:00Z" in shown and "w1" in shown


def test_the_latest_word_wins_whichever_arrives_last(store):
    node = tasks.keep_copy(store, message())
    newer = tasks.keep_copy(store, message(
        version="5", as_of="2030-01-01T12:00:00+01:00", state="done", held_by=None))
    assert newer["id"] == node["id"]
    assert newer["extra"]["task_status"] == "done"
    for late in (message(), message(version="5", as_of="2030-01-01T11:00:00Z", state="open")):
        assert tasks.keep_copy(store, late) == tasks.get_task(store, node["id"])
    assert tasks.get_task(store, node["id"])["extra"]["copy_of"]["version"] == "5"
    assert len(tasks.list_tasks(store, status="all")) == 1


def test_another_planners_task_of_the_same_name_is_another_copy(store):
    assert (tasks.keep_copy(store, message())["id"]
            != tasks.keep_copy(store, message(source="other"))["id"])


@pytest.mark.parametrize("changes", [
    {"schema": "planned-task/2"}, {"priority": 1}, {"as_of": "2030-01-01T10:00:00"},
    {"state": "mine"}, {"title": " "}, {"held_by": 7},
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
