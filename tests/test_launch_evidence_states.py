"""Absent, readable or unknown: what a launch may conclude from each place it reads.

A hook or MCP server that nobody gave a graph or a name picks them by what it
finds. Every reader of such evidence is tried here against every state: only a
place where nothing is counts as absent, and an unknown one stops the choice.
"""
import io
import json
import os
import sqlite3
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from kindex.config import Config, GraphNotChosenError, launch_config, load_config
from kindex.locks import unnamed_agent_notice

TWO = {"profiles": {"personal": {"data_dir": "~/.kindex"}, "work": {"data_dir": "~/.kindex-work"}}}


@pytest.fixture
def home(hermetic_user_config, monkeypatch):
    (hermetic_user_config / "team/project").mkdir(parents=True)
    monkeypatch.chdir(hermetic_user_config / "team/project")
    return hermetic_user_config


@pytest.fixture
def close(monkeypatch):
    """Deny a folder, or the reading of a file: with permissions, or with the
    same errors where they don't stop the user (root)."""
    closed = []

    def deny(path):
        folder = path.is_dir()
        closed.append((path, path.stat().st_mode))
        path.chmod(0)
        if os.geteuid():
            return
        look, read, connect = os.stat, Path.read_text, sqlite3.connect

        def refuse(name):
            raise PermissionError(13, "Permission denied", str(name))

        def below(name):
            return str(name).startswith(f"{path}/")
        monkeypatch.setattr(os, "stat", lambda name, *args, **kwargs: refuse(name) if folder and not isinstance(
            name, int) and below(name) else look(name, *args, **kwargs))
        monkeypatch.setattr(Path, "read_text", lambda name, *args, **kwargs: refuse(name) if name == path or below(
            name) else read(name, *args, **kwargs))

        def open_database(name, *args, **kwargs):
            if str(path) in str(name):
                raise sqlite3.OperationalError("unable to open database file")
            return connect(name, *args, **kwargs)
        monkeypatch.setattr(sqlite3, "connect", open_database)
    yield deny
    monkeypatch.undo()
    for path, mode in closed:
        path.chmod(mode)


def graph(folder, hooks=False):
    folder.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(folder / "kindex.db") as conn:
        conn.execute("CREATE TABLE meta (key TEXT, value TEXT)")
        if hooks:
            conn.execute("INSERT INTO meta VALUES ('reinforce.queue', '')")


def configure(home, **data):
    place = home / ".config/kindex/kin.yaml"
    place.parent.mkdir(parents=True, exist_ok=True)
    place.write_text(yaml.dump(data))


# ── Config files ──────────────────────────────────────────────────────

CONFIG_FILES = {
    "user": ".config/kindex/kin.yaml",
    "user, legacy": ".config/conv/conv.yaml",
    "project": "team/project/.kin/config",
    "project, kin.yaml": "team/project/kin.yaml",
    "project, conv.yaml": "team/project/conv.yaml",
    "project, legacy .kin": "team/project/.kin",
    "ancestor": "team/.kin/config",
    "inherited": "shared/.kin/config",
    "inherited, as its .kin": "shared/.kin/config",
    "inherited twice": "shared/.kin/config",
}
NOT_SETTINGS = {"false": "false\n", "zero": "0\n", "empty list": "[]\n", "empty text": '""\n', "words": "just words\n",
                "list": "- a\n", "broken": "profile: [\n", "two documents": "a: 1\n---\nb: 2\n",
                "no such date": "a: 2027-13-45\n"}
NO_SETTINGS = {"empty": "", "comments": "# profile: work\n", "marker": "---\n", "null": "null\n"}
MISSING = ("file", "folder")
UNREACHABLE = ("dead link", "dead folder link", "link loop", "folder in its place", "closed folder", "closed file",
               "not UTF-8")


def config_file(home, reader):
    """Where the reader looks, with what leads it there."""
    project = home / "team/project"
    if reader.startswith("inherited"):
        (project / ".kin").mkdir()
        ref = "../../../shared/.kin" + ("" if reader.endswith(".kin") else "/config")
        if reader == "inherited twice":
            (home / "team/.kin").mkdir()
            (home / "team/.kin/config").write_text("inherits: [../../shared/.kin/config]\n")
            ref = "../../.kin/config"
        (project / ".kin/config").write_text(f"inherits: [{ref}]\n")
    return home / CONFIG_FILES[reader]


def spoil(place, state, close):
    """Put a config file in a state that leaves what it says unknown. Returns
    the place that the message names."""
    folder = place.parent
    if state == "dead folder link":
        folder.parent.mkdir(parents=True, exist_ok=True)
        if folder.exists():
            pytest.skip("the reader's own folder")
        folder.symlink_to(folder.parent / "a disk that is not there")
        return folder
    folder.mkdir(parents=True, exist_ok=True)
    if state == "dead link":
        place.symlink_to(folder / "gone")
    elif state == "link loop":
        place.symlink_to(place)
    elif state == "folder in its place":
        place.mkdir()
    elif state == "not UTF-8":
        place.write_bytes(b"profile: caf\xe9\n")
    elif state == "closed file":
        place.write_text("profile: work\n")
        close(place)
    elif state == "closed folder":
        if folder.name == "project":
            pytest.skip("no launch runs in a folder it may not enter")
        place.write_text("profile: work\n")
        close(folder)
    else:
        place.write_text(NOT_SETTINGS[state])
    return place


@pytest.mark.parametrize("state", [*UNREACHABLE, *NOT_SETTINGS])
@pytest.mark.parametrize("reader", CONFIG_FILES)
def test_a_config_file_in_an_unknown_state_selects_nothing(home, close, monkeypatch, reader, state):
    if reader == "project, legacy .kin" and state == "folder in its place":
        pytest.skip("an ordinary .kin folder")
    place = config_file(home, reader)
    if not reader.startswith("user"):
        configure(home, **TWO, default_profile="personal", default_graph_confirmed=True)
    place = spoil(place, state, close)
    for load in (launch_config, load_config):
        with pytest.raises(GraphNotChosenError) as refused:
            load()
        told = str(refused.value)
        assert "`kin profile which`" in told
        named = os.path.normpath(told.removeprefix("can't read ").partition(" (")[0])
        assert named in (str(place), f"{place}/config" if state == "link loop" else None)
    if reader.startswith("user"):
        # It would also say what to mask and the agent's name: only another file replaces it.
        other = home / "other.yaml"
        other.write_text(yaml.dump({**TWO, "default_profile": "work", "default_graph_confirmed": True}))
        assert launch_config(str(other)).active_profile == "work"
        return
    assert launch_config(profile="work").active_profile == "work"
    monkeypatch.setenv("KIN_PROFILE", "work")
    assert launch_config().active_profile == "work"
    monkeypatch.delenv("KIN_PROFILE")
    if state in ("dead link", "dead folder link", "folder in its place", "false", "zero", "empty list", "empty text"):
        # There is nothing in it that a command would leave out.
        assert load_config(profile="work").active_profile == "work"
        assert load_config(data_dir=str(home / "there")).data_path == home / "there"
    else:
        with pytest.raises(GraphNotChosenError):
            load_config(profile="work")


@pytest.mark.parametrize("state", [*MISSING, *NO_SETTINGS])
@pytest.mark.parametrize("reader", CONFIG_FILES)
def test_a_config_file_that_is_absent_or_says_nothing_changes_nothing(home, reader, state):
    place = config_file(home, reader)
    if not reader.startswith("user"):
        configure(home, **TWO, default_profile="personal", default_graph_confirmed=True)
    if state != "folder":
        place.parent.mkdir(parents=True, exist_ok=True)
    if state in NO_SETTINGS:
        place.write_text(NO_SETTINGS[state])
    cfg = launch_config()
    assert cfg.active_profile == (None if reader.startswith("user") else "personal")
    assert cfg.data_path == home / ".kindex"


@pytest.mark.parametrize("reader", [name for name in CONFIG_FILES if not name.startswith("user")])
def test_a_config_file_that_can_be_read_selects(home, reader):
    place = config_file(home, reader)
    configure(home, **TWO, default_profile="personal", default_graph_confirmed=True)
    place.parent.mkdir(parents=True, exist_ok=True)
    place.write_text("profile: work\n")
    assert launch_config().active_profile == "work"


@pytest.mark.parametrize("nearer", ["ancestor", "inherited"])
def test_a_nearer_choice_needs_nothing_from_a_file_it_outranks(home, close, nearer):
    configure(home, **TWO)
    (home / "team/project/.kin").mkdir()
    (home / "team/project/.kin/config").write_text("profile: work\ninherits: [../../../shared/config]\n")
    if nearer == "inherited":
        spoil(home / "shared/config", "dead link", close)
    else:
        (home / "team/.kin").symlink_to(home / "gone")
    assert launch_config().active_profile == load_config().active_profile == "work"


@pytest.mark.parametrize("reader", ["project", "inherited"])
@pytest.mark.parametrize("inherits", [
    "../../../shared/.kin/config", "", "null", "''", "' '", "false", "0", "{}", "5", "{a: b}", "[1]", "[null]", "['']",
    "[../../../shared/.kin/config, false]"])
def test_an_inherits_that_is_not_a_list_is_not_skipped(home, monkeypatch, reader, inherits):
    configure(home, **TWO, default_profile="personal", default_graph_confirmed=True)
    place = config_file(home, reader)
    place.parent.mkdir(parents=True, exist_ok=True)
    place.write_text(f"inherits: {inherits}\n")
    for load in (launch_config, load_config):
        with pytest.raises(GraphNotChosenError, match="not a list of files") as refused:
            load()
        assert str(place) in str(refused.value)
    assert launch_config(profile="work").active_profile == "work"
    monkeypatch.setenv("KIN_PROFILE", "work")
    assert launch_config().active_profile == "work"


@pytest.mark.parametrize("text", ["name: a\n", "inherits: []\n", "inherits: [../../../nowhere/.kin/config]\n"])
def test_an_inherits_that_is_missing_or_lists_nothing_there_changes_nothing(home, text):
    configure(home, **TWO, default_profile="personal", default_graph_confirmed=True)
    (home / "team/project/.kin").mkdir()
    (home / "team/project/.kin/config").write_text(text)
    assert launch_config().active_profile == "personal"


# What a falsy or misshapen value was meant to say is unknown. `profile:` with
# nothing after it has always meant none; `data_dir:` never did.
NO_CHOICE = [(key, value) for key in ("profile", "data_dir")
             for value in ("''", "' '", "false", "0", "[]", "{}", "true", "[work]")] + [("data_dir", "null")]


@pytest.mark.parametrize("key, value", NO_CHOICE)
@pytest.mark.parametrize("reader", CONFIG_FILES)
def test_a_graph_key_without_a_usable_value_is_not_a_missing_key(home, monkeypatch, reader, key, value):
    place = config_file(home, reader)
    if not reader.startswith("user"):
        configure(home, **TWO, default_profile="personal", default_graph_confirmed=True)
    place.parent.mkdir(parents=True, exist_ok=True)
    place.write_text(f"{key}: {value}\n")
    for load in (launch_config, load_config):
        with pytest.raises(GraphNotChosenError) as refused:
            load()
        assert f"can't read {place} (`{key}` " in str(refused.value)
    if reader.startswith("user"):
        with pytest.raises(GraphNotChosenError):
            launch_config(str(place))
        return
    for load in (launch_config, load_config):
        assert load(profile="work").active_profile == "work"
        assert load(data_dir=str(home / "there")).data_path == home / "there"
    monkeypatch.setenv("KIN_PROFILE", "work")
    assert launch_config().active_profile == "work"


@pytest.mark.parametrize("reader", CONFIG_FILES)
def test_a_profile_key_with_nothing_after_it_names_none(home, reader):
    place = config_file(home, reader)
    if not reader.startswith("user"):
        configure(home, **TWO, default_profile="personal", default_graph_confirmed=True)
    place.parent.mkdir(parents=True, exist_ok=True)
    place.write_text("profile:\n")
    assert launch_config().active_profile == (None if reader.startswith("user") else "personal")


@pytest.mark.parametrize("entry", [
    {"data_dir": ""}, {"data_dir": " "}, {"data_dir": None}, {"data_dir": False}, {"data_dir": "~/w", "roots": [""]},
    {"data_dir": "~/w", "roots": None}, {"data_dir": "~/w", "roots": False}, {"data_dir": "~/w", "roots": ""}, None, []],
    ids=str)
def test_a_damaged_profile_is_not_one_without_a_graph_or_a_root(home, entry):
    configure(home, profiles={"personal": {"data_dir": "~/.kindex"}, "work": entry}, default_profile="personal")
    with pytest.raises(ValueError, match="work"):
        launch_config()


@pytest.mark.parametrize("profiles", [False, 0, "", [], ["work"]], ids=str)
def test_a_damaged_profile_list_is_not_replaced_by_a_first_profile(home, monkeypatch, capsys, profiles):
    from kindex.cli import main

    configure(home, profiles=profiles)
    place = home / ".config/kindex/kin.yaml"
    before = place.read_text()
    monkeypatch.setattr("sys.argv", ["kin", "profile", "create", "new", "--data-dir", str(home / "new")])
    with pytest.raises(SystemExit) as done:
        main()
    assert done.value.code and place.read_text() == before
    assert str(place) in capsys.readouterr().err


@pytest.mark.parametrize("state", ["dead link", *NOT_SETTINGS])
def test_a_first_profile_is_not_written_over_a_damaged_config_file(home, monkeypatch, close, state):
    from kindex.cli import main

    place = spoil(home / ".config/kindex/kin.yaml", state, close)
    before = None if state == "dead link" else place.read_bytes()
    monkeypatch.setattr("sys.argv", ["kin", "profile", "create", "new", "--data-dir", str(home / "new")])
    with pytest.raises(SystemExit) as done:
        main()
    assert done.value.code
    assert not place.exists() if state == "dead link" else place.read_bytes() == before


def test_hooks_and_commands_say_it_and_a_named_graph_works(home, capsys, monkeypatch):
    """The same through `kin`, where a hook may not fail."""
    from kindex.cli import main

    def run(*args):
        monkeypatch.setattr("sys.argv", ["kin", *args])
        monkeypatch.setattr("sys.stdin", io.StringIO("{}"))
        try:
            main()
        except SystemExit as done:
            return done.code, "".join(capsys.readouterr())
        return 0, "".join(capsys.readouterr())
    configure(home, **TWO, default_profile="personal", default_graph_confirmed=True)
    place = home / "team/project/.kin/config"
    place.parent.mkdir()
    for text in ("[]\n", "profile: [\n"):
        place.write_text(text)
        code, said = run("prime", "--for", "hook")
        assert code == 0 and f"can't read {place} (" in said
        for named in (("--profile", "work"), ("--data-dir", str(home / "there"))):
            code, said = run("prime", "--for", "hook", *named)
            assert code == 0 and "degraded" not in said
        code, said = run("search", "note")
        assert code == 2 and f"can't read {place} (" in said
        code, said = run("search", "note", "--profile", "work")
        assert code == (0 if text == "[]\n" else 2), said


@pytest.mark.parametrize("reader", ["user", "project"])
def test_setup_opens_no_graph_and_goes_on_without_a_file_that_is_gone(home, monkeypatch, close, reader):
    from kindex.cli import main

    spoil(config_file(home, reader), "dead link", close)
    monkeypatch.setattr("sys.argv", ["kin", "setup-hooks"])
    main()
    assert (home / ".claude/settings.json").is_file()


def test_an_inherited_file_in_another_encoding_is_still_reported(home, tmp_path):
    from kindex.config import read_degraded_events
    from kindex.ingest import scan_kin_files
    from kindex.store import Store

    project = home / "team/project"
    (project / ".kin").mkdir()
    (project / ".kin/config").write_text("inherits: [../../base.yaml]\n")
    (home / "team/base.yaml").write_bytes(b"data_dir: caf\xe9\n")
    config = Config(data_dir=str(tmp_path / "graph"), project_dirs=[str(home / "team")])
    store = Store(config)
    scan_kin_files(config, store)
    store.close()
    assert ["is not UTF-8" in event["msg"] for event in read_degraded_events(config)] == [True]


# ── Graphs ────────────────────────────────────────────────────────────

GRAPH_STATES = {
    "dead link": "", "dead folder link": "", "file for a folder": "", "closed folder": "/kindex.db",
    "dead database link": "/kindex.db", "folder for a database": "/kindex.db", "broken": "/kindex.db",
    "emptied": "/kindex.db", "no Kindex graph": "/kindex.db", "closed database": "/kindex.db",
    "older, dead link": "/conv.db"}


def spoil_graph(folder, state, close):
    """The same for a graph's folder. Returns the place that the message names."""
    database = folder / "kindex.db"
    if state == "dead folder link":
        folder.parent.symlink_to(folder.parent.parent / "a disk that is not there")
        return folder.parent
    folder.parent.mkdir(exist_ok=True)
    if state == "dead link":
        folder.symlink_to(folder.parent / "a disk that is not there")
    elif state == "file for a folder":
        folder.write_text("")
    else:
        folder.mkdir()
    if state == "dead database link":
        database.symlink_to(folder / "gone.db")
    elif state == "older, dead link":
        (folder / "conv.db").symlink_to(folder / "gone.db")
    elif state == "folder for a database":
        database.mkdir()
    elif state == "broken":
        database.write_bytes(b"not a database, whatever it is called" * 200)
    elif state == "emptied":
        database.write_bytes(b"")
    elif state == "no Kindex graph":
        sqlite3.connect(database).execute("CREATE TABLE other (key TEXT)").connection.close()
    elif state.startswith("closed"):
        graph(folder)
        close(folder if state == "closed folder" else database)
    return Path(f"{folder}{GRAPH_STATES[state]}")


@pytest.mark.parametrize("state", GRAPH_STATES)
@pytest.mark.parametrize("reader", ["the only graph", "the default graph", "beside a saved default"])
def test_a_graph_in_an_unknown_state_selects_nothing(home, close, monkeypatch, reader, state):
    work, disk = "~/.kindex-work", home / "disk/graph"
    if reader == "the only graph":
        configure(home, profiles={"work": {"data_dir": str(disk)}})
    elif reader == "the default graph":
        configure(home, data_dir=str(disk), profiles={"work": {"data_dir": work}})
        graph(home / ".kindex-work")
    else:
        configure(home, profiles={"personal": {"data_dir": "~/.kindex"}, "work": {"data_dir": str(disk)}},
                  default_profile="personal")
        graph(home / ".kindex")
    place = spoil_graph(disk, state, close)
    with pytest.raises(GraphNotChosenError) as refused:
        launch_config()
    if reader == "the default graph" and place == disk / "kindex.db" and state in (
            "broken", "emptied", "no Kindex graph", "closed database"):
        # It is there, which is one graph too many already.
        assert "there is more than one graph" in str(refused.value)
    else:
        assert f"can't read {place} (" in str(refused.value)
    assert "default_profile NAME" in str(refused.value)
    assert launch_config(profile="work").active_profile == "work"
    monkeypatch.setenv("KIN_PROFILE", "work")
    assert launch_config().active_profile == "work"
    monkeypatch.delenv("KIN_PROFILE")
    data = yaml.safe_load((home / ".config/kindex/kin.yaml").read_text())
    configure(home, **{**data, "default_graph_confirmed": True})
    assert launch_config().active_profile == data.get("default_profile")


@pytest.mark.parametrize("reader", ["the only graph", "the default graph", "beside a saved default"])
def test_a_graph_that_is_a_link_loop_selects_nothing(home, reader):
    loop = home / "loop"
    loop.symlink_to(loop)
    profiles = {"personal": {"data_dir": "~/.kindex"}, "work": {"data_dir": str(loop)}}
    if reader == "the only graph":
        configure(home, profiles={"work": profiles["work"]})
    elif reader == "the default graph":
        configure(home, data_dir=str(loop), profiles={"personal": profiles["personal"]})
        graph(home / ".kindex")
        assert launch_config(profile="personal").active_profile == "personal"
    else:
        configure(home, profiles=profiles, default_profile="personal")
        assert launch_config(profile="personal").active_profile == "personal"
    with pytest.raises(GraphNotChosenError) as refused:
        launch_config()
    assert f"can't read {loop}" in str(refused.value)


def test_graphs_that_are_absent_or_can_be_read(home):
    configure(home, profiles=TWO["profiles"])
    assert launch_config().active_profile is None  # no graph anywhere yet
    configure(home, profiles={"work": TWO["profiles"]["work"]})
    graph(home / ".kindex-work")
    assert launch_config().active_profile == "work"
    configure(home, **TWO, default_profile="personal")
    graph(home / ".kindex")
    assert launch_config().active_profile == "personal"
    graph(home / ".kindex-other", hooks=True)
    configure(home, default_profile="personal",
              profiles={**TWO["profiles"], "other": {"data_dir": "~/.kindex-other"}})
    with pytest.raises(GraphNotChosenError, match="hooks used the graph of profile other before"):
        launch_config()


@pytest.mark.parametrize("state", ["dead link", "folder in its place", "dead folder link"])
def test_a_hook_log_in_an_unknown_state_is_not_no_log(home, close, state):
    configure(home, **TWO, default_profile="personal")
    for name in (".kindex", ".kindex-work"):
        graph(home / name)
    place = spoil(home / ".kindex-work/logs/dream.log", state, close)
    with pytest.raises(GraphNotChosenError) as refused:
        launch_config()
    assert f"can't read {place} (" in str(refused.value)


# ── Roots ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize("default", [None, "personal"])
@pytest.mark.parametrize("state", ["dead link", "dead folder link", "link loop", "closed folder"])
def test_a_root_in_an_unknown_state_is_not_elsewhere(home, close, state, default):
    profiles = {"personal": {"data_dir": "~/.kindex"}, "work": {"data_dir": "~/.kindex-work", "roots": ["~/disk/src"]}}
    configure(home, profiles=profiles, default_profile=default)
    assert launch_config().active_profile == default  # a root where nothing is
    place = spoil(home / "disk/src", state, close)
    with pytest.raises(GraphNotChosenError) as refused:
        launch_config()
    assert f"can't read {place} (" in str(refused.value) and "default_profile NAME" in str(refused.value)
    assert launch_config(profile="personal").active_profile == "personal"
    data = {"profiles": {**profiles, "personal": {"data_dir": "~/.kindex", "roots": ["~/team"]}}}
    other = home / "roots.yaml"
    other.write_text(yaml.dump(data))
    assert launch_config(str(other)).active_profile == "personal"  # its own root matches
    other.write_text(yaml.dump({"profiles": profiles, "default_graph_confirmed": True}))
    assert launch_config(str(other)).active_profile is None


# ── A repository and its own graph ────────────────────────────────────


@pytest.fixture
def repository(home):
    project = home / "team/project"
    subprocess.run(["git", "init", "-q", str(project)], check=True)
    return project


@pytest.mark.parametrize("folder", [".kin/local", ".kin/local/kindex"])
def test_a_repository_graph_in_an_unknown_state_is_not_passed_over(repository, folder):
    place = repository / folder / "kindex.db"
    place.parent.mkdir(parents=True)
    assert launch_config().data_path == Path.home() / ".kindex"
    place.symlink_to(repository / "gone.db")
    for load in (launch_config, load_config):
        with pytest.raises(GraphNotChosenError) as refused:
            load()
        assert f"can't read {place} (" in str(refused.value)
    assert load_config(data_dir="/there").data_dir == "/there"


@pytest.mark.parametrize("git", ["missing", "refuses", "slow"])
@pytest.mark.parametrize("evidence", ["its graph", "its graph, from its top", "its kin.yaml", "nothing"])
def test_a_repository_that_git_cannot_read(repository, monkeypatch, git, evidence):
    configure(Path.home(), **TWO, default_graph_confirmed=True)
    (repository / "src").mkdir()
    monkeypatch.chdir(repository / "src")
    expected = Path.home() / ".kindex"
    if evidence.startswith("its graph"):
        if evidence.endswith("top"):
            monkeypatch.chdir(repository)
        graph(repository / ".kin/local")
        expected = repository / ".kin/local/kindex"
    elif evidence == "its kin.yaml":
        (repository / "kin.yaml").write_text("profile: work\n")
        expected = Path.home() / ".kindex-work"
    assert launch_config().data_path == expected
    run = subprocess.run

    def silent(command, *args, **kwargs):
        if command[0] != "git":
            return run(command, *args, **kwargs)
        if git == "missing":
            raise FileNotFoundError(2, "No such file or directory", "git")
        if git == "slow":
            raise subprocess.TimeoutExpired(command, 3)
        return subprocess.CompletedProcess(command, 128, "", "fatal: detected dubious ownership")
    monkeypatch.setattr(subprocess, "run", silent)
    if evidence == "nothing":
        assert launch_config().data_path == expected
        return
    with pytest.raises(GraphNotChosenError, match="git can't read the repository in") as refused:
        launch_config()
    assert str(repository) in str(refused.value)
    assert launch_config(profile="work").active_profile == "work"


# ── Locks ─────────────────────────────────────────────────────────────

OPEN = "2999-01-01T00:00:00"


def notice_for(tmp_path, extra, **config):
    conn = sqlite3.connect(tmp_path / "graph.db")
    conn.row_factory = sqlite3.Row
    conn.execute("CREATE TABLE IF NOT EXISTS nodes (status TEXT, extra TEXT)")
    conn.execute("DELETE FROM nodes")
    conn.execute("INSERT INTO nodes VALUES ('active', ?)", (extra if extra is None or isinstance(
        extra, (str, bytes)) else json.dumps(extra),))
    try:
        return unnamed_agent_notice(SimpleNamespace(conn=conn, db_path="/graph/kindex.db"), Config(**config))
    finally:
        conn.close()


@pytest.mark.parametrize("extra", [
    '{"lock": {"agent": "agent-1"', '{"tags": ["a"', b'{"lock": "\xff"}', '["lock"]',
    {"lock": None}, {"lock": "agent-1"}, {"lock": ["agent-1"]}, {"lock": False}, {"lock": {}},
    {"lock": {"expires_at": OPEN}}, {"lock": {"agent": None, "expires_at": OPEN}},
    {"lock": {"agent": " ", "expires_at": OPEN}}, {"lock": {"agent": ["agent-1"], "expires_at": OPEN}},
    {"lock": {"agent": "agent-1", "expires_at": OPEN, "expires_at_epoch": "soon"}},
    {"lock": {"agent": "agent-1", "expires_at": OPEN, "expires_at_epoch": None}},
    '{"lock": ' + "[" * 100_000], ids=lambda extra: str(extra)[:40])
def test_a_damaged_lock_may_be_this_agents(tmp_path, extra):
    notice = notice_for(tmp_path, extra)
    assert notice.startswith("can't read every lock in /graph/kindex.db (") and "agent_id NAME" in notice
    assert "\n" not in notice
    assert notice_for(tmp_path, extra, agent_id="agent-1") is None


@pytest.mark.parametrize("expires_at", ["2000-01-01T00:00:00", OPEN, None, 0, "soon"], ids=str)
@pytest.mark.parametrize("deadline", [
    None, True, False, "", "soon", "946684800", [], {}, [1], float("nan"), float("inf"), float("-inf")], ids=repr)
def test_a_deadline_that_is_no_number_is_not_one_that_passed(tmp_path, deadline, expires_at):
    notice = notice_for(tmp_path, {"lock": {"agent": "agent-1", "expires_at": expires_at, "expires_at_epoch": deadline}})
    assert notice.startswith("can't read every lock in") and "a lock without a deadline" in notice


@pytest.mark.parametrize("expires_at", ["", 0, False, None, [], {}, True, ["2000-01-01"]], ids=repr)
def test_an_earlier_lock_with_a_damaged_timestamp_still_names_its_holder(tmp_path, expires_at):
    assert "held by agent-1" in notice_for(tmp_path, {"lock": {"agent": "agent-1", "expires_at": expires_at}})


@pytest.mark.parametrize("deadline", [0, 1, 946684800.5, 32472144000, 10**400])
def test_a_deadline_that_is_a_number_is_a_later_release(tmp_path, deadline):
    lock = {"agent": "agent-1", "expires_at": OPEN, "expires_at_epoch": deadline}
    assert notice_for(tmp_path, {"lock": lock}) is None


def test_locks_in_text_that_is_not_utf8_are_not_none():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("CREATE TABLE nodes AS SELECT 'active' AS status, CAST(? AS TEXT) AS extra", (b'{"lock": "\xff"}',))
    notice = unnamed_agent_notice(SimpleNamespace(conn=conn, db_path="/graph/kindex.db"), Config())
    assert notice.startswith("can't read every lock in")


@pytest.mark.parametrize("lock", [
    {"agent": "agent-1", "expires_at": OPEN}, {"agent": "agent-1"}, {"agent": "agent-1", "expires_at": "soon"},
    {"agent": "agent-1", "expires_at": 5}])
def test_an_open_lock_of_an_earlier_release_names_its_holder(tmp_path, lock):
    assert "held by agent-1" in notice_for(tmp_path, {"lock": lock})


@pytest.mark.parametrize("extra", [
    None, "", {}, [], {"tags": ['a "lock" in words']}, '{"score": NaN}',
    {"lock": {"agent": "agent-1", "expires_at": "2000-01-01T00:00:00"}}, {"lock": {"expires_at": "2000-01-01T00:00:00"}},
    {"lock": {"agent": "agent-1", "expires_at": OPEN, "expires_at_epoch": 32472144000.0}}], ids=str)
def test_no_lock_an_expired_one_and_a_later_one_say_nothing(tmp_path, extra):
    assert notice_for(tmp_path, extra) is None
