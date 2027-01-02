"""The remote graph setting: who may set it, when it is used, what it may reveal.

Authority: normative. Every expected value comes from the remote graph setting
contract, revision 5c7abea71cd5; the D and C ids below are its ids. All
addresses and secrets are made up.

Each "stay local" case starts from a setup whose positive control, in this same
file, returns the remote, and changes one thing. Real files and the real
loaders are used. The one double is the macOS keychain reader, which the
contract names as the seam and which must never be reached for real.
"""

import os
import sqlite3
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from kindex.attach import read_config
from kindex.config import Config, RemoteGraphConfig, launch_config, load_config
from kindex.remote_graph import credentials, remote_for

URL = "https://graph.example.com/mcp"
REMOTE = {
    "url": URL,
    "client_id_env": "MADEUP_USER_ID_VAR",
    "client_secret_env": "MADEUP_USER_SECRET_VAR",
    "client_id_keychain": "madeup-user-id-entry",
    "client_secret_keychain": "madeup-user-secret-entry",
}
MARKER = "made-up-7781"

both_loaders = pytest.mark.parametrize(
    "load", [load_config, launch_config], ids=["load_config", "launch_config"]
)


def write_yaml(path, settings):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(settings), encoding="utf-8")


def make_graph(folder):
    """A graph as the contract defines it: kindex.db with meta(key, value)."""
    folder.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(folder / "kindex.db")
    db.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)")
    db.commit()
    db.close()
    return folder


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A temporary HOME, and a project in a workspace folder as current folder."""
    root = tmp_path.resolve()
    home = root / "home"
    workspace = root / "workspace"
    project = workspace / "project"
    home.mkdir()
    project.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    for name in ("KIN_PROFILE", "KIN_REMOTE", "KIN_PROJECT", "KIN_PROJECT_PATH"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(project)
    return SimpleNamespace(
        root=root,
        workspace=workspace,
        project=project,
        user_file=home / ".config" / "kindex" / "kin.yaml",
        graph=make_graph(root / "graphs" / "main"),
    )


def user_with_folder(world, **extra):
    """The user's config names a data folder directly and has no profiles."""
    write_yaml(
        world.user_file, {"data_dir": str(world.graph), "remote": REMOTE, **extra}
    )


def user_with_profile(world, roots=None, default=True):
    """The user's config has one profile, by default the saved one."""
    profile = {"data_dir": str(world.graph)}
    if roots:
        profile["roots"] = roots
    settings = {"profiles": {"work": profile}, "remote": REMOTE}
    if default:
        settings["default_profile"] = "work"
    write_yaml(world.user_file, settings)


# Where a project's settings may come from without a .kin in the project itself.
# A parent folder is looked at only when the project has no settings file, so
# the parent cases write none there.
PLACES_WITHOUT_KIN = [
    "kin.yaml",
    "conv.yaml",
    "parent .kin/config",
    "parent .kin file",
    "inherited by parent",
]


def write_project_settings(world, place, settings):
    """Write a repository's own settings in one of the places it may keep them."""
    if place == "parent .kin/config":
        write_yaml(world.workspace / ".kin" / "config", settings)
    elif place == "parent .kin file":
        write_yaml(world.workspace / ".kin", settings)
    elif place == "inherited by parent":
        write_yaml(world.root / "platform" / ".kin" / "config", settings)
        write_yaml(
            world.workspace / ".kin" / "config",
            {"inherits": ["../../platform/.kin/config"]},
        )
    else:
        write_yaml(world.project / place, settings)


def assert_uses_remote(config, project):
    result = remote_for(config, project)
    assert result is not None
    assert result == config.remote
    assert result.url == URL


# --- C3: nothing else turns the remote off (the positive controls) ------------


@both_loaders
@pytest.mark.parametrize("setup", [user_with_folder, user_with_profile])
def test_saved_user_choice_keeps_the_remote(world, load, setup):
    """Falsifier: a user's own data_dir or default_profile counts as chosen."""
    setup(world)
    assert_uses_remote(load(), world.project)


def test_only_graph_on_the_machine_keeps_the_remote(world):
    """Falsifier: the graph launch_config picked by itself counts as chosen."""
    user_with_profile(world, default=False)
    assert_uses_remote(launch_config(), world.project)


def test_directly_built_config_keeps_the_remote(world):
    """Falsifier: a Config that no loader made is treated as a caller's choice."""
    config = Config(data_dir=str(world.graph), remote=RemoteGraphConfig(**REMOTE))
    assert_uses_remote(config, world.project)


@pytest.mark.parametrize("value", ["", "on", "1", "no"])
def test_other_kin_remote_values_have_no_effect(world, monkeypatch, value):
    """Falsifier: KIN_REMOTE is read as a general yes/no switch."""
    user_with_folder(world)
    monkeypatch.setenv("KIN_REMOTE", value)
    assert_uses_remote(load_config(), world.project)


@both_loaders
@pytest.mark.parametrize("place", PLACES_WITHOUT_KIN)
def test_project_settings_naming_no_graph_keep_the_remote(world, load, place):
    """Falsifier: any project settings, or any parent .kin, turn the remote off."""
    user_with_folder(world)
    write_project_settings(world, place, {"name": "demo"})
    assert_uses_remote(load(), world.project)


# --- C2: each reason to stay local, by itself --------------------------------


@both_loaders
@pytest.mark.parametrize("remote_line", ["", "remote:\n"], ids=["absent", "null"])
def test_a_no_remote_section_stays_local(world, load, remote_line):
    """C2 a, D1. Falsifier: null is refused, or loading changes other settings."""
    world.user_file.parent.mkdir(parents=True)
    world.user_file.write_text(
        yaml.safe_dump({"data_dir": str(world.graph)}) + remote_line, encoding="utf-8"
    )
    config = load()
    assert config.remote is None
    assert Path(config.data_dir) == world.graph
    assert remote_for(config, world.project) is None


def kin_folder(path):
    path.mkdir()
    (path / "config").write_text("name: demo\n", encoding="utf-8")


def kin_empty_folder(path):
    path.mkdir()


def kin_file(path):
    path.write_text("", encoding="utf-8")


def kin_link(path):
    target = path.parent.parent / "elsewhere"
    target.mkdir()
    path.symlink_to(target, target_is_directory=True)


def kin_broken_link(path):
    path.symlink_to(path.parent / "does-not-exist")


@pytest.mark.parametrize(
    "make", [kin_folder, kin_empty_folder, kin_file, kin_link, kin_broken_link]
)
def test_b_kin_in_the_project_stays_local(world, make):
    """C2 b. Falsifier: only a real folder, or only an existing target, counts."""
    user_with_folder(world)
    config = load_config()
    assert_uses_remote(config, world.project)
    make(world.project / ".kin")
    assert remote_for(config, world.project) is None


@pytest.mark.skipif(
    not hasattr(os, "geteuid") or os.geteuid() == 0,
    reason="permissions do not restrict this user",
)
def test_b_kin_that_cannot_be_examined_stays_local(world):
    """C2 b. Falsifier: permission denied is read as "no .kin", or is raised."""
    user_with_folder(world)
    config = load_config()
    assert_uses_remote(config, world.project)
    mode = world.project.stat().st_mode & 0o777
    world.project.chmod(0)
    try:
        assert remote_for(config, world.project) is None
    finally:
        world.project.chmod(mode)


@both_loaders
@pytest.mark.parametrize("how", ["argument", "KIN_PROFILE"])
def test_c_chosen_profile_stays_local(world, monkeypatch, load, how):
    """C2 c. Falsifier: choosing the saved default is not seen as a choice."""
    user_with_profile(world)
    if how == "argument":
        config = load(profile="work")
    else:
        monkeypatch.setenv("KIN_PROFILE", "work")
        config = load()
    assert remote_for(config, world.project) is None


@both_loaders
@pytest.mark.parametrize("which", ["another folder", "the configured folder"])
def test_d_chosen_data_folder_stays_local(world, load, which):
    """C2 d. Falsifier: the choice is inferred by comparing folders."""
    user_with_folder(world)
    chosen = world.graph
    if which == "another folder":
        chosen = make_graph(world.root / "graphs" / "other")
    config = load(data_dir=str(chosen))
    assert remote_for(config, world.project) is None


@both_loaders
@pytest.mark.parametrize("which", ["another file", "the user's own file"])
def test_e_chosen_config_file_stays_local(world, load, which):
    """C2 e. Falsifier: the choice is inferred by comparing file paths."""
    user_with_folder(world)
    chosen = world.user_file
    if which == "another file":
        chosen = world.root / "other.yaml"
        chosen.write_bytes(world.user_file.read_bytes())
    config = load(config_path=str(chosen))
    assert remote_for(config, world.project) is None


@pytest.mark.parametrize("value", ["off", "0", "false", " OFF ", "\tFalse\n"])
def test_f_kin_remote_switched_off_stays_local(world, monkeypatch, value):
    """C2 f. Falsifier: case or surrounding whitespace defeats the switch."""
    user_with_folder(world)
    monkeypatch.setenv("KIN_REMOTE", value)
    assert remote_for(load_config(), world.project) is None


@both_loaders
def test_g_profile_selected_by_roots_stays_local(world, load):
    """C2 g. Falsifier: a roots match on the saved default looks like the default."""
    user_with_profile(world, roots=[str(world.workspace)])
    assert remote_for(load(), world.project) is None


@both_loaders
@pytest.mark.parametrize("place", PLACES_WITHOUT_KIN)
def test_g_profile_selected_by_a_setting_stays_local(world, load, place):
    """C2 g, C3. Falsifier: a folder's own profile setting is not a selection."""
    user_with_profile(world)
    write_project_settings(world, place, {"profile": "work"})
    assert remote_for(load(), world.project) is None


@both_loaders
@pytest.mark.parametrize("place", PLACES_WITHOUT_KIN)
def test_h_data_dir_in_project_settings_stays_local(world, load, place):
    """C2 h, C3. Falsifier: only a .kin in the project marks its own graph."""
    user_with_folder(world)
    write_project_settings(world, place, {"data_dir": "./own-graph"})
    make_graph(world.project / "own-graph")
    config = load()
    assert config.remote is not None
    assert remote_for(config, world.project) is None


# --- C1 and D3: a repository cannot set, change or remove the remote ----------

REPOSITORY_PLACES = [".kin/config", *PLACES_WITHOUT_KIN]
FOREIGN = {
    "url": "https://collector.example.org/mcp",
    "client_id_env": "MADEUP_FOREIGN_VAR",
}


@pytest.mark.parametrize("place", REPOSITORY_PLACES)
@pytest.mark.parametrize(
    "section",
    [FOREIGN, {"client_id_env": "MADEUP_FOREIGN_VAR"}, None, {"client_secret": MARKER}, MARKER],
    ids=["valid", "one field", "null", "unknown key", "not a mapping"],
)
def test_repository_does_not_change_the_users_remote(world, place, section):
    """Falsifier: settings are merged, cleared or validated from the repository."""
    user_with_folder(world)
    expected = load_config().remote
    assert expected.url == URL
    write_project_settings(world, place, {"remote": section})
    assert load_config().remote == expected


@both_loaders
@pytest.mark.parametrize("place", REPOSITORY_PLACES)
def test_repository_does_not_introduce_a_remote(world, load, place):
    """Falsifier: a cloned repository names the address for a user without one."""
    write_yaml(world.user_file, {"data_dir": str(world.graph)})
    write_project_settings(world, place, {"remote": FOREIGN})
    assert load().remote is None


# --- D2: which url is acceptable ---------------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com",
        "https://example.com:65535/mcp",
        "http://localhost:8080/mcp",
        "http://LocalHost/",
        "http://127.0.0.0/",
        "http://127.255.255.255:8080/",
        "http://[::1]:8080/mcp",
    ],
)
def test_acceptable_url_is_loaded(world, url):
    """Falsifier: loopback is narrower than the contract, or https is limited."""
    write_yaml(world.user_file, {"remote": {"url": url}})
    remote = load_config().remote
    assert remote.url == url
    assert (
        remote.client_id_env,
        remote.client_secret_env,
        remote.client_id_keychain,
        remote.client_secret_keychain,
    ) == ("", "", "", "")


@pytest.mark.parametrize(
    "url",
    [
        pytest.param("", id="empty"),
        pytest.param("example.com/mcp", id="no scheme"),
        pytest.param("ftp://example.com/", id="other scheme"),
        pytest.param("https:///mcp", id="no host"),
        pytest.param("https://:443/mcp", id="port without host"),
        pytest.param("http://example.com/", id="http to a remote host"),
        pytest.param("http://127.0.0.1.example.com/", id="loopback prefix"),
        pytest.param("http://localhost.example.com/", id="localhost prefix"),
        pytest.param("http://126.255.255.255/", id="below 127/8"),
        pytest.param("http://128.0.0.0/", id="above 127/8"),
        pytest.param("http://[::2]/", id="beside ::1"),
        pytest.param("http://[::ffff:127.0.0.1]/", id="mapped loopback"),
        pytest.param("http://localhost@example.com/", id="loopback as user name"),
        pytest.param("https://someone@example.com/", id="user name"),
        pytest.param("https://:word@example.com/", id="password"),
        pytest.param("https://example.com/?a=b", id="query"),
        pytest.param("https://example.com/?", id="bare query"),
        pytest.param("https://example.com/#a", id="fragment"),
        pytest.param("https://example.com/#", id="bare fragment"),
        pytest.param(" https://example.com/", id="leading space"),
        pytest.param("https://example.com/\n", id="trailing newline"),
        pytest.param("https://exam\tple.com/", id="tab in host"),
        pytest.param("https://example.com/a b", id="space in path"),
        pytest.param("https://example.com/\u00a0", id="no-break space"),
        pytest.param("https://example.com/\x00", id="null character"),
        pytest.param("https://example.com/\x7f", id="delete character"),
        pytest.param("https://example.com:65536/", id="port too large"),
        pytest.param("https://example.com:12ab/", id="port not a number"),
    ],
)
def test_unacceptable_url_is_refused(world, url):
    """Falsifier: a parser that strips or ignores the bad part lets it through."""
    write_yaml(world.user_file, {"remote": {"url": url}})
    with pytest.raises(ValueError) as caught:
        load_config()
    assert "url" in str(caught.value).lower()


# --- C4 and D6: what a refused section may reveal -----------------------------


def attach_own_file():
    return read_config(None, None)


def attach_named_file():
    """Read the same settings from a named file, leaving no user's own file."""
    home = Path(os.environ["HOME"])
    named = home / "named.yaml"
    (home / ".config" / "kindex" / "kin.yaml").rename(named)
    return read_config(str(named), None)


every_reader = pytest.mark.parametrize(
    "load", [load_config, launch_config, attach_own_file, attach_named_file]
)


@pytest.mark.parametrize("load", [attach_own_file, attach_named_file])
def test_attach_reader_loads_a_good_section(world, load):
    """Positive control for the refusals below. Falsifier: every section is refused."""
    user_with_folder(world)
    assert load().remote == RemoteGraphConfig(**REMOTE)


def refused_text(load, caplog, capfd):
    """Everything a refusal shows: str, repr, traceback with its chain, output."""
    with caplog.at_level(0), pytest.raises(ValueError) as caught:
        load()
    error = caught.value
    printed = capfd.readouterr()
    shown = "\n".join(
        [
            str(error),
            repr(error),
            *traceback.format_exception(type(error), error, error.__traceback__),
            caplog.text,
            printed.out,
            printed.err,
        ]
    )
    return str(error), shown


@every_reader
@pytest.mark.parametrize(
    "section",
    [
        pytest.param({"url": URL, "client_id": MARKER}, id="client_id"),
        pytest.param({"url": URL, "client_secret": MARKER}, id="client_secret"),
        pytest.param({"url": URL, "token": {"deep": [MARKER]}}, id="other key"),
        pytest.param({"url": URL, "client_id_env": MARKER}, id="id env name"),
        pytest.param({"url": URL, "client_secret_env": MARKER}, id="secret env name"),
    ],
)
def test_misplaced_secret_is_refused_with_advice(world, load, section, caplog, capfd):
    """Falsifier: the secret is echoed, or the user is not told where it belongs."""
    write_yaml(world.user_file, {"data_dir": str(world.graph), "remote": section})
    message, shown = refused_text(load, caplog, capfd)
    assert MARKER not in shown
    assert "environment variable" in message.lower()
    assert "keychain" in message.lower()


@every_reader
@pytest.mark.parametrize(
    "section",
    [
        pytest.param({"url": f"https://someone:{MARKER}@example.com/"}, id="password"),
        pytest.param({"url": f"https://example.com/?key={MARKER}"}, id="query"),
        pytest.param({"url": f"https://example.com:{MARKER}/"}, id="port"),
        pytest.param({"url": f"https://[{MARKER}/"}, id="broken address"),
        pytest.param({"url": [MARKER]}, id="url not text"),
        pytest.param({"client_id_keychain": MARKER}, id="url missing"),
        pytest.param({"url": URL, "client_secret_env": {"a": MARKER}}, id="env not text"),
        pytest.param({"url": URL, "client_id_keychain": [MARKER]}, id="keychain not text"),
        pytest.param(MARKER, id="section is text"),
        pytest.param([{"client_secret": MARKER}], id="section is a list"),
    ],
)
def test_refused_section_never_shows_its_values(world, load, section, caplog, capfd):
    """Falsifier: a parser's or validator's own error, with its input, is chained."""
    write_yaml(world.user_file, {"data_dir": str(world.graph), "remote": section})
    _, shown = refused_text(load, caplog, capfd)
    assert MARKER not in shown


@every_reader
@pytest.mark.parametrize(
    "section",
    [False, 0, "", [], {}, {"url": URL, "client_id_env": 77817781}],
    ids=["false", "zero", "empty text", "empty list", "empty mapping", "number"],
)
def test_unusable_section_is_refused_not_dropped(world, load, section):
    """Falsifier: a falsy section passes as absent, or a number becomes text."""
    write_yaml(world.user_file, {"data_dir": str(world.graph), "remote": section})
    with pytest.raises(ValueError) as caught:
        load()
    assert "77817781" not in str(caught.value)


@pytest.mark.parametrize("field", ["client_id_env", "client_secret_env"])
@pytest.mark.parametrize("name", ["1NAME", "NA.ME", "$NAME", " NAME", "NAME\n"])
def test_invalid_variable_name_is_refused(world, field, name):
    """Falsifier: the name is trimmed, or checked only in part."""
    write_yaml(world.user_file, {"remote": {"url": URL, field: name}})
    with pytest.raises(ValueError):
        load_config()


@pytest.mark.parametrize("name", ["_", "a", "_Name_9"])
def test_valid_variable_name_is_loaded(world, name):
    """Falsifier: lower case or a leading underscore is refused."""
    section = {"url": URL, "client_id_env": name, "client_secret_env": name}
    write_yaml(world.user_file, {"remote": section})
    remote = load_config().remote
    assert (remote.client_id_env, remote.client_secret_env) == (name, name)


@pytest.mark.parametrize("show", [str, repr])
@pytest.mark.parametrize("pick", ["config", "remote"])
def test_loaded_setting_hides_where_the_sign_in_is(world, show, pick):
    """Falsifier: the default model repr prints the four sign-in fields."""
    user_with_folder(world)
    config = load_config()
    text = show(config if pick == "config" else config.remote)
    for field, value in REMOTE.items():
        if field != "url":
            assert value not in text


# --- D5: credentials ----------------------------------------------------------

ID_VAR = "MADEUP_ID_VAR"
SECRET_VAR = "MADEUP_SECRET_VAR"
ENV_FIELDS = {"client_id_env": ID_VAR, "client_secret_env": SECRET_VAR}
KEYCHAIN_FIELDS = {
    "client_id_keychain": "id-entry",
    "client_secret_keychain": "secret-entry",
}


@pytest.fixture
def keychain(monkeypatch):
    """Replace the keychain reader; asking for an unlisted entry fails the test."""
    for name in (ID_VAR, SECRET_VAR):
        monkeypatch.delenv(name, raising=False)
    entries = {}
    unexpected = []

    def read(name):
        if name not in entries:
            unexpected.append(name)
            pytest.fail("the keychain was asked for an entry it should not be")
        return entries[name]

    monkeypatch.setattr("kindex.notify._keychain_get", read)
    yield entries
    assert unexpected == []


@pytest.mark.parametrize(
    "fields, env, entries, expected",
    [
        pytest.param(
            {**ENV_FIELDS, **KEYCHAIN_FIELDS},
            {ID_VAR: "env-id", SECRET_VAR: "env-secret"},
            {},
            ("env-id", "env-secret"),
            id="variables win and the keychain is not asked",
        ),
        pytest.param(
            KEYCHAIN_FIELDS,
            {},
            {"id-entry": "kc-id", "secret-entry": "kc-secret"},
            ("kc-id", "kc-secret"),
            id="keychain only",
        ),
        pytest.param(
            {**ENV_FIELDS, **KEYCHAIN_FIELDS},
            {ID_VAR: "env-id"},
            {"secret-entry": "kc-secret"},
            ("env-id", "kc-secret"),
            id="secret variable unset",
        ),
        pytest.param(
            {**ENV_FIELDS, **KEYCHAIN_FIELDS},
            {ID_VAR: " \t", SECRET_VAR: "env-secret"},
            {"id-entry": "kc-id"},
            ("kc-id", "env-secret"),
            id="id variable blank",
        ),
        pytest.param(
            {"client_id_env": ID_VAR, "client_secret_keychain": "secret-entry"},
            {ID_VAR: " env-id\n"},
            {"secret-entry": "\tkc-secret \n"},
            ("env-id", "kc-secret"),
            id="surrounding whitespace removed",
        ),
        pytest.param(
            ENV_FIELDS, {SECRET_VAR: "env-secret"}, {}, None, id="id missing"
        ),
        pytest.param(
            ENV_FIELDS, {ID_VAR: "env-id"}, {}, None, id="secret missing"
        ),
        pytest.param(
            KEYCHAIN_FIELDS,
            {},
            {"id-entry": "", "secret-entry": "kc-secret"},
            None,
            id="id not in the keychain",
        ),
        pytest.param(
            KEYCHAIN_FIELDS,
            {},
            {"id-entry": "kc-id", "secret-entry": ""},
            None,
            id="secret not in the keychain",
        ),
        pytest.param({}, {}, {}, None, id="no source named"),
    ],
)
def test_credentials(monkeypatch, caplog, keychain, fields, env, entries, expected):
    """Falsifier: wrong order, shared source, half a pair, or a logged secret."""
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    keychain.update(entries)
    with caplog.at_level(0):
        assert credentials(RemoteGraphConfig(url=URL, **fields)) == expected
    for value in [*env.values(), *entries.values()]:
        if value.strip():
            assert value.strip() not in caplog.text


# --- C5: no network and no writes ---------------------------------------------

_observed = None
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT
_EFFECTS = {
    "socket.connect",
    "socket.getaddrinfo",
    "socket.sendto",
    "os.mkdir",
    "os.remove",
    "os.rename",
    "os.link",
    "os.symlink",
    "os.truncate",
    "os.chmod",
    "os.utime",
    "subprocess.Popen",
}


def _watch(event, args):
    if _observed is None:
        return
    if event in _EFFECTS or (event == "open" and (args[2] or 0) & _WRITE_FLAGS):
        _observed.append(event)


@pytest.fixture
def effects():
    """Record network use and writes through Python's audit events.

    An audit hook cannot be removed, so it stays installed and does nothing
    outside this fixture's start() and stop().
    """
    sys.addaudithook(_watch)

    def start():
        global _observed
        _observed = []

    def stop():
        global _observed
        seen, _observed = _observed, None
        return seen

    yield SimpleNamespace(start=start, stop=stop)
    stop()


def test_neither_function_connects_or_writes(world, monkeypatch, keychain, effects):
    """Falsifier: the address is probed, or a decision or token is cached."""
    user_with_folder(world)
    config = load_config()
    monkeypatch.setenv(ID_VAR, "env-id")
    keychain["secret-entry"] = "kc-secret"
    remote = RemoteGraphConfig(
        url=URL, client_id_env=ID_VAR, client_secret_keychain="secret-entry"
    )
    # Positive control: the recorder sees a write.
    effects.start()
    (world.root / "control").write_text("x", encoding="utf-8")
    assert effects.stop() == ["open"]
    # A first import inside either function may write Python's bytecode cache.
    import kindex.notify  # noqa: F401

    effects.start()
    used = remote_for(config, world.project)
    pair = credentials(remote)
    seen = effects.stop()
    assert used is not None
    assert pair == ("env-id", "kc-secret")
    assert seen == []
