"""/crib_clear: the notes reach the store and come back before anything is cleared."""

import contextlib
import io
import json
import os
from pathlib import Path
import subprocess

import pytest

from kindex import cli, claude_install, setup
from kindex.config import Config
from kindex.crib import hand_back, parse_notes, save_notes
from kindex.store import Store

ASSETS = Path(claude_install.__file__).parent / "claude_crib"
NOTES = """# Now
Sort the samples by label.
Next step: batch two.

# Restart
Nothing.

# Reference: Why label order
Read before changing the sort.
Two samples share a date.

# End
"""


@pytest.fixture
def store(tmp_path):
    store = Store(Config(data_dir=str(tmp_path / "graph")))
    yield store
    store.close()


def test_hand_back_gives_state_in_full_and_references_by_id(store, tmp_path):
    name = save_notes(store, NOTES, project_path=str(tmp_path), running='{"id":"b1"}')
    prompt = hand_back(store, name, project_path=str(tmp_path))
    assert "Next step: batch two." in prompt and "# Restart\n\nNothing." in prompt
    assert "Why label order. Read before changing the sort." in prompt
    assert "Two samples share a date." not in prompt
    references = [line.split(":")[0][2:] for line in prompt.splitlines()
                  if line.startswith("- ")]
    assert [store.get_node(node)["content"] for node in references] == [
        "Read before changing the sort.\nTwo samples share a date.", '{"id":"b1"}']
    assert hand_back(store, project_path=str(tmp_path)) == prompt


def test_saved_notes_collect_nothing_later_and_keep_no_secret(store, tmp_path):
    from kindex.sessions import get_active_tag, get_tag
    secret = "ghp_" + "a1B2" * 9
    name = save_notes(store, NOTES.replace("Sort the", f"{secret} Sort the").replace(
        "Two samples", f"{secret} Two samples"), project_path=str(tmp_path))
    assert get_active_tag(store, project_path=str(tmp_path)) is None
    tag = get_tag(store, name, project_path=str(tmp_path))
    nodes = [store.get_node(n) for n in tag["extra"]["linked_nodes"]]
    assert secret not in json.dumps([tag, *nodes], default=str)


@pytest.mark.parametrize("notes, missing", [
    ("Sorted.", "stop before their end"),
    (NOTES.replace("# End\n", ""), "stop before their end"),
    (NOTES.replace("# Restart\nNothing.\n", ""), "Restart"),
    (NOTES.replace("Nothing.", ""), "Restart"),
    (NOTES + "One more thing.", "go on after their end"),
    (NOTES + NOTES, "second"),
    ("Here they are:\n" + NOTES, "first heading"),
    (NOTES.replace("# End", "# Restart\nA watch.\n\n# End"), "second"),
    (NOTES.replace("# End", "# Reference: Empty\n\n# End"), "Empty"),
    (NOTES.replace(" Why label order", ""), "without a title"),
])
def test_incomplete_notes_are_refused(notes, missing):
    with pytest.raises(ValueError, match=missing):
        parse_notes(notes)


def test_a_save_cut_short_leaves_no_tag(store, tmp_path, monkeypatch):
    from kindex.sessions import list_tags
    real, notes = store.add_node, NOTES.replace("# End", "# Reference: Second\nLater.\n\n# End")
    for survives in range(3):
        left = iter(range(survives))

        def add_node(*args, **kwargs):
            if next(left, None) is None:
                raise OSError("disk full")
            return real(*args, **kwargs)
        monkeypatch.setattr(store, "add_node", add_node)
        with pytest.raises(OSError):
            save_notes(store, notes, project_path=str(tmp_path))
        assert list_tags(store, project_path=str(tmp_path)) == []


def test_the_tag_is_complete_and_paused_from_its_first_write(store, tmp_path, monkeypatch):
    from kindex import crib
    from kindex.sessions import get_active_tag, list_tags

    def interrupt(*_, **__):
        raise KeyboardInterrupt
    monkeypatch.setattr(crib, "link_node_to_tag", interrupt)
    with pytest.raises(KeyboardInterrupt):
        save_notes(store, NOTES, project_path=str(tmp_path))
    assert get_active_tag(store, project_path=str(tmp_path)) is None
    assert len(list_tags(store, project_path=str(tmp_path))[0]["extra"]["linked_nodes"]) == 1
    assert "Why label order" in hand_back(store, project_path=str(tmp_path))


@pytest.mark.parametrize("lost", ["reference", "text"])
def test_notes_that_read_back_differently_are_not_handed_over(monkeypatch, capsys, tmp_path, lost):
    real = Store.get_node

    def get_node(self, node_id):
        node = real(self, node_id)
        return None if lost == "reference" else {**node, "content": node["content"][:5]}
    monkeypatch.setattr(Store, "get_node", get_node)
    failed = run_save(monkeypatch, capsys, tmp_path, json.dumps({"notes": NOTES}))
    assert failed["ok"] is False and "crib-" in failed["error"] and "prompt" not in failed


def test_hand_back_names_a_reference_that_is_gone(store, tmp_path):
    from kindex.sessions import get_tag
    name = save_notes(store, NOTES, project_path=str(tmp_path))
    linked = get_tag(store, name, project_path=str(tmp_path))["extra"]["linked_nodes"]
    store.delete_node(linked[0])
    assert "no longer in Kindex" in hand_back(store, name, project_path=str(tmp_path))


def run_save(monkeypatch, capsys, tmp_path, payload):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.stdin", io.StringIO(payload))
    args = cli.build_parser().parse_args(["crib", "save", "--data-dir", str(tmp_path / "graph")])
    args.func(args)
    return json.loads(capsys.readouterr().out)


def test_save_answers_with_what_the_store_holds_or_why_not(monkeypatch, capsys, tmp_path):
    saved = run_save(monkeypatch, capsys, tmp_path, json.dumps({"notes": NOTES}))
    assert saved["ok"] and saved["tag"] in saved["prompt"]
    for payload in ("not json", "{}", json.dumps({"notes": "Sorted."})):
        failed = run_save(monkeypatch, capsys, tmp_path, payload)
        assert failed["ok"] is False and failed["error"]


def test_show_opens_the_graph_and_project_that_save_wrote(monkeypatch, capsys, tmp_path):
    """One profile and no default: a launched session works on that profile's graph."""
    project = tmp_path / "project"
    (project / "deep").mkdir(parents=True)
    graph = tmp_path / "work"
    with contextlib.closing(Store(Config(data_dir=str(graph)))) as profile:
        profile.conn.execute("SELECT 1")  # a store makes its database on first use
    config = tmp_path / "kin.yaml"
    config.write_text(json.dumps({"data_dir": str(tmp_path / "default"),
                                  "profiles": {"work": {"data_dir": str(graph)}}}))

    def run(*argv):
        args = cli.build_parser().parse_args(["crib", *argv, "--config", str(config),
                                              "--project-path", str(project)])
        args.func(args)
        return capsys.readouterr().out

    monkeypatch.chdir(project)
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps({"notes": NOTES})))
    saved = json.loads(run("save"))
    monkeypatch.chdir(project / "deep")
    assert run("show").strip() == saved["prompt"].strip()
    with contextlib.closing(Store(Config(data_dir=str(graph)))) as profile:
        assert saved["tag"] in hand_back(profile, project_path=str(project))


def test_newest_notes_are_found_behind_many_other_tags(store, tmp_path):
    from kindex.sessions import start_tag
    name = save_notes(store, NOTES, project_path=str(tmp_path))
    for number in range(201):
        start_tag(store, f"work-{number}", project_path=str(tmp_path), paused=True)
    store.conn.execute("UPDATE nodes SET updated_at = '2020-01-01T00:00:00' WHERE title = ?", (name,))
    assert name in hand_back(store, project_path=str(tmp_path))


def test_a_long_scheduled_prompt_stays_behind_its_reference(store, tmp_path):
    name = save_notes(store, NOTES, project_path=str(tmp_path), running="x" * 5000)
    prompt = hand_back(store, name, project_path=str(tmp_path))
    assert "x" * 300 + "…" in prompt and "x" * 301 not in prompt


@pytest.fixture
def claude_host(monkeypatch):
    def host(version="2.1.300", validate=0):
        def run(argv, **_):
            out = f"{version} (Claude Code)\n" if argv[1] == "--version" else "bad hook\n"
            return subprocess.CompletedProcess(argv, 0 if argv[1] == "--version" else validate, out, "")
        monkeypatch.setattr(claude_install.subprocess, "run", run)
        monkeypatch.setattr(claude_install.shutil, "which", lambda name: f"/bin/{name}")
        monkeypatch.setattr(setup, "_find_kin_path", lambda: "/opt/tools/kin")
    return host


def test_install_keeps_other_settings_and_uninstall_turns_it_off(tmp_path, claude_host):
    claude_host()
    config = Config(claude_dir=str(tmp_path))
    settings = tmp_path / "settings.json"
    before = {"hooks": {"Stop": [{"hooks": [{"type": "command", "command": "mine"}]}]},
              "enabledPlugins": {"other@place": True}}
    settings.write_text(json.dumps(before))
    claude_install.install_crib(config, dry_run=True)
    assert json.loads(settings.read_text()) == before and not (tmp_path / "skills").exists()

    claude_install.install_crib(config)
    claude_install.install_crib(config)
    data = json.loads(settings.read_text())
    assert data["hooks"] == before["hooks"]
    assert data["enabledPlugins"] == {"other@place": True, "kindex-crib@skills-dir": True}
    runtime = (tmp_path / "skills/kindex-crib/hooks/runtime.ts").read_text()
    assert json.loads(runtime.removeprefix("export default ").rstrip(";\n"))["argv"] == ["/opt/tools/kin"]

    claude_install.install_crib(config, uninstall=True)
    assert json.loads(settings.read_text())["enabledPlugins"]["kindex-crib@skills-dir"] is False


@pytest.mark.parametrize("version, validate", [("2.1.274", 0), ("2.1.200", 0), ("2.1.300", 1)])
def test_install_refuses_a_host_that_would_not_load_it(tmp_path, claude_host, version, validate):
    claude_host(version, validate)
    with pytest.raises(ValueError, match="keep using /clear"):
        claude_install.install_crib(Config(claude_dir=str(tmp_path)))
    assert not (tmp_path / "skills").exists()


DRIVER = r"""
import assert from "node:assert/strict";
import {register} from "./crib.mts";
const hooks = new Map();
register((name, ...rest) => hooks.set(name, rest.at(-1)));
const calls = [], logs = [], later = [];
let reply = {isAnswered: true, text: "notes"}, clearing = async () => ({});
let session = "s1", saving = async () => {};
const say = text => hooks.get("prompt.submit")(host, {text}, async e => e);
const turn = agentId => hooks.get("turn.start")(host, {text: "", turnId: "t", agentId}, async e => e);
let kin = {exitCode: 0, stderr: "", stdout: JSON.stringify({ok: true, tag: "crib-1", prompt: "handed back"})};
const host = {
  session: {root: async () => "/project", id: async () => session},
  clock: {after: (_, fn) => void later.push(fn)},
  ui: {status: () => {}, log: text => logs.push(text)},
  model: {fork: async ({prompt}) => (calls.push(["fork", prompt]), reply)},
  process: {run: async (argv, {stdin}) => (calls.push(["save", JSON.parse(stdin)]), await saving(), kin)},
  command: {run: async ({command}) => (calls.push([command]), clearing())},
  prompt: {submit: async ({text}) => calls.push(["submit", text])},
};
const crib = async (args = "") => {
  calls.length = 0;
  const {text} = await hooks.get("command.run")(host, {command: "crib_clear", args});
  for (const fn of later.splice(0)) await fn();
  return [text, calls.map(([name]) => name).join(" ")];
};
"""


def run_mod(tmp_path, scenario):
    for name in ("crib", "runtime"):
        source = (ASSETS / f"hooks/{name}.ts").read_text(encoding="utf-8")
        (tmp_path / f"{name}.mts").write_text(
            source.replace('"./runtime"', '"./runtime.mts"'), encoding="utf-8")
    done = subprocess.run(["node", "--input-type=module"], input=DRIVER + scenario, cwd=tmp_path,
                          env={"HOME": str(tmp_path), "PATH": os.environ["PATH"]},
                          encoding="utf-8", capture_output=True, timeout=20)
    assert done.returncode == 0, done.stderr


def test_mod_clears_only_after_the_notes_are_saved(tmp_path):
    run_mod(tmp_path, r"""
await hooks.get("classic.Stop")(host, {session_crons: [{id: "c1", prompt: "check"}],
  background_tasks: [{id: "b1"}]}, async e => e);
assert.equal((await crib("the order"))[1], "fork save clear submit");
assert.match(calls[0][1], /cover this: the order/);
assert.match(calls[0][1], /"c1".*\n.*"b1"/);
assert.match(calls[1][1].running, /"c1"/);
assert.equal(calls[3][1], "handed back");
""")


def test_mod_clears_nothing_when_a_step_fails(tmp_path):
    run_mod(tmp_path, r"""
const good = kin;
for (const answer of [{...good, exitCode: 1}, {...good, stdout: "Traceback"}, {...good, stdout: '{"ok":true}'},
                      {...good, stdout: '{"ok":false,"error":"no graph chosen"}'}]) {
  kin = answer;
  const [text, order] = await crib();
  assert.match(text, /Nothing was cleared/);
  assert.equal(order, "fork save");
}
assert.match((await crib())[0], /no graph chosen/);
reply = {isAnswered: false, reason: "nothing-to-fork"};
assert.equal((await crib())[1], "fork");
""")


def test_mod_says_where_the_notes_are_when_the_hand_back_fails(tmp_path):
    run_mod(tmp_path, r"""
host.prompt.submit = async () => { throw new Error("closed"); };
assert.equal((await crib())[1], "fork save clear");
assert.match(logs[0], /weren't handed back: closed.*kin crib show crib-1/);
clearing = async () => { throw new Error("busy"); };
assert.equal((await crib())[1], "fork save clear");
assert.match(logs[1], /nothing was cleared: busy.*kin crib show crib-1/);
""")


def test_mod_keeps_a_conversation_that_went_on(tmp_path):
    run_mod(tmp_path, r"""
const kept = async () => {
  logs.length = 0;
  assert.equal((await crib())[1], "fork save");
  assert.match(logs[0], /saved as crib-1, but nothing was cleared.*went on/);
};
saving = () => say("one more thing"); await kept();
saving = () => turn(); await kept();
saving = async () => { session = "s2"; }; await kept();
// An agent's own turn adds nothing to this conversation.
saving = () => turn("agent-1");
assert.equal((await crib())[1], "fork save clear submit");
assert.equal(calls[3][1], "handed back");
// Too late to stop the clear: the fresh session hears that something is missing.
saving = async () => {};
clearing = () => turn();
assert.equal((await crib())[1], "fork save clear submit");
assert.match(calls[3][1], /^handed back[^]*don't cover it[^]*\/resume/);
""")


def test_mod_stays_busy_until_the_clear_is_settled(tmp_path):
    run_mod(tmp_path, r"""
const run = () => hooks.get("command.run")(host, {command: "crib_clear", args: ""});
await run();
assert.match((await run()).text, /already being written/);
await later.shift()();
assert.equal(calls.map(([name]) => name).join(" "), "fork save clear submit");
assert.match((await run()).text, /saved in Kindex/);
""")
