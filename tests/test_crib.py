"""/crib_clear: the notes reach the store and come back before anything is cleared."""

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
])
def test_incomplete_notes_are_refused(notes, missing):
    with pytest.raises(ValueError, match=missing):
        parse_notes(notes)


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
let kin = {exitCode: 0, stderr: "", stdout: JSON.stringify({ok: true, tag: "crib-1", prompt: "handed back"})};
const host = {
  session: {root: async () => "/project"},
  clock: {after: (_, fn) => void later.push(fn)},
  ui: {status: () => {}, log: text => logs.push(text)},
  model: {fork: async ({prompt}) => (calls.push(["fork", prompt]), reply)},
  process: {run: async (argv, {stdin}) => (calls.push(["save", JSON.parse(stdin)]), kin)},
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
clearing = async () => { throw new Error("busy"); };
assert.equal((await crib())[1], "fork save clear");
assert.match(logs[0], /busy.*kin crib show crib-1/);
""")
