"""Filesystem and ownership contracts for the Claude adapter installer."""

import hashlib
import json
from pathlib import Path
from subprocess import CompletedProcess
from unittest.mock import Mock

import pytest

from kindex import claude_install as adapter
from kindex import setup
from kindex.config import Config


@pytest.fixture
def config(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "_find_kin_path", lambda: str(tmp_path / "kin"))
    host = str(tmp_path / "claude")
    monkeypatch.setattr(adapter.shutil, "which", {"claude": host}.get)

    def run(argv, **kwargs):
        if argv == [host, "--version"]:
            return CompletedProcess(argv, 0, "2.1.288\n", "")
        assert argv[:3] == [host, "plugin", "validate"]
        return CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(adapter.subprocess, "run", run)
    return Config(data_dir=str(tmp_path), claude_dir=str(tmp_path / "adapter"))


def snapshot(root):
    """Include directories and link destinations without following links."""
    def contents(path):
        if path.is_symlink():
            return path.readlink()
        return None if path.is_dir() else path.read_bytes()

    return {path.relative_to(root): contents(path) for path in root.rglob("*")}


CUSTOM = "old-wrapper --start"


@pytest.fixture
def populated(config):
    base = config.claude_path
    plugin = base / "skills" / adapter.PLUGIN_NAME
    manifest = plugin / ".claude-plugin" / "plugin.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({"name": adapter.PLUGIN_NAME}))
    (plugin / "old.txt").write_bytes(b"previous plugin")
    (base / "settings.json").write_text(json.dumps({
        "theme": "dark",
        "hooks": {"SessionStart": [{"matcher": "startup", "hooks": [
            {"type": "command", "command": CUSTOM},
            {"type": "command", "command": "user-hook"},
        ]}]},
    }))
    (base / "kindex-adapter.json").write_text(json.dumps({
        "schema": 1, "mode": "legacy", "commands": [CUSTOM],
    }))
    (base / "settings.kindex-backup-existing.json").write_bytes(b"{}")
    return plugin


def test_first_mods_release_validates_without_early_access(tmp_path, monkeypatch):
    validate = Mock(return_value=CompletedProcess([], 0, "", ""))
    monkeypatch.setattr(adapter.subprocess, "run", validate)
    assert adapter.check_claude_host("host", "2.1.287", tmp_path) is False
    validate.assert_called_once()
    assert validate.call_args.args[0] == ["host", "plugin", "validate", str(tmp_path)]


def test_non_command_with_owned_string_survives():
    data = {"hooks": {"Stop": [{"matcher": "", "hooks": [
        {"type": "prompt", "command": CUSTOM, "prompt": "Review"},
        {"type": "command", "command": CUSTOM},
    ]}]}}
    assert adapter.remove_owned(data, {CUSTOM}) == 1
    assert data == {"hooks": {"Stop": [{"matcher": "", "hooks": [
        {"type": "prompt", "command": CUSTOM, "prompt": "Review"},
    ]}]}}


def test_uninstall_removes_recorded_command_only(config, populated):
    actions = adapter.install(config, uninstall=True)
    assert actions[0].startswith("Removed 1 exact")
    assert json.loads((config.claude_path / "settings.json").read_text()) == {
        "theme": "dark",
        "hooks": {"SessionStart": [{"matcher": "startup", "hooks": [
            {"type": "command", "command": "user-hook"},
        ]}]},
    }
    assert (populated / "old.txt").read_bytes() == b"previous plugin"


def test_uninstall_releases_recorded_command_for_user_reuse(config, populated):
    base = config.claude_path
    settings = base / "settings.json"
    original = settings.read_bytes()
    adapter.install(config, uninstall=True)
    record = json.loads((base / "kindex-adapter.json").read_text())
    assert record["mode"] == "disabled"
    assert record["commands"] == []

    # The user reinstates the same wrapper independently of the adapter.
    settings.write_bytes(original)
    actions = adapter.install(config, uninstall=True)
    assert actions[0].startswith("Removed 0 exact")
    assert settings.read_bytes() == original


def test_modern_reinstall_releases_legacy_command_for_user_reuse(config, populated):
    base = config.claude_path
    settings = base / "settings.json"
    record = base / "kindex-adapter.json"
    handlers = json.loads(settings.read_text())["hooks"]["SessionStart"][0]["hooks"]
    for removed in (1, 0):
        actions = adapter.install(config, mode="modern")
        assert actions[0].startswith(f"Removed {removed} exact")
        ownership = json.loads(record.read_text())
        assert ownership["mode"] == "modern"
        assert ownership["commands"] == []
        data = json.loads(settings.read_text())
        assert data["hooks"]["SessionStart"][0]["hooks"] == handlers[1:]
        assert data["enabledPlugins"][f"{adapter.PLUGIN_NAME}@skills-dir"] is True
        assert (populated / "hooks" / "runtime.ts").is_file()

    # The user adds the old wrapper back after switching to the plugin.
    data["hooks"]["SessionStart"][0]["hooks"] = handlers
    settings.write_text(json.dumps(data))
    actions = adapter.install(config, uninstall=True)
    assert actions[0].startswith("Removed 0 exact")
    data["enabledPlugins"][f"{adapter.PLUGIN_NAME}@skills-dir"] = False
    assert json.loads(settings.read_text()) == data


def test_uninstall_backs_up_original_bytes(config, populated):
    base = config.claude_path
    original = (base / "settings.json").read_bytes()
    digest = hashlib.sha256(original).hexdigest()[:12]
    adapter.install(config, uninstall=True)
    assert (base / f"settings.kindex-backup-{digest}.json").read_bytes() == original
    assert (base / "settings.kindex-backup-existing.json").read_bytes() == b"{}"


def test_legacy_record_matches_installed_commands(config):
    adapter.install(config)
    base = config.claude_path
    hooks = json.loads((base / "settings.json").read_text())["hooks"]
    commands = [
        handler["command"]
        for entries in hooks.values()
        for entry in entries
        for handler in entry["hooks"]
    ]
    assert commands
    record = json.loads((base / "kindex-adapter.json").read_text())
    assert record["mode"] == "legacy"
    assert record["commands"] == commands


def test_uninstall_after_kin_moves_uses_persisted_commands(config, tmp_path, monkeypatch):
    base = config.claude_path
    base.mkdir()
    settings = base / "settings.json"
    foreign = {"matcher": "startup", "hooks": [{"type": "command", "command": "user-hook"}]}
    settings.write_text(json.dumps({"hooks": {"SessionStart": [foreign]}}))
    original_kin = str(tmp_path / "team's folder" / "kin")
    monkeypatch.setattr(setup, "_find_kin_path", lambda: original_kin)
    adapter.install(config, mode="legacy")
    record = base / "kindex-adapter.json"
    commands = json.loads(record.read_text())["commands"]
    assert commands
    assert commands == [
        handler["command"]
        for entries in adapter.legacy_manifest(config, original_kin).values()
        for entry in entries
        for handler in entry["hooks"]
    ]

    monkeypatch.setattr(setup, "_find_kin_path", lambda: str(tmp_path / "new" / "kin"))
    actions = adapter.install(config, uninstall=True)
    assert actions[0].startswith(f"Removed {len(commands)} exact")
    hooks = json.loads(settings.read_text())["hooks"]
    assert hooks.pop("SessionStart") == [foreign]
    assert all(entries == [] for entries in hooks.values())
    assert json.loads(record.read_text())["commands"] == []


def test_uninstall_persists_ownership_even_when_settings_are_current(config):
    base = config.claude_path
    base.mkdir()
    settings = base / "settings.json"
    settings.write_bytes(b'{"theme":"dark"}')
    adapter.install(config, uninstall=True)
    assert settings.read_bytes() == b'{"theme":"dark"}'
    assert json.loads((base / "kindex-adapter.json").read_text()) == {
        "schema": 1, "mode": "disabled", "commands": [],
        "qualified_claude": adapter.QUALIFIED_CLAUDE_VERSION,
    }


def test_refuses_linked_record(config, populated, tmp_path):
    record = config.claude_path / "kindex-adapter.json"
    target = record.rename(tmp_path / "external.json")
    record.symlink_to(target)
    before = snapshot(tmp_path)
    with pytest.raises(ValueError, match="Refusing linked Claude integration settings"):
        adapter.install(config, uninstall=True)
    assert snapshot(tmp_path) == before


def test_refuses_nested_link_in_owned_plugin(config, populated, tmp_path):
    target = tmp_path / "external.txt"
    target.write_bytes(b"user data")
    (populated / ".claude-plugin" / "extra").symlink_to(target)
    before = snapshot(tmp_path)
    with pytest.raises(ValueError, match="Refusing linked files"):
        adapter.install(config, mode="modern")
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize("mode, uninstall, expected", [
    ("modern", False, f"Install {adapter.PLUGIN_NAME} "),
    ("legacy", False, "Install canonical legacy adapter"),
    ("legacy", True, "Disable owned modern plugin"),
])
def test_dry_run_creates_nothing(config, mode, uninstall, expected):
    actions = adapter.install(config, mode=mode, uninstall=uninstall, dry_run=True)
    assert any(action.startswith(expected) for action in actions)
    assert not config.claude_path.exists()


@pytest.mark.parametrize("mode", ["modern", "legacy"])
def test_dry_run_preserves_existing_install(config, populated, mode):
    before = snapshot(config.claude_path)
    actions = adapter.install(config, mode=mode, dry_run=True)
    assert actions[0].startswith("Removed 1 exact")
    assert snapshot(config.claude_path) == before


def test_uninstall_dry_run_preserves_recorded_handler_on_retry(config, populated):
    before = snapshot(config.claude_path)
    for _ in range(2):
        actions = adapter.install(config, uninstall=True, dry_run=True)
        assert actions[0].startswith("Removed 1 exact")
        assert snapshot(config.claude_path) == before


def test_concurrent_edit_prevents_plugin_swap(config, populated, monkeypatch):
    base = config.claude_path
    settings = base / "settings.json"
    record = base / "kindex-adapter.json"
    previous = snapshot(populated)
    ownership = record.read_bytes()
    edited = settings.read_bytes() + b"\n"

    def edit_during_validation(claude, version, assets):
        settings.write_bytes(edited)
        return False

    monkeypatch.setattr(adapter, "check_claude_host", edit_during_validation)
    with pytest.raises(ValueError, match="settings changed during installation"):
        adapter.install(config, mode="modern")
    assert settings.read_bytes() == edited
    assert record.read_bytes() == ownership
    assert snapshot(populated) == previous
    assert not (base / "kindex-adapter-backups").exists()


@pytest.mark.parametrize("existing", [True, False], ids=["upgrade", "first-install"])
def test_failed_plugin_swap_propagates_and_restores(config, populated, monkeypatch, existing):
    base = config.claude_path
    if not existing:
        populated.rename(base / "inactive")
    previous = snapshot(populated)
    files = {p: p.read_bytes() for p in base.glob("*.json")}
    replace = adapter.os.replace
    failure = OSError("injected plugin swap failure")

    def fail_staged_swap(src, dst):
        if Path(src).parent == base and dst == populated:
            assert not populated.exists()
            raise failure
        return replace(src, dst)

    monkeypatch.setattr(adapter.os, "replace", fail_staged_swap)
    with pytest.raises(OSError) as caught:
        adapter.install(config, mode="modern")
    assert caught.value is failure
    assert populated.exists() is existing
    assert snapshot(populated) == previous
    assert {p: p.read_bytes() for p in base.glob("*.json")} == files
