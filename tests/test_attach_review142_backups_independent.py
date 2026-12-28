"""Review 142. Backup names use the pre-install bytes per docs/attach.md, Plan."""

import hashlib
from stat import S_IMODE

import pytest

from test_attach_followup_l_independent import verify_writes

from test_attach_followup_w_independent import (
    Box, cases, claude_record, codex_record, complete, installer, not_planned_entries, put, reports, step,
)

CLAUDE = ("claude", "hooks")
ORIGINAL = b'{"hooks": {}}\n'


def backup_for(primary):
    digest = hashlib.sha256(primary.read_bytes()).hexdigest()[:12]
    return primary.with_name(f"{primary.stem}.kindex-backup-{digest}.json")


@pytest.mark.parametrize("directory_exists", [True, False])
def test_dangling_claude_backup(tmp_path, directory_exists):
    """R1. Offering the step risks an undisclosed copy or a failed install."""
    box = Box(tmp_path)
    settings, args = cases(box)[CLAUDE]
    put(settings, ORIGINAL)
    backup = backup_for(settings)
    target = box.root / "elsewhere" / "copy"
    if directory_exists:
        target.parent.mkdir()
    backup.symlink_to(target)

    data = reports(box, CLAUDE, why="no-entry")
    result = installer(box, args)
    if directory_exists:
        assert result.returncode == 0, result.stderr
        assert target.read_bytes() == ORIGINAL
    else:
        assert result.returncode != 0
        assert settings.read_bytes() == ORIGINAL
    assert step(data, *CLAUDE) is None
    assert not_planned_entries(data, *CLAUDE) == [
        {"harness": "claude", "part": "hooks", "why": "not-writable", "path": str(backup)}
    ]


@pytest.mark.parametrize("shape", ["new", "regular", "link"])
def test_safe_claude_backup(tmp_path, shape):
    """R1 controls. Don't refuse safe backups or overwrite an existing one."""
    box = Box(tmp_path)
    settings = cases(box)[CLAUDE][0]
    put(settings, ORIGINAL)
    backup = backup_for(settings)
    target = box.root / "saved"
    if shape == "link":
        backup.symlink_to(target)
    if shape != "new":
        put(backup, b"earlier copy")

    offer = complete(box, CLAUDE, "no-entry")
    assert offer["also_writes"] == [str(claude_record(box)), str(backup)]
    assert "through_links" not in offer
    assert backup.read_bytes() == (ORIGINAL if shape == "new" else b"earlier copy")
    if shape == "link":
        assert backup.readlink() == target
        assert target.read_bytes() == b"earlier copy"


@pytest.mark.parametrize("linked_hooks", [False, True])
def test_existing_codex_backup_link(tmp_path, linked_hooks):
    """R4. Disclose a redirected hooks write, never a skipped backup target."""
    box = Box(tmp_path)
    key = ("codex", "hooks")
    hooks = cases(box)[key][0]
    hooks.parent.mkdir()
    events = box.root / "events"
    if linked_hooks:
        hooks.symlink_to(events)
    put(hooks, ORIGINAL)
    backup = backup_for(hooks)
    saved = box.root / "saved"
    put(saved, b"previous backup")
    backup.symlink_to(saved)

    writes = [hooks, events] if linked_hooks else [hooks]
    pairs = [(hooks, events)] if linked_hooks else []
    verify_writes(box, key, "no-entry", writes, [codex_record(box), backup], pairs)
    assert backup.readlink() == saved
    assert saved.read_bytes() == b"previous backup"


def test_owned_sticky_directory(tmp_path):
    """R2 control. Sticky mode alone must not block replacement of our own files."""
    box = Box(tmp_path)
    settings = cases(box)[CLAUDE][0]
    put(settings, ORIGINAL)
    record = claude_record(box)
    put(record, {})
    backup_for_original = backup_for(settings)
    directory = settings.parent
    previous = S_IMODE(directory.stat().st_mode)
    try:
        directory.chmod(0o1777)
        offer = complete(box, CLAUDE, "no-entry")
    finally:
        directory.chmod(previous)
    assert offer["writes"] == [str(settings)]
    assert offer["also_writes"] == [str(record), str(backup_for_original)]
    assert "through_links" not in offer
