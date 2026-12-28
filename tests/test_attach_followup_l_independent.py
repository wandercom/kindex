"""O1. An operator must see the actual destinations before running a step."""

import hashlib
import os
from contextlib import nullcontext

import pytest

from test_attach_followup_w_independent import (
    Box, blocked, cases, codex_record, complete, not_planned_entries, paths, put,
    readonly, reports, snapshot, step,
)


def inventory(box):
    # Directory sizes and timestamps reflect child creation. Keep directory
    # membership and modes, and all metadata/content for files and links.
    return {str(box.root / name): (entry[0], entry[3]) if entry[0] == "dir" else entry
            for name, entry in snapshot(box.root).items()}


def verify_writes(box, key, why, writes, also, pairs):
    before = inventory(box)
    offer = complete(box, key, why)
    after = inventory(box)
    for _, dest in pairs:
        assert dest.is_file() and not dest.is_symlink()
        assert dest.read_bytes() != (before[str(dest)][-1] if str(dest) in before else None)
    changed = {p for p in before.keys() | after.keys() if before.get(p) != after.get(p)}
    assert changed <= set(offer["writes"] + offer["also_writes"])
    assert offer["writes"] == list(map(str, writes))
    assert offer["also_writes"] == list(map(str, also))
    if pairs:
        assert offer["through_links"] == [
            {"path": str(path), "resolves_to": str(dest)} for path, dest in pairs
        ]
    else:
        assert "through_links" not in offer


@pytest.mark.parametrize("shape", ["relative-chain", "readonly-parent"])
def test_cursor_destination(tmp_path, shape):
    """L1, L3. A first hop, a relative name or only the nominal file hides the write."""
    box = Box(tmp_path)
    key = "cursor", "mcp"
    file = cases(box)[key][0]
    file.parent.mkdir()
    target = box.root / "outside" / "server"
    target.parent.mkdir()
    put(target, {})
    if shape == "relative-chain":
        hop = box.root / "hop"
        hop.symlink_to(target)
        file.symlink_to(os.path.relpath(hop, file.parent))
    else:
        file.symlink_to(target)
    link = os.readlink(file)
    with readonly(target.parent) if shape == "readonly-parent" else nullcontext():
        verify_writes(box, key, "no-entry", [file, target], [], [(file, target)])
        assert os.readlink(file) == link


# L1 and amended L2 share these primary paths. Codex hooks also have
# a record and backup, and Antigravity MCP has two independent destinations.
SINGLE_WRITES = [
    ("claude", "instructions"),
    ("codex", "mcp"), ("codex", "instructions"),
    ("cursor", "mcp"), ("cursor", "hooks"),
    ("antigravity", "hooks"), ("antigravity", "instructions"),
    ("muse", "mcp"), ("muse", "instructions"),
]


@pytest.mark.parametrize("harness,name", SINGLE_WRITES)
def test_existing_file_link(tmp_path, harness, name):
    """L1. Each installer must disclose the file it actually modifies."""
    box = Box(tmp_path)
    key = harness, name
    file = cases(box)[key][0]
    file.parent.mkdir(parents=True)
    target = box.root / "outside"
    put(target, "# notes\n" if name == "instructions" or key == ("codex", "mcp") else {})
    file.symlink_to(target)
    verify_writes(box, key, "no-entry", [file, target], [], [(file, target)])
    assert os.readlink(file) == str(target)


@pytest.mark.parametrize("linked_record", [False, True])
def test_codex_destinations_and_local_backup(tmp_path, linked_record):
    """L1, L3. Disclose redirected writes in order. The backup stays beside the link."""
    box = Box(tmp_path)
    key = "codex", "hooks"
    hooks = cases(box)[key][0]
    hooks.parent.mkdir()
    record = codex_record(box)
    target, owner = box.root / "events", box.root / "owner"
    pairs = [(hooks, target)]
    if linked_record:
        pairs.append((record, owner))
    for path, dest in pairs:
        put(dest, {})
        path.symlink_to(dest)
    original = target.read_bytes()
    digest = hashlib.sha256(original).hexdigest()[:12]
    backup = hooks.with_name(f"hooks.kindex-backup-{digest}" + ".json")
    also = [record, owner, backup] if linked_record else [record, backup]
    verify_writes(box, key, "no-entry", [hooks, target], also, pairs)
    assert backup.read_bytes() == original
    for path, dest in pairs:
        assert os.readlink(path) == str(dest)


def test_only_codex_record_linked(tmp_path):
    """L1. A link in also_writes alone still requires a warning."""
    box = Box(tmp_path)
    key = "codex", "hooks"
    hooks = cases(box)[key][0]
    hooks.parent.mkdir()
    record = codex_record(box)
    target = box.root / "owner"
    put(target, {})
    record.symlink_to(target)
    verify_writes(box, key, "no-file", [hooks], [record, target], [(record, target)])
    assert os.readlink(record) == str(target)


@pytest.mark.parametrize("harness", ["claude", "cursor"])
def test_linked_instructions_directory(tmp_path, harness):
    """L1. Checking only the final component misses a redirected directory."""
    box = Box(tmp_path)
    key = harness, "instructions"
    file = cases(box)[key][0]
    file.parent.parent.mkdir(parents=True, exist_ok=True)
    directory = box.root / "elsewhere"
    directory.mkdir()
    file.parent.symlink_to(directory)
    target = directory / file.name
    verify_writes(box, key, "no-file", [file, target], [], [(file, target)])
    assert os.readlink(file.parent) == str(directory)


@pytest.mark.parametrize("harness,name", SINGLE_WRITES + [
    ("cursor", "instructions"), ("codex", "hooks"), ("codex", "record"),
])
def test_dangling_link_refused(tmp_path, harness, name):
    """Amended L2. Even a creatable target must not be offered via a dangling link."""
    box = Box(tmp_path)
    key = ("codex", "hooks") if name == "record" else (harness, name)
    link = codex_record(box) if name == "record" else cases(box)[key][0]
    link.parent.mkdir(parents=True)
    link.symlink_to(box.root / "missing")
    data = reports(box, key)
    assert step(data, *key) is None
    assert not_planned_entries(data, *key) == [
        {"harness": key[0], "part": key[1], "why": "not-writable", "path": str(link)}
    ]


@pytest.mark.parametrize("shape", ["missing-dir", "readonly-dir"])
def test_dangling_link_installer_fails(tmp_path, shape):
    """L2. Even when creation fails, the refusal must name the dangling link."""
    box = Box(tmp_path)
    key = "cursor", "mcp"
    link = cases(box)[key][0]
    link.parent.mkdir()
    directory = box.root / "elsewhere"
    link.symlink_to(directory / "missing")
    if shape == "readonly-dir":
        directory.mkdir()
    with readonly(directory) if shape == "readonly-dir" else nullcontext():
        blocked(box, key, link)


@pytest.mark.parametrize("shape", ["readonly-file", "linked-dir"])
def test_unwritable_destination(tmp_path, shape):
    """L3. Refuse at the resolved blocker even with a writable nominal parent."""
    box = Box(tmp_path)
    key = ("claude", "instructions") if shape == "linked-dir" else ("cursor", "mcp")
    file = cases(box)[key][0]
    directory = box.root / "elsewhere"
    target = directory / file.name
    directory.mkdir()
    if shape == "linked-dir":
        file.parent.symlink_to(directory)
        with readonly(directory):
            blocked(box, key, directory)
    else:
        file.parent.mkdir()
        file.symlink_to(target)
        put(target, {})
        with readonly(target):
            blocked(box, key, target, "no-entry")


@pytest.mark.parametrize("linked", [0, 1])
def test_antigravity_one_link(tmp_path, linked):
    """L1. Expand only the linked member of the two-file step, in place."""
    box = Box(tmp_path)
    p = paths(box.home)
    files = [p["agy_mcp"], p["agy_cli_mcp"]]
    for file in files:
        file.parent.mkdir(parents=True)
    link = files[linked]
    target = box.root / "outside"
    put(target, {})
    link.symlink_to(target)
    writes = files.copy()
    writes.insert(linked + 1, target)
    verify_writes(box, ("antigravity", "mcp"), "no-entry", writes, [], [(link, target)])
    assert os.readlink(link) == str(target)


@pytest.mark.parametrize("exists", [False, True])
def test_antigravity_replaces_only_dangling_links(tmp_path, exists):
    """L4. Treating both states alike misstates which files get replaced."""
    box = Box(tmp_path)
    p = paths(box.home)
    files = [p["agy_mcp"], p["agy_cli_mcp"]]
    targets = [box.root / "first", box.root / "second"]
    pairs = list(zip(files, targets))
    for file, target in pairs:
        file.parent.mkdir(parents=True)
        if exists:
            put(target, {})
        file.symlink_to(target)
    writes = [path for pair in pairs for path in pair] if exists else files
    verify_writes(box, ("antigravity", "mcp"), "no-entry" if exists else "no-file",
                  writes, [], pairs if exists else [])
    for file, target in pairs:
        if exists:
            assert os.readlink(file) == str(target)
        else:
            assert file.is_file() and not file.is_symlink()
            assert not os.path.lexists(target)
