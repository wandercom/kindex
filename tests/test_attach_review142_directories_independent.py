"""R3. A plan must disclose both the configured name and the actual write."""

import pytest

from test_attach_followup_l_independent import inventory
from test_attach_followup_w_independent import (
    Box, cases, check, claude_record, codex_record, installer, not_planned_entries,
    part, paths, plan, put, snapshot, step,
)
from test_attach_review142_backups_independent import ORIGINAL, backup_for

PLAIN = [
    (h, p, "empty")
    for h in ("claude", "codex", "cursor", "antigravity", "muse", "grok")
    for p in ("mcp", "hooks", "instructions")
    if (h, p) not in {("claude", "mcp"), ("muse", "hooks")}
]


def arrange(box, key, shape):
    primary, args = cases(box)[key]
    link = box.home / primary.relative_to(box.home).parts[0]
    options = []
    if shape == "configured":
        link = box.home / "custom"
        primary = link / primary.name
        config = box.root / "custom.yaml"
        put(config, "cursor_dir: ~/custom\n")
        options = ["--config", str(config)]
    real = box.root / "destination"
    real.mkdir()
    link.symlink_to(real, target_is_directory=True)
    writes = [primary]
    also = []
    if key == ("antigravity", "mcp"):
        writes.append(paths(box.home)["agy_cli_mcp"])
    for path in writes:
        path.parent.mkdir(parents=True, exist_ok=True)
    if key == ("codex", "hooks"):
        also.append(codex_record(box))
    if key == ("claude", "hooks"):
        also.append(claude_record(box))
    if shape == "existing":
        put(primary, ORIGINAL)
        also.append(backup_for(primary))
    if shape == "partial":
        # Retain only the first installer-created entry. The second needs repair.
        result = installer(box, args)
        assert result.returncode == 0, result.stderr
        writes[1].rename(box.root / "held")
        writes = writes[1:]
    return link, real, writes, also, args, options


def observe(box, mode, options):
    before = snapshot(box.root)
    report = mode(box, *options)
    assert snapshot(box.root) == before
    return report


@pytest.mark.parametrize("harness,name,shape", PLAIN + [
    ("claude", "hooks", "existing"),
    ("codex", "hooks", "existing"),
    ("antigravity", "mcp", "partial"),
    ("cursor", "mcp", "configured"),
])
def test_directory_link(tmp_path, harness, name, shape):
    """Omitting the nominal path hides the link. Omitting the target hides the effect."""
    box = Box(tmp_path)
    key = harness, name
    link, real, writes, also, args, options = arrange(box, key, shape)
    pairs = [(path, real / path.relative_to(link)) for path in writes + also]
    row = part(observe(box, check, options), *key)
    for path, target in pairs[:len(writes)]:
        # R3 amendment 1. Claude instructions retain the name under HOME in check.
        checked = path if key == ("claude", "instructions") else target
        assert str(checked) in row["paths"]
    data = observe(box, plan, options)
    if harness == "claude":
        external = step(data, "claude", "mcp")
        assert external and "through_links" not in external
    offer = step(data, *key)
    assert offer and offer["command"] == ["kin", *args, *options]
    assert not not_planned_entries(data, *key)

    before = inventory(box)
    result = installer(box, offer["command"][1:])
    assert result.returncode == 0, result.stderr
    after = inventory(box)
    assert link.readlink() == real
    assert part(observe(box, check, options), *key)["state"] == "present"
    changed = {p for p in before.keys() | after.keys() if before.get(p) != after.get(p)}
    assert changed == {str(target) for _, target in pairs}
    for _, target in pairs:
        assert target.is_file() and not target.is_symlink()
        assert target.read_bytes() != (before[str(target)][-1] if str(target) in before else None)

    names = [str(path) for pair in pairs for path in pair]
    assert offer["writes"] == names[:2 * len(writes)]
    assert offer["also_writes"] == names[2 * len(writes):]
    assert offer["through_links"] == [
        {"path": str(path), "resolves_to": str(target)} for path, target in pairs
    ]
