"""Findings 1 and 13: neither `kin attach` mode starts another program.

Authority: normative (rulings R1, R13; docs/attach.md "runs no program").
User expectation: a read-only report must not execute anything on the machine,
least of all `git`, wherever it is run from. Observation: a recording `git` is
first on PATH (so any attempt to run one is seen, which an empty PATH cannot
show), and an audit hook loaded into the child records every program the Python
process itself starts. Falsifier: configuration resolution that runs
`git rev-parse` (the reported fault) turns every test here red.
"""

import pytest

from test_attach_review141_helpers_independent import (
    NOW, attach, audit_dir, box, ok_json, recording_git)  # noqa: F401


def _work_tree(root):
    work = root / "work-tree"
    (work / ".git" / "refs").mkdir(parents=True)
    (work / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    return work


def _plain(root):
    plain = root / "plain-dir"
    plain.mkdir()
    return plain


@pytest.mark.parametrize("mode", ["check", "plan"])
@pytest.mark.parametrize("where", ["work-tree", "plain"])
@pytest.mark.parametrize("with_config", [False, True])
def test_no_program_is_started_in_either_mode_inside_or_outside_a_work_tree(
    box, mode, where, with_config,
):
    git_log = box.root / "git-calls.log"
    spawn_log = box.root / "spawns.log"
    loaded = box.root / "hook-loaded.txt"
    cwd = _work_tree(box.root) if where == "work-tree" else _plain(box.root)
    env = box.env(
        PATH=str(recording_git(box.root, git_log)),
        PYTHONPATH=str(audit_dir(box.root)),
        ATTACH141_SPAWN_LOG=str(spawn_log),
        ATTACH141_LOADED_MARK=str(loaded),
    )
    args = ["--" + mode, "--now", NOW]
    if with_config:
        config = box.root / "settings.yaml"
        config.write_text("codex_dir: " + str(box.home / "elsewhere") + "\n", encoding="utf-8")
        args += ["--config", str(config)]

    result = attach(box, *args, cwd=cwd, env=env)

    ok_json(result, mode)
    # The audit hook must have been imported by the process that ran the command;
    # otherwise an empty spawn log proves nothing.
    assert loaded.read_text().startswith("loaded pid "), "audit hook did not load"
    assert not git_log.exists(), "git was run: " + git_log.read_text()
    assert not spawn_log.exists(), "a program was started: " + spawn_log.read_text()


def test_harness_directories_still_come_from_config_file_then_users_own_config_then_defaults(box):
    """Guard (R1): subprocess-free resolution keeps the same three sources."""
    def codex_mcp_path():
        data = ok_json(attach(box, "--check", "--now", NOW, *extra), "check")
        row = next(h for h in data["harnesses"] if h["harness"] == "codex")
        return row["mcp"]["paths"]

    extra = []
    assert codex_mcp_path() == [str(box.home / ".codex" / "config.toml")]

    user = box.home / ".config" / "kindex" / "kin.yaml"
    user.parent.mkdir(parents=True)
    user.write_text("codex_dir: " + str(box.home / "from-user") + "\n", encoding="utf-8")
    assert codex_mcp_path() == [str(box.home / "from-user" / "config.toml")]

    explicit = box.root / "explicit.yaml"
    explicit.write_text("codex_dir: " + str(box.home / "from-file") + "\n", encoding="utf-8")
    extra = ["--config", str(explicit)]
    assert codex_mcp_path() == [str(box.home / "from-file" / "config.toml")]
