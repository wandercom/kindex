"""Offline contracts for generated Git hooks and commit ingestion."""

import os
import subprocess
from unittest.mock import Mock, patch

import pytest

from kindex.adapters import git_hooks
from kindex.config import Config


@pytest.fixture
def repo(tmp_path, monkeypatch):
    root = tmp_path / "sample project"
    (root / ".git" / "hooks").mkdir(parents=True)
    commands = tmp_path / "bin"
    commands.mkdir()
    git = commands / "git"
    git.write_text("""#!/bin/sh
printf '%s\\000' "$#" "$@" >> git-calls
case "$*" in
    "rev-parse --show-toplevel") pwd ;;
    "log -1 --pretty=%B") printf 'Sample subject\\n\\nSample body\\n' ;;
    "log -1 --pretty=%H") echo abcdef12 ;;
    "log -1 --pretty=%an") echo 'Sample Author' ;;
    *) exit 1 ;;
esac
""")
    kin = commands / "kin"
    kin.write_text(r"""#!/bin/sh
printf '%s\000' "$#" "$@" >> calls
case "$1" in
    policy) exit "${POLICY_EXIT:-0}" ;;
    add|status) exit 9 ;;
    *) exit 1 ;;
esac
""")
    git.chmod(0o755)
    kin.chmod(0o755)
    monkeypatch.setattr(git_hooks, "_find_kin", lambda: "kin")
    return root


def read_calls(path):
    # Each call starts with its argument count so empty arguments survive.
    fields = path.read_bytes().decode().split("\0")
    assert fields.pop() == ""
    tokens = iter(fields)
    invocations = []
    for count in tokens:
        invocations.append([next(tokens) for _ in range(int(count))])
    return invocations


def run_hook(repo, name, policy_exit=0, *, expected_git=()):
    hook = repo / ".git" / "hooks" / name
    assert os.access(hook, os.X_OK)
    calls = repo / "calls"
    calls.write_bytes(b"")
    git_calls = repo / "git-calls"
    git_calls.write_bytes(b"")
    result = subprocess.run(
        [str(hook)], cwd=repo, timeout=5,
        env={"PATH": str(repo.parent / "bin"), "POLICY_EXIT": str(policy_exit)},
    )
    assert read_calls(git_calls) == list(expected_git)
    return result.returncode, read_calls(calls)


def test_recorder_preserves_empty_argument(repo):
    hook = repo / ".git" / "hooks" / "pre-push"
    hook.write_text('#!/bin/sh\nkin status --trigger pre-push "" || true\n')
    hook.chmod(0o755)
    assert run_hook(repo, "pre-push") == (0, [["status", "--trigger", "pre-push", ""]])


@pytest.mark.parametrize("existing", [False, True])
def test_policy_hooks(repo, existing):
    if existing:
        (repo / "events").touch()
        for name in ("pre-commit", "pre-push"):
            (repo / ".git" / "hooks" / name).write_text(
                f"#!/bin/sh\necho {name} >> events\n"
            )
    git_hooks.install_hooks(repo, Config(data_dir=str(repo.parent)))

    project_query = [["rev-parse", "--show-toplevel"]]
    for attempt, policy_exit in enumerate((0, 17), start=1):
        code, args = run_hook(repo, "pre-commit", policy_exit, expected_git=project_query)
        assert code == policy_exit
        assert args == [
            ["policy", "check", "--event", "pre-commit", "--project-path", str(repo)]
        ]
        if existing:
            assert (repo / "events").read_text() == "pre-commit\n" * attempt

    code, args = run_hook(repo, "pre-push", expected_git=project_query)
    if existing:
        assert (repo / "events").read_text() == "pre-commit\npre-commit\npre-push\n"
    assert code == 0
    assert args == [
        ["policy", "check", "--event", "pre-push", "--project-path", str(repo)],
        ["status", "--trigger", "pre-push"],
    ]


@pytest.mark.parametrize("existing", [False, True])
def test_post_commit_records_best_effort_and_preserves_user_commands(repo, existing):
    hook = repo / ".git" / "hooks" / "post-commit"
    original = "#!/bin/sh\necho before >> events\n"
    if existing:
        hook.write_text(original)
    git_hooks.install_hooks(repo, Config(data_dir=str(repo.parent)))

    code, args = run_hook(repo, "post-commit", expected_git=[
        ["log", "-1", "--pretty=%B"],
        ["log", "-1", "--pretty=%H"],
        ["log", "-1", "--pretty=%an"],
    ])
    assert code == 0
    assert args == [["add", "Sample subject\n\nSample body", "--type", "session"]]

    if existing:
        assert hook.read_text().startswith(original)
        assert (repo / "events").read_text() == "before\n"
        # A blank line ends the appended section.
        with hook.open("a") as stream:
            stream.write("\necho after >> events\n")
        git_hooks.uninstall_hooks(repo)
        assert [line for line in hook.read_text().splitlines() if line.strip()] == [
            "#!/bin/sh", "echo before >> events", "echo after >> events",
        ]
        assert run_hook(repo, "post-commit") == (0, [])
        assert (repo / "events").read_text() == "before\nbefore\nafter\n"


def test_refusal_precedes_git_and_store_access(tmp_path):
    store = Mock(config=Config(data_dir=str(tmp_path)))
    with patch("kindex.project_store.content_indexing_refusal", return_value="blocked") as check:
        with patch.object(git_hooks.subprocess, "run") as run:
            with pytest.raises(ValueError, match="^blocked$"):
                git_hooks.ingest_recent_commits(store, tmp_path)
    check.assert_called_once_with(store.config, source_paths=(tmp_path,))
    run.assert_not_called()
    assert store.mock_calls == []


def assert_git_log(run, tmp_path, limit):
    run.assert_called_once()
    assert run.call_args.args[0] == [
        "git", "-C", str(tmp_path.resolve()), "log", f"--max-count={limit}",
        "--pretty=format:%H|%s|%an|%aI",
    ]


@pytest.mark.parametrize("limit", [1, 20])
def test_git_log_uses_requested_limit(tmp_path, limit):
    store = Mock(config=Config(data_dir=str(tmp_path)))
    result = subprocess.CompletedProcess(["git"], 0, stdout="")
    with patch("kindex.project_store.content_indexing_refusal", return_value=None):
        with patch.object(git_hooks.subprocess, "run", return_value=result) as run:
            git_hooks.ingest_recent_commits(store, tmp_path, limit=limit)
    assert_git_log(run, tmp_path, limit)


def test_commit_limit_and_title_boundary(tmp_path):
    store = Mock(config=Config(data_dir=str(tmp_path)))
    store.get_node.return_value = None
    subjects = ["a" * 79, "b" * 80, "c" * 80 + "d"]
    output = "\n".join(
        f"{i:08x}|{subject}|Sample Author|2025-01-01T00:00:00Z"
        for i, subject in enumerate(subjects, 1)
    )
    result = subprocess.CompletedProcess(["git"], 0, stdout=output)
    with patch("kindex.project_store.content_indexing_refusal", return_value=None):
        with patch.object(git_hooks.subprocess, "run", return_value=result) as run:
            assert git_hooks.ingest_recent_commits(store, tmp_path, limit=3) == 3
    assert_git_log(run, tmp_path, 3)
    titles = [call.kwargs["title"] for call in store.add_node.call_args_list]
    assert titles == [subjects[0], subjects[1], "c" * 80]
