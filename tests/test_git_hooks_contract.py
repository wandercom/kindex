"""Offline contracts for generated Git hooks and commit ingestion."""

import stat
import subprocess
from unittest.mock import Mock, patch

import pytest

from kindex.adapters import git_hooks
from kindex.config import Config
from kindex.store import Store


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
    "rev-parse --show-toplevel") echo "$PWD/reported root" ;;
    "log -1 --pretty=%B") printf '%s\\n' 'Sample subject' '' 'Sample body * "$value"' 'Last line' ;;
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
    add) echo recorded >> events; exit 9 ;;
    status) exit 9 ;;
    *) exit 1 ;;
esac
""")
    git.chmod(0o755)
    kin.chmod(0o755)
    # Force command lookup through the child PATH even if kin is installed.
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
    assert hook.stat().st_mode & stat.S_IXUSR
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


@pytest.fixture(params=[False, True], ids=["new", "appended"])
def policy_repo(repo, request):
    existing = request.param
    if existing:
        for name in ("pre-commit", "pre-push"):
            hook = repo / ".git" / "hooks" / name
            hook.write_text(f"#!/bin/sh\necho {name} >> events\n")
            hook.chmod(0o644)
    git_hooks.install_hooks(repo, Config(data_dir=str(repo.parent)))
    return repo, existing


@pytest.mark.parametrize("policy_exit", [0, 17, 1])
def test_pre_commit_propagates_policy_exit(policy_repo, policy_exit):
    repo, existing = policy_repo
    code, args = run_hook(
        repo, "pre-commit", policy_exit, expected_git=[["rev-parse", "--show-toplevel"]]
    )
    assert code == policy_exit
    assert args == [
        ["policy", "check", "--event", "pre-commit", "--project-path", str(repo / "reported root")]
    ]
    if existing:
        assert (repo / "events").read_text() == "pre-commit\n"


def test_pre_push_tolerates_status_failure(policy_repo):
    repo, existing = policy_repo
    code, args = run_hook(repo, "pre-push", expected_git=[["rev-parse", "--show-toplevel"]])
    assert code == 0
    assert args == [
        ["policy", "check", "--event", "pre-push", "--project-path", str(repo / "reported root")],
        ["status", "--trigger", "pre-push"],
    ]
    if existing:
        assert (repo / "events").read_text() == "pre-push\n"


@pytest.mark.parametrize("existing", [False, True])
def test_post_commit_records_best_effort_and_preserves_user_commands(repo, existing):
    hook = repo / ".git" / "hooks" / "post-commit"
    original = "#!/bin/sh\necho first >> events\necho second >> events\n"
    if existing:
        hook.write_text(original)
        hook.chmod(0o644)
    git_hooks.install_hooks(repo, Config(data_dir=str(repo.parent)))

    code, args = run_hook(repo, "post-commit", expected_git=[
        ["log", "-1", "--pretty=%B"],
        ["log", "-1", "--pretty=%H"],
        ["log", "-1", "--pretty=%an"],
    ])
    assert code == 0
    assert args == [["add", 'Sample subject\n\nSample body * "$value"\nLast line', "--type", "session"]]

    if existing:
        assert hook.read_text().startswith(original)
        assert (repo / "events").read_text() == "first\nsecond\nrecorded\n"
        # A blank line ends the appended section.
        with hook.open("a") as stream:
            stream.write("\necho after >> events\n")
        git_hooks.uninstall_hooks(repo)
        assert [line for line in hook.read_text().splitlines() if line.strip()] == [
            "#!/bin/sh", "echo first >> events", "echo second >> events", "echo after >> events",
        ]
        assert run_hook(repo, "post-commit") == (0, [])
        assert (repo / "events").read_text() == "first\nsecond\nrecorded\nfirst\nsecond\nafter\n"


def test_refusal_precedes_git_and_store_access(tmp_path):
    store = Mock(config=Config(data_dir=str(tmp_path)))
    with patch("kindex.project_store.content_indexing_refusal", return_value="blocked") as check:
        with patch("subprocess.run") as run:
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
        with patch("subprocess.run", return_value=result) as run:
            git_hooks.ingest_recent_commits(store, tmp_path, limit=limit)
    assert_git_log(run, tmp_path, limit)


def test_commit_limit_and_title_boundary(tmp_path):
    subjects = ["a" * 78 + "x", "b" * 79 + "y", "c" * 79 + "zd"]
    output = "\n".join(
        f"{i:08x}|{subject}|Sample Author|2025-01-01T00:00:00Z"
        for i, subject in enumerate(subjects, 1)
    )
    result = subprocess.CompletedProcess(["git"], 0, stdout=output)
    store = Store(Config(data_dir=str(tmp_path)))
    try:
        with patch("kindex.project_store.content_indexing_refusal", return_value=None):
            with patch("subprocess.run", return_value=result) as run:
                assert git_hooks.ingest_recent_commits(store, tmp_path, limit=3) == 3
        assert_git_log(run, tmp_path, 3)
        titles = [store.get_node(f"commit-{i:08x}")["title"] for i in range(1, 4)]
        assert titles == [subjects[0], subjects[1], "c" * 79 + "z"]
    finally:
        store.close()
