"""Git hooks adapter — capture commits and surface constraints on push."""

import json
import os
import re
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

from .base import AdapterMeta, AdapterOption, IngestResult
from ..privacy import redacting_print as print

if TYPE_CHECKING:
    from ..store import Store
    from ..config import Config


def install_hooks(repo_path: str | Path, config: "Config") -> list[str]:
    """Install Kindex git hooks in a repository.

    Installs:
    - pre-commit: enforces opt-in project work policy from .kin/config
    - post-commit: records the commit as a knowledge node
    - pre-push: enforces opt-in project policy and surfaces constraints

    Returns list of actions taken.
    """
    repo_path = Path(repo_path)
    hooks_dir = repo_path / ".git" / "hooks"
    if not hooks_dir.exists():
        return ["Error: not a git repository"]

    actions = []
    kin_path = _find_kin()

    # pre-commit hook
    pre_commit = hooks_dir / "pre-commit"
    pre_commit_content = f'''#!/bin/sh
# Kindex: enforce opt-in project policy before commit
{kin_path} policy check --event pre-commit --project-path "$(git rev-parse --show-toplevel)" 2>&1
'''

    if pre_commit.exists():
        existing = pre_commit.read_text(encoding="utf-8")
        if "kin policy check" in existing:
            actions.append("pre-commit hook already has Kindex policy integration")
        else:
            with open(pre_commit, "a", encoding="utf-8") as f:
                f.write("\n# --- Kindex integration ---\n")
                f.write(pre_commit_content.split("\n", 1)[1])
            pre_commit.chmod(0o755)
            actions.append("Appended Kindex to existing pre-commit hook")
    else:
        pre_commit.write_text(pre_commit_content, encoding="utf-8")
        pre_commit.chmod(0o755)
        actions.append("Created pre-commit hook")

    # post-commit hook
    post_commit = hooks_dir / "post-commit"
    post_commit_content = f'''#!/bin/sh
# Kindex: record commit as knowledge
COMMIT_MSG=$(git log -1 --pretty=%B)
COMMIT_SHA=$(git log -1 --pretty=%H)
AUTHOR=$(git log -1 --pretty=%an)
{kin_path} add "$COMMIT_MSG" --type session 2>/dev/null || true
'''

    if post_commit.exists():
        existing = post_commit.read_text(encoding="utf-8")
        if "kindex" in existing.lower() or "kin add" in existing:
            actions.append("post-commit hook already has Kindex integration")
        else:
            # Append to existing hook
            with open(post_commit, "a", encoding="utf-8") as f:
                f.write("\n# --- Kindex integration ---\n")
                f.write(post_commit_content.split("\n", 1)[1])  # Skip shebang
            post_commit.chmod(0o755)
            actions.append("Appended Kindex to existing post-commit hook")
    else:
        post_commit.write_text(post_commit_content, encoding="utf-8")
        post_commit.chmod(0o755)
        actions.append("Created post-commit hook")

    # pre-push hook
    pre_push = hooks_dir / "pre-push"
    pre_push_content = f'''#!/bin/sh
# Kindex: enforce opt-in project policy and surface constraints before push
{kin_path} policy check --event pre-push --project-path "$(git rev-parse --show-toplevel)" 2>&1
{kin_path} status --trigger pre-push 2>/dev/null || true
'''

    if pre_push.exists():
        existing = pre_push.read_text(encoding="utf-8")
        if "kin policy check" in existing:
            actions.append("pre-push hook already has Kindex integration")
        else:
            with open(pre_push, "a", encoding="utf-8") as f:
                f.write("\n# --- Kindex integration ---\n")
                f.write(pre_push_content.split("\n", 1)[1])
            pre_push.chmod(0o755)
            actions.append("Appended Kindex to existing pre-push hook")
    else:
        pre_push.write_text(pre_push_content, encoding="utf-8")
        pre_push.chmod(0o755)
        actions.append("Created pre-push hook")

    return actions


def uninstall_hooks(repo_path: str | Path) -> list[str]:
    """Remove Kindex git hooks from a repository."""
    # Just removes the Kindex sections, not the whole hook file
    repo_path = Path(repo_path)
    hooks_dir = repo_path / ".git" / "hooks"
    actions = []

    for hook_name in ["pre-commit", "post-commit", "pre-push"]:
        hook_path = hooks_dir / hook_name
        if hook_path.exists():
            content = hook_path.read_text(encoding="utf-8")
            if "Kindex" in content:
                # Remove Kindex section
                lines = content.split("\n")
                filtered = []
                skip = False
                for line in lines:
                    if "--- Kindex integration ---" in line:
                        skip = True
                        continue
                    if skip and line.strip() == "":
                        skip = False
                        continue
                    if not skip:
                        filtered.append(line)

                new_content = "\n".join(filtered)
                if new_content.strip() == "#!/bin/sh":
                    hook_path.unlink()
                    actions.append(f"Removed {hook_name} hook (was only Kindex)")
                else:
                    hook_path.write_text(new_content, encoding="utf-8")
                    actions.append(f"Removed Kindex section from {hook_name}")

    if not actions:
        actions.append("No Kindex hooks found")

    return actions


def _commit_cutoff(since: str) -> int:
    """First eligible Git second, with date-only cutoffs at local midnight."""
    from dateutil.parser import isoparse

    instant = isoparse(since)
    seconds = int(instant.replace(microsecond=0).timestamp())
    # Git stores whole seconds. Only check the text for fractions lost beyond
    # six decimal places (.000000001). A comma or dot can also precede HHMMSS.
    if instant.microsecond or re.search(r"[.,]0{6,}[1-9]", since):
        seconds += 1
    return max(0, seconds)


def ingest_recent_commits(store: "Store", repo_path: str | Path = ".",
                          limit: int = 20, verbose: bool = False,
                          *, since: str | None = None) -> int:
    """Ingest up to ``limit`` local Git commits matching the optional date cutoff."""
    from ..project_store import content_indexing_refusal
    reason = content_indexing_refusal(store.config, source_paths=(repo_path,))
    if reason:
        raise ValueError(reason)
    repo_path = Path(repo_path).resolve()

    # Request UTF-8 for this Git subprocess without changing the ordinary
    # log invocation or discarding options inherited from a parent git -c.
    env = os.environ.copy()
    env["GIT_CONFIG_PARAMETERS"] = (
        env.get("GIT_CONFIG_PARAMETERS", "") + " 'i18n.logOutputEncoding=UTF-8'"
    ).lstrip()

    def read_git(*args: str, stdin: bytes | None = None) -> list[str] | None:
        try:
            result = subprocess.run(
                ["git", "-C", str(repo_path), *args],
                env=env, input=stdin, capture_output=True, timeout=10,
            )
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return []
        if result.returncode != 0:
            # Distinguish a rejected command from a successful empty log.
            return None
        # Text mode would translate literal carriage returns in subjects.
        output = result.stdout
        if isinstance(output, bytes):
            output = output.decode("utf-8")
        return output.split("\n")

    since = (since or "").strip()
    cutoff = _commit_cutoff(since) if since else None
    # Ordinary --since can stop at a backdated tip and miss newer ancestors.
    date_filter = [f"--since-as-filter=@{cutoff} +0000"] if cutoff is not None else []
    lines = read_git(
        "log", *date_filter, f"--max-count={limit}", "--pretty=format:%H|%s|%an|%aI"
    )
    revisions = [line.split("|", 4) for line in lines or ()]
    shas = []
    if lines is None and cutoff is not None:
        # Git before 2.37 lacks --since-as-filter. Walk committer timestamps
        # in revision order and fetch details only for the selected IDs.
        for row in read_git("rev-list", "--timestamp", "HEAD") or ():
            if len(shas) == limit:
                break
            timestamp, _, sha = row.partition(" ")
            if sha and int(timestamp) >= cutoff:
                shas.append(sha)
    elif any(len(parts) > 4 for parts in revisions):
        # Both subject and author may contain pipes. Read the selected objects
        # by ID in log order, so advancing HEAD cannot displace a commit.
        shas = [parts[0] for parts in revisions if len(parts) >= 4]
    if shas:
        lines = read_git(
            "show", "--no-patch", "--no-walk=unsorted", "--stdin",
            "--pretty=format:%H%x00%s%x00%an%x00%aI",
            stdin="\n".join(shas).encode("ascii"),
        )
        revisions = [line.split("\0") for line in lines or ()]
        if [parts[0] for parts in revisions if len(parts) == 4] != shas:
            return 0

    count = 0
    repo_name = repo_path.name

    for parts in revisions:
        if len(parts) != 4:
            continue

        sha, subject, author, date = parts
        node_id = f"commit-{sha[:8]}"

        if store.get_node(node_id):
            continue

        store.add_node(
            node_id=node_id,
            title=subject[:80],
            content="",
            node_type="session",
            domains=[repo_name.lower()],
            prov_who=[author.lower().replace(" ", "-")],
            prov_when=date,
            prov_source=f"{repo_path}@{sha[:8]}",
            prov_activity="git-commit-ingest",
            extra={"sha": sha, "repo": str(repo_path)},
        )
        count += 1
        if verbose:
            print(f"  Commit: {subject[:60]}")

    return count


def _find_kin() -> str:
    """Find the kin executable."""
    result = subprocess.run(["which", "kin"], capture_output=True, text=True, timeout=5)
    if result.returncode == 0:
        return result.stdout.strip()
    import sys
    return f"{sys.executable} -m kindex.cli"


# ── Adapter protocol wrapper ────────────────────────────────────────


class CommitsAdapter:
    meta = AdapterMeta(
        name="commits",
        description="Ingest recent commits from a local git repository",
        options=[
            AdapterOption("repo_path", "Local repository path", default="."),
        ],
    )

    def is_available(self) -> bool:
        try:
            result = subprocess.run(
                ["git", "--version"], capture_output=True, text=True, timeout=5
            )
            return result.returncode == 0
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return False

    def ingest(self, store, *, limit=50, since=None, verbose=False, **kwargs):
        repo_path = kwargs.get("repo_path", ".")
        created = ingest_recent_commits(
            store, repo_path=repo_path, limit=limit, since=since, verbose=verbose
        )
        return IngestResult(created=created)


adapter = CommitsAdapter()
