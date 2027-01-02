"""Exercise the release hook against a private Git index and working tree."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


HOOK = Path(__file__).resolve().parents[1] / "scripts/sync-version.sh"
LAUNCHER = "scripts/claude-plugin/kin-mcp"
OLD = "1.2.3"
VERSION = "4.5.6"
MIXED = """@_tool()
def create_item(): pass

@_readonly_query_tool()
def list_items(): pass

@_readonly_query_tool
def get_item(): pass

@mcp.tool()
def remove_item(): pass

@_tool_extra()
@mcpxtool()
# @_tool()
def example(): pass
"""


def release_files(version, count):
    manifest = f'{{"version": "{version}"}}\n'
    return {
        "README.md": f"![v{version}](badge/version-{version}-blue)\n",
        "docs/index.html": f"<b>v{version}</b> <span>{count} MCP Tools</span>\n",
        "src/kindex/__init__.py": f'__version__ = "{version}"\n',
        "server.json": f'{{"version": "{version}", "packages": [{{"version": "{version}"}}]}}\n',
        "docs/.well-known/mcp/server-card.json": manifest,
        ".claude-plugin/plugin.json": manifest,
        "src/kindex/claude_modern/.claude-plugin/plugin.json": manifest,
        "src/kindex/claude_crib/.claude-plugin/plugin.json": manifest,
        LAUNCHER: f"#!/bin/sh\nexec uvx --from 'kindex[mcp]=={version}' kin-mcp \"$@\"\n",
    }


class TestSyncVersion(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="release: test $unset ")
        self.addCleanup(tmp.cleanup)
        self.repo = Path(tmp.name).resolve()
        self.env = {
            "HOME": str(self.repo),
            "PATH": os.environ["PATH"],
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_ATTR_NOSYSTEM": "1",
            "TMPDIR": str(self.repo),
        }
        self.git("init", "-q")

    def git(self, *args):
        return subprocess.check_output(
            ["git", *args], cwd=self.repo, env=self.env, timeout=10
        )

    def prepare(self, tools, heading):
        files = {
            **release_files(OLD, 97),
            "pyproject.toml": f'[project]\nversion = "{VERSION}"\n',
            "src/kindex/mcp_server.py": tools,
            "CHANGELOG.md": f"# Changes\n\n## [{heading}] - 2099-01-01\n",
        }
        for name, content in files.items():
            path = self.repo / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content.encode())
        (self.repo / LAUNCHER).chmod(0o755)
        shutil.copyfile(HOOK, self.repo / "scripts/sync-version.sh")
        self.git("add", ".")
        # git add -u picks up tracked edits, while git add . also stages new files.
        with (self.repo / "CHANGELOG.md").open("ab") as changelog:
            changelog.write(b"\n- Draft release note\n")
        (self.repo / "notes.txt").write_bytes(b"Local notes\n")
        return self.git("write-tree").decode().strip()

    def sync(self):
        return subprocess.run(
            ["bash", "scripts/sync-version.sh"], cwd=self.repo, env=self.env,
            capture_output=True, text=True, timeout=60,
        )

    def check_release(self, baseline, count):
        done = self.sync()
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn(f"sync-version: v{VERSION} | {count} MCP tools", done.stdout.splitlines())
        expected = release_files(VERSION, count)
        staged = self.git("diff", "--cached", "--name-only", baseline)
        self.assertCountEqual(staged.decode().splitlines(), expected.keys())
        for name, content in expected.items():
            with self.subTest(file=name):
                self.assertEqual((self.repo / name).read_bytes(), content.encode())
                self.assertEqual(self.git("show", f":{name}"), content.encode())
        self.check_launcher_mode()
        return done

    def check_launcher_mode(self):
        self.assertTrue((self.repo / LAUNCHER).stat().st_mode & 0o100)
        self.assertEqual(self.git("ls-files", "--stage", LAUNCHER).split()[0], b"100755")

    def test_mixed_tools_and_matching_changelog(self):
        baseline = self.prepare(MIXED, VERSION)
        done = self.check_release(baseline, 4)
        self.assertNotIn("changelog", (done.stdout + done.stderr).lower())

    def test_zero_tools_and_missing_changelog_entry(self):
        baseline = self.prepare("# No tools registered\n", OLD)
        done = self.check_release(baseline, 0)
        self.assertIn(f"CHANGELOG.md has no '## [{VERSION}]' entry", done.stderr)

    def test_final_rewrite_failure_discards_partial_output(self):
        self.prepare(MIXED, VERSION)
        launcher = self.repo / LAUNCHER
        # Distinguish preserving the worktree from restoring the index over it.
        staged = self.git("show", f":{LAUNCHER}")
        launcher.write_bytes(staged + b"# Local edit\n")
        original = launcher.read_bytes()
        # Bash sources this file directly, even on noexec mounts or paths containing colons.
        shim = self.repo / "inject.bash"
        shim.write_text(
            """sed() {
    local arg
    for arg in "$@"; do
        if [[ "$arg" == "$FAIL_FILE" ]]; then
            echo "partial output"
            return 42
        fi
    done
    command sed "$@"
}
"""
        )
        # Bash expands BASH_ENV. Use the hook's cwd to keep TMPDIR out of that expansion.
        self.env.update(BASH_ENV=f"./{shim.name}", FAIL_FILE=str(launcher))

        def fixture_paths():
            return {p for p in self.repo.rglob("*") if ".git" not in p.relative_to(self.repo).parts}

        before = fixture_paths()
        done = self.sync()
        self.assertNotEqual(done.returncode, 0)
        self.assertEqual(done.stderr, f"sync-version: could not update {launcher}\n")
        self.check_launcher_mode()
        self.assertEqual(launcher.read_bytes(), original)
        self.assertEqual(self.git("show", f":{LAUNCHER}"), staged)
        self.assertEqual(fixture_paths(), before)
