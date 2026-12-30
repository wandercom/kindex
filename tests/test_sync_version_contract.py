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
@_readonly_query_tool()
@_readonly_query_tool
@mcp.tool()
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
        LAUNCHER: f"exec uvx --from 'kindex[mcp]=={version}' kin-mcp \"$@\"\n",
    }


class TestSyncVersion(unittest.TestCase):
    def setUp(self):
        # Keep the path separator in the fixture to catch absolute PATH entries.
        tmp = tempfile.TemporaryDirectory(prefix="sync:version-")
        self.addCleanup(tmp.cleanup)
        self.repo = Path(tmp.name).resolve()
        self.env = {"HOME": str(self.repo), "PATH": os.environ["PATH"]}
        self.git("init", "-q")

    def git(self, *args):
        return subprocess.check_output(
            ["git", *args], cwd=self.repo, env=self.env, text=True, timeout=10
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
            path.write_text(content)
        (self.repo / LAUNCHER).chmod(0o755)
        shutil.copyfile(HOOK, self.repo / "scripts/sync-version.sh")
        self.git("add", ".")
        return self.git("write-tree").strip()

    def sync(self):
        return subprocess.run(
            ["bash", "scripts/sync-version.sh"], cwd=self.repo, env=self.env,
            capture_output=True, text=True, timeout=60,
        )

    def check_release(self, baseline, count):
        done = self.sync()
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn(f"sync-version: v{VERSION} | {count} MCP tools\n", done.stdout)
        expected = release_files(VERSION, count)
        staged = self.git("diff", "--cached", "--name-only", baseline)
        self.assertCountEqual(staged.splitlines(), expected.keys())
        for name, content in expected.items():
            with self.subTest(file=name):
                self.assertEqual((self.repo / name).read_text(), content)
                self.assertEqual(self.git("show", f":{name}"), content)
        return done

    def test_mixed_tools_and_matching_changelog(self):
        baseline = self.prepare(MIXED, VERSION)
        done = self.check_release(baseline, 4)
        self.assertNotIn("CHANGELOG.md", done.stderr)

    def test_zero_tools_and_missing_changelog_entry(self):
        baseline = self.prepare("# No tools registered\n", OLD)
        done = self.check_release(baseline, 0)
        self.assertIn(f"CHANGELOG.md has no '## [{VERSION}]' entry", done.stderr)

    def test_final_rewrite_failure_discards_partial_output(self):
        self.prepare(MIXED, VERSION)
        launcher = self.repo / LAUNCHER
        original = launcher.read_bytes()
        # Delegate every earlier substitution to the system sed.
        shim = self.repo / "bin" / "sed"
        shim.parent.mkdir()
        shim.write_text(
            '#!/bin/sh\n'
            'if [ "$3" = "$FAIL_FILE" ]; then\n'
            '    echo "partial output"\n'
            '    exit 42\n'
            'fi\n'
            'exec "$REAL_SED" "$@"\n'
        )
        shim.chmod(0o755)
        self.env.update(
            FAIL_FILE=str(launcher), REAL_SED=shutil.which("sed"),
            # sync() runs at the fixture root, whose absolute path can contain ':'.
            PATH=f"./bin{os.pathsep}{self.env['PATH']}",
        )
        done = self.sync()
        self.assertNotEqual(done.returncode, 0)
        self.assertIn(f"sync-version: could not update {launcher}", done.stderr)
        self.assertEqual(launcher.read_bytes(), original)
        self.assertEqual(self.git("show", f":{LAUNCHER}").encode(), original)
        self.assertEqual(list(launcher.parent.iterdir()), [launcher])
