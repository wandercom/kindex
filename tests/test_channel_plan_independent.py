import concurrent.futures
import hashlib
import json
import os
import pathlib
import runpy
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

SCRIPT = pathlib.Path(__file__).resolve().parents[1] / "src/kindex/channel_plan.py"
# Run the standalone CLI with only manifest lookups affected.
LOOKUP_FAILURE = """
import errno
import os
from pathlib import Path
import runpy
import sys

fail_at = int(sys.argv[1])
sys.argv = sys.argv[2:]
manifest = Path(sys.argv[2])
real_lstat = os.lstat
lookups = 0

def lookup(path, *args, **kwargs):
    global lookups
    if Path(path) != manifest:
        return real_lstat(path, *args, **kwargs)
    lookups += 1
    print(f"lookup {lookups}", file=sys.stderr)
    if lookups < fail_at:
        # Simulate absence before locking so the locked check runs.
        raise FileNotFoundError(errno.ENOENT, "No such file")
    raise OSError(errno.EIO, "I/O error")

os.lstat = lookup
runpy.run_path(sys.argv[0], run_name="__main__")
"""

FCHMOD_FAILURE = """
import errno
import runpy
import sys
from unittest.mock import patch

sys.argv = sys.argv[1:]
with patch("os.fchmod", side_effect=OSError(errno.EIO, "I/O error")):
    runpy.run_path(sys.argv[0], run_name="__main__")
"""

KEYS = {
    "schema",
    "status",
    "operation",
    "manifestDigest",
    "manifest",
    "authority",
    "graphEffects",
    "externalEffects",
}
MKEY = {"schema", "status", "workspace", "generation", "records"}
RKEY = {
    "scopeKind",
    "scopeId",
    "kind",
    "id",
    "label",
    "sourceRef",
    "classification",
    "version",
    "active",
}


def digest(obj):
    return hashlib.sha256(
        json.dumps(
            obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode()
    ).hexdigest()


class Oracle(unittest.TestCase):
    def setUp(self):
        self.umask = -1
        self.tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.tmp.name).resolve()
        os.chmod(self.root, 0o700)
        self.file = self.root / "channel-plan.json"
        self.home = self.root / "home"
        self.home.mkdir(mode=0o700)

    def tearDown(self):
        self.tmp.cleanup()

    def call(self, *a, path=None, fail_at=None, fail_fchmod=False):
        command = [sys.executable, str(SCRIPT), "--file", str(path or self.file), *a]
        if fail_at is not None:
            command[1:1] = ["-c", LOOKUP_FAILURE, str(fail_at)]
        if fail_fchmod:
            command[1:1] = ["-c", FCHMOD_FAILURE]
        # Independent macOS receipt enforces OS network denial; other runners prove behavior only.
        if sys.platform == "darwin" and pathlib.Path("/usr/bin/sandbox-exec").is_file():
            command = [
                "/usr/bin/sandbox-exec",
                "-p",
                "(version 1)(allow default)(deny network*)",
                *command,
            ]
        return subprocess.run(
            command,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            env={"HOME": str(self.home), "PATH": "/usr/bin:/bin"},
            cwd=self.root,
            umask=self.umask,
            timeout=10,
            check=False,
        )

    def ok(self, r, op, gen):
        self.assertEqual(r.returncode, 0, r.stderr.decode(errors="replace"))
        x = json.loads(r.stdout)
        self.assertEqual(set(x), KEYS)
        self.assertEqual(
            (
                x["schema"],
                x["status"],
                x["operation"],
                x["authority"],
                x["graphEffects"],
                x["externalEffects"],
            ),
            ("kindex-channel-plan-result/1", "draft", op, "none", 0, 0),
        )
        self.assertIs(type(x["graphEffects"]), int)
        self.assertIs(type(x["externalEffects"]), int)
        m = x["manifest"]
        self.assertEqual(set(m), MKEY)
        self.assertEqual(
            (m["schema"], m["status"], m["workspace"], m["generation"]),
            ("kindex-channel-plan/1", "draft", "fixture-workspace", gen),
        )
        for row in m["records"]:
            self.assertEqual(set(row), RKEY)
            self.assertIs(type(row["version"]), int)
            self.assertIs(type(row["active"]), bool)
        full = json.loads(self.file.read_bytes())
        self.assertEqual(x["manifestDigest"], digest(full))
        self.assertEqual(stat.S_IMODE(self.file.stat().st_mode), 0o600)
        return m

    def deny(self, r, before=None, marker=None):
        self.assertNotEqual(r.returncode, 0)
        self.assertEqual(r.stdout, b"")
        if marker:
            self.assertNotIn(marker, r.stderr)
        if before is not None:
            self.assertEqual(self.file.read_bytes(), before)

    def init(self):
        return self.ok(self.call("init", "--workspace", "fixture-workspace"), "init", 1)

    def create(
        self,
        gen,
        id="topic-a",
        scope="repo-a",
        label="Fixture label",
        source="source-a",
        classification="restricted",
    ):
        return self.call(
            "create",
            "--expected-generation",
            str(gen),
            "--scope-kind",
            "repo",
            "--scope-id",
            scope,
            "--kind",
            "topic",
            "--id",
            id,
            "--label",
            label,
            "--source-ref",
            source,
            "--classification",
            classification,
        )

    def edit(self, op, gen, ver, id="topic-a", scope="repo-a", label="Renamed"):
        args = [
            op,
            "--expected-generation",
            str(gen),
            "--scope-kind",
            "repo",
            "--scope-id",
            scope,
            "--id",
            id,
            "--expected-version",
            str(ver),
        ]
        if op == "rename":
            args += ["--label", label]
        return self.call(*args)

    def test_persisted_lifecycle_and_filtered_reads(self):
        self.assertEqual(self.init()["records"], [])
        a = self.ok(self.create(1), "create", 2)["records"][0]
        self.assertEqual(
            a,
            {
                "scopeKind": "repo",
                "scopeId": "repo-a",
                "kind": "topic",
                "id": "topic-a",
                "label": "Fixture label",
                "sourceRef": "source-a",
                "classification": "restricted",
                "version": 1,
                "active": True,
            },
        )
        b = self.ok(self.edit("rename", 2, 1), "rename", 3)["records"][0]
        self.assertEqual(b, {**a, "label": "Renamed", "version": 2})
        c = self.ok(self.edit("archive", 3, 2), "archive", 4)["records"][0]
        self.assertEqual(c, {**b, "version": 3, "active": False})
        before = self.file.read_bytes()
        files = set(self.root.iterdir())
        s = self.file.stat()
        self.assertEqual(self.ok(self.call("list"), "list", 4)["records"], [])
        self.assertEqual(
            self.ok(self.call("list", "--include-archived"), "list", 4)["records"], [c]
        )
        self.assertEqual(self.ok(self.call("export"), "export", 4)["records"], [c])
        self.assertEqual(self.file.read_bytes(), before)
        self.assertEqual(set(self.root.iterdir()), files)
        self.assertEqual(
            (self.file.stat().st_mtime_ns, self.file.stat().st_ino),
            (s.st_mtime_ns, s.st_ino),
        )
        self.deny(self.create(4), before)

    def check_init_lookup_error(self, fail_at):
        result = self.call("init", "--workspace", "first")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["manifest"]["generation"], 1)
        result = self.call(
            "create", "--expected-generation", "1", "--scope-kind", "channel",
            "--scope-id", "a", "--kind", "topic", "--id", "t", "--label", "Topic",
            "--source-ref", "source-a", "--classification", "restricted",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        before = self.file.read_bytes()
        self.assertEqual(json.loads(before)["generation"], 2)

        result = self.call("init", "--workspace", "second", fail_at=fail_at)
        self.deny(result, before)
        self.assertEqual(result.returncode, 1)
        self.assertEqual(
            result.stderr.splitlines(),
            [f"lookup {i}".encode() for i in range(1, fail_at + 1)]
            + [b"draft plan unavailable or invalid"],
        )

    def test_init_lookup_error_before_lock(self):
        self.check_init_lookup_error(1)

    def test_init_lookup_error_under_lock(self):
        self.check_init_lookup_error(2)

    def test_exact_cas_no_reset_or_scope_change(self):
        self.init()
        self.ok(self.create(1), "create", 2)
        before = self.file.read_bytes()
        for r in [
            self.call("init", "--workspace", "fixture-workspace"),
            self.create(1, "new"),
            self.create(2),
            self.edit("rename", 2, 9),
            self.edit("rename", 1, 1),
            self.edit("rename", 2, 1, scope="different"),
            self.edit("archive", 2, 1, id="absent"),
        ]:
            self.deny(r, before)
        self.ok(
            self.create(2, id="topic-a", scope="repo-b", classification="public"),
            "create",
            3,
        )
        rows = self.ok(self.call("export"), "export", 3)["records"]
        self.assertEqual(
            [(x["scopeId"], x["id"], x["classification"]) for x in rows],
            [("repo-a", "topic-a", "restricted"), ("repo-b", "topic-a", "public")],
        )
        self.assertEqual(rows[0]["sourceRef"], "source-a")

    def test_restrictive_umask_allows_next_writer(self):
        self.umask = 0o277
        self.init()
        lock = self.root / "channel-plan.lock"
        self.assertEqual(stat.S_IMODE(lock.stat().st_mode), 0o600)
        self.umask = 0o077
        self.ok(self.create(1), "create", 2)

    def test_correct_lock_mode_needs_no_fchmod(self):
        locked = runpy.run_path(str(SCRIPT))["locked"]
        previous = os.umask(0o077)
        try:
            with patch("os.fchmod", side_effect=PermissionError) as chmod:
                with locked(self.file):
                    chmod.assert_not_called()
        finally:
            os.umask(previous)

    def test_competing_lock_preserved_at_publication(self):
        locked = runpy.run_path(str(SCRIPT))["locked"]
        lock = self.root / "channel-plan.lock"
        link = os.link

        def publish(source, destination):
            self.assertEqual(stat.S_IMODE(os.stat(source).st_mode), 0o600)
            with lock.open("xb") as winner:
                winner.write(b"other writer")
                os.fchmod(winner.fileno(), 0o600)
            link(source, destination)

        with patch("os.link", side_effect=publish) as attempt:
            with locked(self.file):
                attempt.assert_called_once()
                self.assertEqual(lock.read_bytes(), b"other writer")
                self.assertEqual(lock.stat().st_nlink, 1)

    def test_retry_after_lock_fchmod_failure(self):
        self.umask = 0o277
        result = self.call("init", "--workspace", "fixture-workspace", fail_fchmod=True)
        self.deny(result)
        self.assertEqual(result.returncode, 1)
        self.assertFalse(self.file.exists())
        self.assertFalse((self.root / "channel-plan.lock").exists())
        self.umask = 0o077
        self.init()
        lock = self.root / "channel-plan.lock"
        self.assertEqual(stat.S_IMODE(lock.stat().st_mode), 0o600)

    def test_unsafe_existing_lock_refused_unchanged(self):
        lock = self.root / "channel-plan.lock"
        lock.write_bytes(b"fixture lock")
        lock.chmod(0o644)
        result = self.call("init", "--workspace", "fixture-workspace")
        self.deny(result)
        self.assertEqual(result.returncode, 1)
        self.assertFalse(self.file.exists())
        self.assertEqual(stat.S_IMODE(lock.stat().st_mode), 0o644)
        self.assertEqual(lock.read_bytes(), b"fixture lock")

    def test_concurrent_generation_conflict(self):
        self.init()
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as e:
            out = list(e.map(lambda i: self.create(1, id=i), ["topic-a", "topic-b"]))
        self.assertEqual(sum(r.returncode == 0 for r in out), 1)
        for r in out:
            if r.returncode:
                self.deny(r)
        data = self.ok(self.call("export"), "export", 2)
        self.assertEqual(len(data["records"]), 1)
        self.assertIn(data["records"][0]["id"], ("topic-a", "topic-b"))

    def test_invalid_input_no_effect(self):
        self.init()
        before = self.file.read_bytes()
        for r in (
            self.create(1, id="bad/id"),
            self.create(1, label=""),
            self.create(1, label="X" * 129),
            self.create(1, source="synthetic-invalid/source-marker"),
            self.create(1, classification="unknown"),
            self.call(
                "archive",
                "--expected-generation",
                "1",
                "--scope-kind",
                "repo",
                "--scope-id",
                "repo-a",
                "--id",
                "topic-a",
                "--expected-version",
                "true",
            ),
        ):
            self.deny(r, before, b"synthetic-invalid/source-marker")

    def test_malformed_manifest_refused_unchanged(self):
        self.init()
        self.file.write_bytes(b"{bad-manifest-marker")
        before = self.file.read_bytes()
        self.deny(self.call("list"), before, b"bad-manifest-marker")
        self.deny(self.create(1), before, b"bad-manifest-marker")

    def test_unsafe_paths_local_only(self):
        self.init()
        before = self.file.read_bytes()
        other = self.root / "wrong.json"
        self.deny(self.call("init", "--workspace", "fixture-workspace", path=other))
        self.assertFalse(other.exists())
        os.chmod(self.file, 0o644)
        self.deny(self.call("list"), before)
        os.chmod(self.file, 0o600)
        link = self.root / "link"
        os.link(self.file, link)
        self.deny(self.call("list"), before)
        link.unlink()
        self.file.rename(other)
        self.file.symlink_to(other)
        self.deny(self.call("list"))
        self.assertEqual(other.read_bytes(), before)
        self.file.unlink()
        other.rename(self.file)
        os.chmod(self.root, 0o755)
        self.deny(self.call("list"), before)
        os.chmod(self.root, 0o700)
        alias = self.root / "alias"
        alias.symlink_to(self.root, target_is_directory=True)
        self.deny(self.call("list", path=alias / "channel-plan.json"), before)


if __name__ == "__main__":
    unittest.main(verbosity=2)
