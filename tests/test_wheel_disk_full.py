"""Exercise wheel verification offline with a scratch pip module."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


MAKEFILE = Path(__file__).resolve().parents[1] / "Makefile"


class WheelVerificationTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory(prefix="verified-")
        self.addCleanup(scratch.cleanup)
        self.prepare_fixture(scratch.name)

    def prepare_fixture(self, directory):
        self.root = Path(directory).resolve()
        # Use an explicit template so an inherited TMPDIR cannot redirect the install.
        mktemp = self.root / "mktemp"
        mktemp.write_text('#!/bin/sh\nexec /usr/bin/mktemp "$@" "$PWD/tmp.XXXXXXXXXX"\n')
        mktemp.chmod(0o700)
        (self.root / "dummy.whl").touch()
        (self.root / "pip.py").write_text("""import sys
from pathlib import Path

Path("installer-called").touch()
package = Path(sys.argv[sys.argv.index("--target") + 1]) / "kindex"
if package.parent.resolve().parent != Path.cwd().resolve():
    raise RuntimeError(f"installer target escaped scratch directory: {package.parent}")
package.mkdir()
(package / "__init__.py").write_text("__version__ = 'fixture'")
(package / "mcp_server.py").touch()
if Path("disk-full").exists():
    raise OSError(28, "No space left on device")
""")

    def verify(self):
        return subprocess.run(
            ["make", "-f", str(MAKEFILE), "-o", "build-dist", "verify-dist-install",
             "DIST_WHEEL=dummy.whl", f"PYTHON={sys.executable} -S"],
            cwd=self.root,
            env={"PATH": f"{self.root}{os.pathsep}{os.environ['PATH']}",
                 "TMPDIR": str(self.root), "PYTHONDONTWRITEBYTECODE": "1"},
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )

    def test_disk_full_after_modules_written(self):
        (self.root / "disk-full").touch()
        result = self.verify()
        self.assertIn("[Errno 28]", result.stdout)
        self.assertNotRegex(result.stdout, r"(?m)^verified\b")
        self.assertNotEqual(result.returncode, 0, result.stdout)

    def test_mktemp_failure_stops_before_install(self):
        mktemp = self.root / "mktemp"
        mktemp.write_text("#!/bin/sh\necho mktemp-failed >&2\nexit 1\n")
        mktemp.chmod(0o700)
        result = self.verify()
        self.assertIn("mktemp-failed", result.stdout)
        self.assertFalse((self.root / "installer-called").exists(), result.stdout)
        self.assertNotEqual(result.returncode, 0, result.stdout)

    def test_successful_install(self):
        result = self.verify()
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("verified fixture", result.stdout.splitlines())

    def test_relative_scratch_path(self):
        # Simulate the relative name returned for TMPDIR=. before Python 3.12.
        self.prepare_fixture(os.path.relpath(self.root))
        self.assertTrue(self.root.is_absolute())
        result = self.verify()
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("verified fixture", result.stdout.splitlines())
