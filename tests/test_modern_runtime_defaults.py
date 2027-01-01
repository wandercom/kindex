"""Check the shipped hook defaults without running either executable."""

import subprocess
from pathlib import Path


def test_modern_runtime_defaults():
    hooks = Path(__file__).resolve().parents[1] / "src/kindex/claude_modern/hooks"
    script = """
        import assert from 'node:assert/strict';
        import runtime from './runtime.ts';

        assert.deepEqual(runtime.argv, ['kin']);
        assert.equal(runtime.signetExecutable, '');
    """
    subprocess.run(
        ["node", "--input-type=module", "--eval", script],
        cwd=hooks,
        check=True,
        timeout=20,
    )
