"""Verify the future-recall runner v2 freeze with `python3 qa/freeze_manifest.py`.

TEST_FREEZE.sha256 belongs to the original runner. This independent freeze
pins the preflight change, the unchanged contract tests and ledger, and the
historical manifest itself. It records no evaluation results.
"""

from hashlib import sha256
from pathlib import Path

FREEZE_V2 = {
    "scripts/future_recall_ablation.py":
        "34fa499e601bc2e234889391cae1227c4a5f2158bfb0ba85fc697cb0ecb74a9c",
    "tests/test_recall_cues_contract.py":
        "d8abf070bdd359da1388c3ac3b94cbd134c8376f8bf3803f1c62b2d27fee827d",
    "tests/fixtures/future_self_heldout/TEST_LEDGER.md":
        "b41886c7a5b91e825581ff076a2f1212db46153d4ee0f6d578d32c44896f550e",
    "tests/fixtures/future_self_heldout/TEST_FREEZE.sha256":
        "e68ecf5e3f7d4acfc7b844a9e7e9bd98a727cddafaedfef241663bddc30b96c1",
}


def verify(root: Path) -> None:
    for name, expected in FREEZE_V2.items():
        actual = sha256((root / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(
                f"Future-recall runner v2 freeze mismatch for {name}. "
                f"Expected {expected}, found {actual}."
            )


if __name__ == "__main__":
    try:
        verify(Path(__file__).resolve().parents[1])
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from None
    print("Future-recall runner v2 freeze verified")
