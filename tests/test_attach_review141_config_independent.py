"""Finding 9: a `--config` file that is not a mapping (ruling R9).

Authority: normative. Contract: content that is not valid YAML, or whose top
level is not a mapping, gives exit 2, nothing on stdout, and a stderr that
starts with `Error:`, names the file and holds no text from inside it. An empty
file is no settings (exit 0); a wrongly typed value keeps exit 2 with `Error:`.
User expectation: a mistyped settings file is a usage error, not a crash that
echoes the file's contents. Falsifier: today's behaviour, an uncaught parse or
type error (exit 1) that prints an excerpt of the file.
"""

import pytest

from test_attach_review141_helpers_independent import (
    NOW, attach, box, ok_json, usage_error)  # noqa: F401

CANARY = "CANARY_q7Zx41"

BAD_FILES = {
    "invalid-yaml": f"key: [unclosed {CANARY}\n : : :\n",
    "list": f"- {CANARY}\n- second\n",
    "string": f"{CANARY}\n",
    "number": "918273645\n",
}


@pytest.mark.parametrize("mode", ["check", "plan"])
@pytest.mark.parametrize("kind", sorted(BAD_FILES))
def test_config_that_is_not_a_mapping_is_a_sanitized_usage_error(box, mode, kind):
    file = box.root / f"settings-{kind}.yaml"
    file.write_text(BAD_FILES[kind], encoding="utf-8")

    result = attach(box, "--" + mode, "--now", NOW, "--config", str(file))

    usage_error(result)
    assert result.stderr.startswith("Error:")
    assert file.name in result.stderr
    for secret in (CANARY, "918273645"):
        assert secret not in result.stderr


@pytest.mark.parametrize("mode", ["check", "plan"])
def test_empty_config_file_is_no_settings(box, mode):
    """Guard: an empty file stays valid."""
    file = box.root / "empty.yaml"
    file.write_text("", encoding="utf-8")
    ok_json(attach(box, "--" + mode, "--now", NOW, "--config", str(file)), mode)


@pytest.mark.parametrize("mode", ["check", "plan"])
def test_wrongly_typed_value_stays_a_usage_error(box, mode):
    """Guard: the existing exit 2 for a bad value is kept."""
    file = box.root / "typed.yaml"
    file.write_text("codex_dir: [1, 2]\n", encoding="utf-8")
    result = attach(box, "--" + mode, "--now", NOW, "--config", str(file))
    usage_error(result)
    assert result.stderr.startswith("Error:")
