"""O3 normative controls. A repair must not silently replace non-object input."""

import pytest

from test_attach_followup_w_independent import Box, cases, not_planned_entries, put, reports, step


@pytest.mark.parametrize("key", [("antigravity", "mcp"), ("antigravity", "hooks"), ("muse", "mcp")])
@pytest.mark.parametrize("raw", [b"", b"null", b"[]", b"5", b'"x"'])
def test_non_object_stays_unplanned(tmp_path, key, raw):
    """P. Even an installer that accepts these bytes must not be offered."""
    box = Box(tmp_path)
    put(cases(box)[key][0], raw)
    data = reports(box, key, "unreadable", "not-parsed")
    assert step(data, *key) is None
    assert not_planned_entries(data, *key) == [
        {"harness": key[0], "part": key[1], "why": "not-parsed"}
    ]
