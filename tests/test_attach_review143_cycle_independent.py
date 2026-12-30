"""Review 143 R4. Long cycles must leave unrelated repairs available."""

import pytest

from test_attach_linkloop_reports_independent import (
    MUSE_HOOKS, ORDER, SHARED, assert_loop, parts, reports,
)
from test_attach_review141_helpers_independent import Box
from test_attach_review143_helpers_independent import cycle, location


@pytest.mark.timeout(90)
@pytest.mark.parametrize("directory,affected", [
    (".claude", parts("claude") | {SHARED}),
    (".gemini", parts("antigravity")),
    (".grok", parts("grok")),
    ("configured", parts("cursor")),
    (".", set(ORDER) - {MUSE_HOOKS}),
])
def test_cycle1020(tmp_path, directory, affected):
    """A recursive plan crash fails even if check still identifies every loop."""
    box = Box(tmp_path)
    link = location(box, directory)
    before = reports(box, both=False)
    if link == box.home:
        box.home.rmdir()
    with cycle(box.root, link):
        after = reports(box)
        assert_loop(before, after, link, affected)
        if link == box.home:
            assert after[1]["steps"] == []
