"""In-memory display scope checks for same-title bird counts."""

import random
from copy import deepcopy

import pytest

from kindex.scoping import extra_conversation_id, item_matches_conversation


def bird_count(row_id, thread):
    extra = {"reminder_scope": "global"}
    if thread is not None:
        extra["threadId"] = thread
    return {"id": row_id, "title": "Bird count", "extra": extra}


@pytest.mark.parametrize("thread", [0, 1, "0"])
@pytest.mark.parametrize("own", [False, True], ids=["foreign", "own"])
def test_explicit_thread_overrides_global(thread, own):
    row = bird_count(0, thread)
    before = deepcopy(row)
    current = str(thread) if own else "ridge"
    assert item_matches_conversation(row, current, include_global=not own) is own
    assert extra_conversation_id(row["extra"]) == str(thread)
    assert row == before


@pytest.mark.parametrize("seed", range(10))
def test_staged_bird_counts(seed):
    rng = random.Random(seed)
    views = [(chat, include) for chat in ("ridge", "0", "1") for include in (True, False)]
    staged = {view: [] for view in views}
    rows = []
    owners = []

    def select(items, chat, include):
        return [
            row["id"] for row in items
            if item_matches_conversation(row, chat, include_global=include)
        ]

    def insert(thread):
        row = bird_count(len(rows), thread)
        rows.append(row)
        owners.append(None if thread is None else str(thread))
        before = deepcopy(rows)
        for view in views:
            chat, include = view
            expected = [
                i for i, owner in enumerate(owners)
                if owner == chat or (owner is None and include)
            ]
            staged[view].extend(select([row], *view))
            assert staged[view] == expected
            assert select(rows, *view) == expected
            assert select(reversed(rows), *view) == expected[::-1]
        assert rows == before

    insert(0)
    insert("ridge")
    for thread in rng.choices([0, "ridge", None, "0", 1], weights=[4, 3, 2, 1, 1], k=50):
        insert(thread)
