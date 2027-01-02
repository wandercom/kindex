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


@pytest.mark.parametrize("thread, owner", [(0, "0"), (0.0, "0"), (-0.0, "0"), (1, "1"), ("0", "0")])
@pytest.mark.parametrize("own", [False, True], ids=["foreign", "own"])
def test_explicit_thread_overrides_global(thread, owner, own):
    row = bird_count(0, thread)
    before = deepcopy(row)
    current = owner if own else "ridge"
    assert item_matches_conversation(row, current, include_global=not own) is own
    assert extra_conversation_id(row["extra"]) == owner
    assert row == before


def test_false_does_not_mask_later_id():
    assert extra_conversation_id({"chatId": False, "threadId": "ridge"}) == "ridge"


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

    def insert(thread, owner):
        row = bird_count(len(rows), thread)
        rows.append(row)
        owners.append(owner)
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

    insert(0, "0")
    insert("ridge", "ridge")
    actions = [(0, "0"), ("ridge", "ridge"), (None, None), ("0", "0"), (1, "1"), (0.0, "0")]
    for thread, owner in rng.choices(actions, weights=[4, 3, 2, 1, 1, 2], k=50):
        insert(thread, owner)
