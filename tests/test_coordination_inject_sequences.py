"""Standing message identity across retries and store restarts."""

import random
import sqlite3

import pytest

from kindex.cli import _collab_prompt_lines
from kindex.config import Config
from kindex.coordination import (
    active_collabs_for_agent,
    clear_inject_messages,
    create_conversation,
    list_inject_messages,
    set_inject_message,
)
from kindex.store import Store


@pytest.fixture
def seating(tmp_path):
    config = Config(data_dir=str(tmp_path), agent_id="reviewer")
    store = Store(config)

    def restart():
        nonlocal store
        store.close()
        store = Store(config)
        return store

    try:
        room = create_conversation(store, "seating", created_by="reviewer")
        yield store, room, restart
    finally:
        store.close()


def _set(store, room, text):
    return set_inject_message(store, room, text, "reviewer", authorize=True)["id"]


def _clear(store, room, mid):
    return clear_inject_messages(store, room, mid, actor="reviewer")


def _check(store, room, ledger, prompt):
    expected = list(ledger.items())

    def values(messages):
        return [(m["id"], m["text"]) for m in messages]

    assert values(store.peek_node(room)["extra"]["inject_messages"]) == expected
    assert values(list_inject_messages(store, room)) == expected
    summary, = active_collabs_for_agent(store, "reviewer")
    assert values(summary["inject_messages"]) == expected

    # Each prompt has its own cooldown. Hooks show the first three on one line each.
    lines = _collab_prompt_lines(store, store.config, prompt)
    assert [line for line in lines if "COLLAB MSG:" in line] == [
        f"  [seating] COLLAB MSG: {' '.join(text.split())} (from reviewer)"
        for _, text in expected[:3]
    ]


@pytest.mark.parametrize("reopen", [False, True])
def test_retry_clear_leaves_replacement(seating, reopen):
    store, room, restart = seating
    first = _set(store, room, "review row A")
    assert _clear(store, room, first) == 1
    if reopen:
        store = restart()
    second = _set(store, room, "review row B\nwindow | aisle ")
    assert _clear(store, room, first) == 0
    assert second != first
    _check(store, room, {second: "review row B\nwindow | aisle"}, "retry")


@pytest.mark.parametrize("existing", [False, True])
def test_retry_after_legacy_client_set_and_clear(seating, existing):
    store, room, restart = seating
    ledger = {}
    if existing:
        ledger[_set(store, room, "keep")] = "keep"

    # Reproduce the base writer's two transactions. It preserves unknown
    # extra fields and allocates solely from the surviving messages.
    def legacy_set(extra):
        messages = extra["inject_messages"]
        mid = max((m["id"] for m in messages), default=0) + 1
        messages.append({"id": mid, "text": "A", "set_by": "reviewer"})

    store = restart()
    saved = store.atomic_extra_update(room, legacy_set)
    retired = saved["inject_messages"][-1]["id"]

    def legacy_clear(extra):
        extra["inject_messages"] = [
            m for m in extra["inject_messages"] if m["id"] != retired
        ]

    store.atomic_extra_update(room, legacy_clear)
    store = restart()
    replacement = _set(store, room, "B")
    assert _clear(store, room, retired) == 0
    assert replacement != retired
    ledger[replacement] = "B"
    _check(store, room, ledger, "mixed")


@pytest.mark.parametrize("existing", [False, True])
def test_legacy_append_after_updated_clear(seating, existing):
    store, room, restart = seating
    ledger = {}
    if existing:
        ledger[_set(store, room, "keep")] = "keep"
    retired = _set(store, room, "A")
    assert _clear(store, room, retired) == 1

    def legacy_append(extra):
        messages = extra["inject_messages"]
        mid = max((m["id"] for m in messages), default=0) + 1
        assert mid == retired
        messages.append({"id": mid, "text": "B", "set_by": "reviewer"})

    restart().atomic_extra_update(room, legacy_append)
    store = restart()
    assert _clear(store, room, retired) == 0
    replacement = list_inject_messages(store, room)[-1]["id"]
    assert replacement > retired
    ledger[replacement] = "B"
    _check(store, room, ledger, "legacy-retry")
    assert _clear(store, room, replacement) == 1
    assert _set(restart(), room, "C") > replacement


def test_generic_update_cannot_reset_retired_id(seating):
    store, room, restart = seating
    stale = store.peek_node(room)["extra"]
    retired = _set(store, room, "A")
    assert _clear(store, room, retired) == 1
    with pytest.raises(sqlite3.IntegrityError, match="standing message counter"):
        store.update_node(room, extra=stale)
    store = restart()
    replacement = _set(store, room, "B")
    assert replacement > retired
    assert _clear(store, room, retired) == 0
    _check(store, room, {replacement: "B"}, "generic")


@pytest.mark.parametrize("remaining", [[], [1]])
def test_retry_pre_upgrade_clear(seating, remaining):
    store, room, restart = seating
    # Base stored only surviving messages after clearing the highest ID.
    retired = len(remaining) + 1

    def seed(extra):
        extra.pop("last_inject_id", None)
        extra["inject_messages"] = [
            {"id": n, "text": "earlier", "set_by": "reviewer"} for n in remaining
        ]

    store.atomic_extra_update(room, seed)
    store = restart()
    replacement = _set(store, room, "replacement")
    assert _clear(store, room, retired) == 0
    ledger = dict.fromkeys(remaining, "earlier")
    ledger[replacement] = "replacement"
    _check(store, room, ledger, "upgrade")


def test_clear_all_legacy_null_id(seating):
    store, room, restart = seating

    def seed(extra):
        extra.pop("last_inject_id", None)
        extra["inject_messages"] = [{"id": None, "text": "old", "set_by": "reviewer"}]

    store.atomic_extra_update(room, seed)
    assert len(list_inject_messages(store, room)) == 1
    assert _clear(store, room, None) == 1
    _check(restart(), room, {}, "cleared")


def test_clear_before_first_allocation_on_legacy_store(seating):
    store, room, restart = seating
    # Existing conversations have no counter when their first operation is a clear.
    def seed(extra):
        extra.pop("last_inject_id", None)
        extra["inject_messages"] = [
            {"id": n, "text": str(n), "set_by": "reviewer"} for n in (3, 7, 9)
        ]

    store.atomic_extra_update(room, seed)
    assert _clear(store, room, 9) == 1
    assert _clear(store, room, 3) == 1
    store = restart()
    replacement = _set(store, room, "new")
    assert replacement > 9
    assert _clear(store, room, 9) == 0
    _check(store, room, {7: "7", replacement: "new"}, "legacy")


@pytest.mark.parametrize("seed", [1, 2, 5, 8, 9, 10, 11, 12, 14, 17])
def test_standing_message_sequences(seating, seed):
    store, room, restart = seating
    rng = random.Random(seed)
    ledger = {}
    retired = []
    issued = 0
    for step in range(50):
        action = rng.choices(
            ["set", "highest", "lowest", "retry", "all", "restart"],
            weights=[42, 15, 12, 14, 7, 10],
        )[0]
        if action == "restart":
            store = restart()
        elif action == "all":
            assert _clear(store, room, None) == len(ledger)
            retired.extend(ledger)
            ledger.clear()
        elif action == "retry" and retired:
            assert _clear(store, room, rng.choice(retired)) == 0
        elif action in ("highest", "lowest") and ledger:
            mid = max(ledger) if action == "highest" else min(ledger)
            assert _clear(store, room, mid) == 1
            retired.append(mid)
            del ledger[mid]
        else:
            text = f"row {step}\nwindow | aisle "
            issued += 1
            assert _set(store, room, text) == issued
            ledger[issued] = text.strip()
        _check(store, room, ledger, f"prompt-{step}")
