"""Regression tests for advisory lock expiry and holder identity."""

from datetime import datetime
from unittest.mock import patch

import pytest

from kindex.config import Config
from kindex.locks import lock_node, unlock_node
from kindex.store import Store, active_lock


@pytest.fixture
def store(tmp_path):
    database = Store(Config(data_dir=str(tmp_path)))
    yield database
    database.close()


@pytest.mark.parametrize(
    ("options", "expected_expiry"),
    [
        pytest.param({"ttl_minutes": 17}, "2025-04-06T00:07:23", id="explicit"),
        pytest.param({}, "2025-04-06T00:50:23", id="default-60-minutes"),
    ],
)
def test_exact_lock_expiry(store, options, expected_expiry):
    node_id = store.add_node("Timed lock")
    with patch("kindex.locks.datetime") as clock:
        clock.now.return_value = datetime(2025, 4, 5, 23, 50, 23)
        lock = lock_node(store, node_id, "agent-a", **options)

    assert lock["expires_at"] == expected_expiry
    assert store.get_node(node_id)["extra"]["lock"]["expires_at"] == expected_expiry


def test_holder_can_release_with_surrounding_whitespace(store):
    node_id = store.add_node("Active lock")
    lock_node(store, node_id, "agent-a")
    assert active_lock(store.get_node(node_id))["agent"] == "agent-a"

    assert unlock_node(store, node_id, "  agent-a  ") is True
    assert "lock" not in store.get_node(node_id)["extra"]
