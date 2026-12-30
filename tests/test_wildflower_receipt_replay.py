"""Replay persisted advice without running a supervisor or delivery hook."""

import random
import sqlite3

import pytest

from kindex import adaptive_sim as advice
from kindex.config import Config
from kindex.store import Store


class MemoryStore:
    get_meta = Store.get_meta

    def __init__(self, config):
        self.config = config
        self.conn = sqlite3.connect(":memory:")
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT)")

    def reopen(self):
        fresh = MemoryStore(self.config)
        self.conn.backup(fresh.conn)
        self.conn.close()
        self.conn = fresh.conn


def emit(store, conversation):
    item = {"conversation_id": conversation, "review_id": "plot", "title": "Seed beds",
            "generated_at": 10}
    if conversation == "fen":
        item["expires_at"] = 910
    record(store, item, "emitted", 12)


def record(store, item, status, clock):
    state = advice.read_control(store)
    settings = store.config.sim.adaptive
    advice.record_advice(state, settings, item, status=status, clock=clock)
    advice.put_control(store, state, settings)
    store.conn.commit()


def receipt(store, conversation):
    status = advice.control_status(store, store.config, conversation_id=conversation)
    row, = status["receipts"]
    assert (row["conversation_id"], row["review_id"]) == (conversation, "plot")
    return row


@pytest.fixture
def store(tmp_path, monkeypatch):
    db = MemoryStore(Config(data_dir=str(tmp_path)))
    monkeypatch.setattr(advice, "now", lambda: 20)
    try:
        emit(db, "fen")
        assert advice.acknowledge_advice(db, conversation_id="fen", review_id="plot")["ok"]
        yield db
    finally:
        db.conn.close()


def test_reused_review_without_explicit_expiry(store):
    emit(store, "marsh")
    other = receipt(store, "marsh")
    assert other["state"] == "emitted"
    assert other["acknowledged_at"] is None
    assert other["expires_at"] == 910
    assert receipt(store, "fen")["state"] == "acknowledged"


def test_replay_after_ttl_tightens_before_delivery(store):
    item = {"conversation_id": "marsh", "review_id": "plot",
            "generated_at": 10, "expires_at": 910}
    record(store, item, "generated", 10)
    store.config.sim.adaptive.advice_ttl_seconds = 60
    record(store, item, "emitted", 12)
    assert advice.acknowledge_advice(store, conversation_id="marsh", review_id="plot")["ok"]
    original = receipt(store, "marsh")
    store.reopen()
    record(store, item, "emitted", 12)
    assert receipt(store, "marsh") == original
    assert original["expires_at"] == 70


@pytest.mark.parametrize("ttl", [60, 1])
def test_replay_after_ttl_tightens_after_acknowledgment(store, ttl):
    original = receipt(store, "fen")
    store.config.sim.adaptive.advice_ttl_seconds = ttl
    emit(store, "fen")
    assert receipt(store, "fen") == original
    store.reopen()
    assert receipt(store, "fen") == original


@pytest.mark.parametrize("seed", range(10))
def test_replay_preserves_acknowledgment(store, seed, monkeypatch):
    original = receipt(store, "fen")
    assert (original["state"], original["acknowledged_at"]) == ("acknowledged", 20)
    monkeypatch.setattr(advice, "now", lambda: 30)
    actions = ["replay", "other", "reopen", "ack", "read"] * 10
    random.Random(seed).shuffle(actions)
    for action in actions:
        if action == "replay":
            emit(store, "fen")
        elif action == "other":
            emit(store, "marsh")
            assert receipt(store, "marsh")["state"] == "emitted"
        elif action == "reopen":
            store.reopen()
        elif action == "ack":
            assert advice.acknowledge_advice(store, conversation_id="fen", review_id="plot")["ok"]
        else:
            assert receipt(store, "fen") == original
        assert receipt(store, "fen") == original
