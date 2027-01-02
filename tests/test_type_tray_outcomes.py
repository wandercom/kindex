"""Observed use must follow the exact ID printed in the grading catalog."""

import json
import random
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from kindex.attention import (
    AttentionInjection,
    _load_state,
    _node_to_candidate,
    _record_attention_delivery,
)
from kindex.config import AttentionConfig, Config
from kindex.reinforce import drain_reinforce_queue, enqueue_reinforce, reinforce_session
from kindex.store import Store


def _grader(*, observed=(), missed=()):
    client = Mock()
    client.messages.create.return_value = SimpleNamespace(
        content=[{"text": json.dumps({"observed": observed, "missed": missed})}],
        usage=SimpleNamespace(input_tokens=20, output_tokens=10),
    )
    return client


def _counts(store):
    return dict(store.conn.execute(
        "SELECT node_id, reinforcements FROM injection_pheromone WHERE context = ''"
    ))


def _interrupt_on_credit_commit(store, node_id, grade):
    """Stop on the first real commit containing the credit, wherever it occurs."""
    connection = store.conn

    class InterruptOnce:
        fired = False

        def __getattr__(self, name):
            return getattr(connection, name)

        def commit(self):
            connection.commit()
            if not self.fired and _counts(store)[node_id]:
                self.fired = True  # Let the grader release its claim normally.
                raise KeyboardInterrupt

    with patch.object(store, "_conn", InterruptOnce()), pytest.raises(KeyboardInterrupt):
        grade()


def _check_pair_write(tmp_path, failure):
    """A failed optional pair must leave both confirmed uses durable."""
    cfg = Config(data_dir=str(tmp_path))
    with closing(Store(cfg)) as store:
        sheets = {"C": "Sheet C", "node:C": "Sheet A", "B": "Sheet B"}
        delivered = []
        for nid, title in sheets.items():
            store.add_node(title, node_id=nid, queue_embedding=False)
            delivered.append(AttentionInjection(f"node:{nid}", title, title))
        _record_attention_delivery(store, cfg, "pair", delivered)
        assert enqueue_reinforce(store, "pair", trace="Split serifs")
        client = _grader(observed=[
            {"id": nid, "category": "used", "confidence": 0.9, "evidence": "Split serifs"}
            for nid in ("B", "C")
        ])

        if failure == "interrupt":
            def interrupt_pair(sql):
                if sql.lstrip().startswith("INSERT INTO node_coactivation"):
                    store.conn.interrupt()

            store.conn.set_trace_callback(interrupt_pair)
        elif failure == "full":
            # Force just the pair insert to exceed this fixture's SQLite page limit.
            store.conn.execute("CREATE INDEX large_pair ON node_coactivation(zeroblob(1048576))")
            pages = store.conn.execute("PRAGMA page_count").fetchone()[0]
            store.conn.execute(f"PRAGMA max_page_count = {pages + 4}")

        result = drain_reinforce_queue(store, cfg, client=client)
        assert result["graded"] == 1 and result["pending"] == 0
        store.close()
        assert _counts(store) == {"B": 1, "C": 1, "node:C": 0}
        assert _load_state(store, "pair")["reinforce_counts"]["observed"] == 2
        pairs = [tuple(row) for row in store.conn.execute(
            "SELECT node_a, node_b, events FROM node_coactivation"
        )]
        assert pairs == ([] if failure else [("B", "C", 1)])
        retry = reinforce_session(store, cfg, "pair", "Split serifs", client=client)
        assert retry["status"] == "already_reinforced"
        assert _counts(store) == {"B": 1, "C": 1, "node:C": 0}
        client.messages.create.assert_called_once()


def _check_missed_order(tmp_path, deliveries):
    """The second query ranks against the first query's deposit on X."""
    cfg = Config(data_dir=str(tmp_path), attention=AttentionConfig(
        pheromone_half_life_days=0, reinforce_counterfactual_top_k=1,
    ))
    cfg.ranking.pheromone_weight = 0.4
    with closing(Store(cfg)) as store:
        store.add_node("Swash kerning", node_id="X", weight=0.1, queue_embedding=False)
        store.add_node("Kerning guide", node_id="Y", weight=0.5, queue_embedding=False)
        store.add_node("Kerning", node_id="D", weight=1.0, queue_embedding=False)
        for i in range(deliveries):
            _record_attention_delivery(store, cfg, f"prior-{i}", [
                AttentionInjection("node:Y", "Kerning guide", "Kerning guide")
            ])
        client = _grader(missed=[
            {"query": query, "category": "user_correction", "confidence": 0.9,
             "evidence": f"Fix {query}"} for query in ("swash", "kerning")
        ])
        result = reinforce_session(store, cfg, "misses", "Fix swash. Fix kerning.", client=client)
        # X's correction has strength 4. With only one or two prior deliveries,
        # Y's normalized bonus now leaves it behind the higher-weight D.
        second = "D" if deliveries < 3 else "Y"
        assert [o["node_id"] for o in result["outcomes"]] == ["X", second]
        assert all(not o["injected"] for o in result["outcomes"])
        store.close()
        assert {nid: n for nid, n in _counts(store).items() if n} == {"X": 1, second: 1}


@pytest.mark.parametrize("seed", range(10))
def test_type_tray_outcomes(tmp_path, seed):
    _check_missed_order(tmp_path / "misses", seed)
    _check_pair_write(tmp_path / "pairs", (None, "interrupt", "full")[seed % 3])

    rng = random.Random(seed)
    alias_cases = ("alias_first", "exact_first", "weak_exact")
    actions = ["collision", "ordinary", "prefixed", "unknown",
               "interrupted", "extra_read", "other_namespace", "nested"] * 5
    actions.extend(["reopen"] * 4 + ["after_commit", "absent", "absent", *alias_cases])
    starters = ("collision", "absent", *alias_cases, "interrupted", "after_commit")
    first = starters[seed % len(starters)]
    actions.remove(first)
    rng.shuffle(actions)
    actions.insert(0, first)

    # No elapsed-time decay between delivery, grading and the extra reads.
    cfg = Config(data_dir=str(tmp_path), attention=AttentionConfig(pheromone_half_life_days=0))
    ledger = Mock()
    ledger.can_spend.return_value = True
    expected = {}
    with closing(Store(cfg)) as store:
        for step, action in enumerate(actions):
            # Fresh IDs give each trial a tie, preserving all earlier credit on disk.
            suffix = str(step) if step else ""
            c, b = f"C{suffix}", f"B{suffix}"
            a = f"node:{c}" if action != "other_namespace" else f"type:{c}"
            sheets = {c: "Sheet C", a: "Sheet A", b: "Sheet B"}
            if action == "absent":
                del sheets[c]
            elif action in alias_cases:
                sheets = {a: "Sheet A"}
            delivered = []
            for nid, title in sheets.items():
                store.add_node(title, node_id=nid, node_type="directive", queue_embedding=False,
                               extra={"attention_triggers": ["serifs"]})
                candidate = _node_to_candidate(store.get_node(nid), "Split serifs", cfg)
                assert candidate is not None and candidate.id == f"node:{nid}"
                delivered.append(AttentionInjection(candidate.id, title, title))
                expected[nid] = 0
            conversation = f"tray-{step}"
            _record_attention_delivery(store, cfg, conversation, delivered)
            tied = dict(store.pheromone_scores(set(sheets), half_life_days=0))
            assert tied == dict.fromkeys(sheets, cfg.attention.pheromone_deposit)
            assert _counts(store) == expected

            reply_id, winner = {
                "ordinary": (b, b),
                "prefixed": (f"node:{b}", b),
                "nested": (f"node:{a}", a),
                "unknown": ("node:unknown", None),
            }.get(action, (a, a))
            observation = {"id": reply_id, "category": "used",
                           "confidence": 0.9, "evidence": "Split serifs"}
            observed = [observation]
            if action in ("alias_first", "exact_first"):
                # Even a stronger alias must yield to the exact catalog ID.
                alias = {"id": f"node:{a}", "category": "user_correction",
                         "confidence": 0.95, "evidence": "serifs"}
                observed = [alias, observation] if action == "alias_first" else [observation, alias]
            elif action == "weak_exact":
                observed = [{**observation, "confidence": 0.1},
                            {**observation, "id": f"node:{a}"}]
            client = _grader(observed=observed)

            def grade():
                return reinforce_session(store, cfg, conversation, "Split serifs",
                                         client=client, ledger=ledger)

            if action == "interrupted":
                reply = client.messages.create.return_value
                client.messages.create.side_effect = [InterruptedError(), reply, reply]
                assert grade()["status"] == "llm_error"
                assert _counts(store) == expected
                store.close()

                # Ctrl-C after the store has written the credit, before the
                # conversation is marked complete. Retry on a new connection.
                deposit = Store.deposit_pheromone

                def interrupt_after_deposit(writer, *args, **kwargs):
                    deposit(writer, *args, **kwargs)
                    assert _counts(writer)[a] == 1
                    raise KeyboardInterrupt

                with patch.object(Store, "deposit_pheromone", interrupt_after_deposit):
                    with pytest.raises(KeyboardInterrupt):
                        grade()
                store.close()
                assert "reinforced_at" not in _load_state(store, conversation)
                assert _counts(store) == expected
                assert dict(store.pheromone_scores(set(sheets), half_life_days=0)) == tied
            if action == "extra_read":
                assert store.get_node(a)["title"] == "Sheet A"
                assert dict(store.pheromone_scores(set(sheets), half_life_days=0)) == tied
            if action == "after_commit":
                _interrupt_on_credit_commit(store, a, grade)
            else:
                result = grade()
                assert result["status"] == "ok"
                assert result["injected_count"] == len(sheets)
                if winner is None:
                    assert result["outcomes"] == []
                else:
                    assert result["outcomes"] == [{
                        "node_id": winner, "title": sheets[winner], "injected": True,
                        "category": "used", "confidence": 0.9, "evidence": "Split serifs",
                        "amount": cfg.attention.pheromone_reinforce,
                    }]
            if winner is not None:
                expected[winner] += 1
                tied[winner] += cfg.attention.pheromone_reinforce
            if step == 0 or action in ("reopen", "interrupted", "after_commit"):
                store.close()  # The next read opens a new SQLite connection.
            assert dict(store.pheromone_scores(set(sheets), half_life_days=0)) == tied
            retry = grade()
            assert _counts(store) == expected
            assert retry["status"] == "already_reinforced"
            state = _load_state(store, conversation)
            assert state["reinforced_at"]
            assert state["reinforce_counts"] == {
                "observed": int(winner is not None), "counterfactual": 0, "gaps": 0,
            }
            assert client.messages.create.call_count == (3 if action == "interrupted" else 1)
