"""The parts of a note's state that a wrong answer would hide.

Tasks, watches, reminders, modes and rooms; what a client, a tag or trusted
recall withholds; a small token budget; and dates that no calendar holds.
"""

import contextlib
import datetime
import io
import json
import re
import threading
import time
from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from kindex.config import AttentionConfig, BudgetConfig, Config, LLMConfig
from kindex.store import Store
from kindex.trust import holds, state_of

YESTERDAY = (datetime.date.today() - datetime.timedelta(days=1)).isoformat()
LONG_AGO = "2026-07-01T12:00:00Z"


@pytest.fixture
def store(tmp_path):
    opened = Store(Config(data_dir=str(tmp_path / "data")))
    yield opened
    opened.close()


@pytest.fixture
def server(store, monkeypatch, tmp_path):
    pytest.importorskip("mcp", reason="mcp not installed")
    import kindex.mcp_server as mcp_server

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(mcp_server, "_store", store)
    monkeypatch.setattr(mcp_server, "_config", store.config)
    return mcp_server


def text_of(store, node_id):
    return state_of(store, store.get_node(node_id)).text()


def withdraw(store, node_id, reason="the pump was sold"):
    store.invalidate_node(node_id, invalidated_by="tester", disposition_code=reason, invalid_at=LONG_AGO)


def expire(store, node_id):
    store.update_node(node_id, extra={**(store.get_node(node_id)["extra"] or {}), "expires": YESTERDAY})


def replace(store, node_id):
    return store.supersede_node(node_id, "The zqnew one", reason="burst seal")["id"]


ENDINGS = {
    "withdrawn": (withdraw, r"ended 2026-07-01: withdrawn, reason: the pump was sold"),
    "expired": (expire, rf"ended {YESTERDAY}"),
    "replaced": (replace, r"ended [\d-]{10}: replaced by \"The zqnew one\".*reason: burst seal"),
}


@pytest.fixture(params=ENDINGS)
def ending(request):
    return ENDINGS[request.param]


# ── Tasks, watches, reminders, modes and rooms ────────────────────────

def test_a_watch_that_ended_is_not_an_active_watch(store, server, ending):
    end, says = ending
    lifted = store.add_node("zqlifted pressure", node_type="watch")
    store.add_node("zqlive pressure", node_type="watch")
    assert "zqlifted" in server.watch_list()
    end(store, lifted)
    active = server.watch_list()
    assert "zqlive" in active and "zqlifted" not in active
    everything = server.watch_list(status="all").splitlines()
    assert re.search(says, next(line for line in everything if "zqlifted" in line))
    assert "ended" not in next(line for line in everything if "zqlive" in line)


def test_a_live_watch_prints_its_end_date_once(store, server):
    store.add_node("Pressure", node_type="watch", extra={"expires": "2999-01-01"})
    assert server.watch_list().count("2999-01-01") == 1


@pytest.mark.parametrize("ending", ["withdrawn", "expired"])  # a task is never replaced
def test_every_read_of_a_task_says_that_it_ended(store, server, ending, capsys):
    from kindex.cli import cmd_task
    from kindex.tasks import create_task

    end, says = ENDINGS[ending]
    task = create_task(store, "zqlifted bleed the pump", scope="global")
    assert "ended" not in server.task_list(scope="global")
    end(store, task)
    assert re.search(says, server.task_list(scope="global", status="all"))
    assert re.search(says, server.task_get(task)["state"])
    data = str(store.config.data_path)
    for args in (dict(task_action="list", all=True), dict(task_action="show", task_id=task)):
        defaults = dict(data_dir=data, json=False, status=None, scope=None, priority=None, limit=20,
                        project_path=None, all=False, config=None)
        cmd_task(Namespace(**{**defaults, **args}))
        assert re.search(says, capsys.readouterr().out), args


def test_a_finished_task_is_not_called_ended(store, server):
    from kindex.tasks import complete_task, create_task

    task = create_task(store, "Bleed the pump", scope="global")
    complete_task(store, task)
    assert "[ended" not in server.task_list(scope="global", status="done")


FIELDS = {"action_instructions": "Look.", "action_command": ""}


def test_a_reminder_says_that_its_note_was_lifted(store, ending):
    from kindex.actions import _compose_agent_prompt

    end, says = ending
    rule = store.add_node("zqlifted rule", content="Open the valve first.")
    reminder = {"id": "r1", "title": "Check", "body": "", "related_node_id": rule,
                "extra": {}, "next_due": "", "tags": ""}
    assert "ended" not in _compose_agent_prompt(reminder, FIELDS, store)
    end(store, rule)
    assert re.search(says, _compose_agent_prompt(reminder, FIELDS, store))


def test_a_mode_that_ended_is_not_activated(store, server, ending):
    from kindex.modes import create_mode

    end, says = ending
    mode = create_mode(store, "zqmode", primer="Prime.", boundary="Bound.", permissions="Permit.")
    assert "Prime." in server.mode_activate("zqmode")
    end(store, mode)
    refused = server.mode_activate("zqmode")
    assert "Prime." not in refused and re.search(says, refused)
    assert re.search(says, server.mode_list()) and re.search(says, server.mode_show("zqmode"))


def test_a_room_that_was_withdrawn_is_not_active(store, server):
    from kindex.coordination import create_conversation

    room = create_conversation(store, "zqroom", created_by="tester")
    assert "zqroom" in server.coord_list()
    withdraw(store, room)
    assert "zqroom" not in server.coord_list()
    says = ENDINGS["withdrawn"][1]
    assert re.search(says, server.coord_list(status="all"))
    assert re.search(says, server.coord_read(room, agent="tester"))


def test_a_resumed_session_says_that_its_note_was_lifted(store, ending):
    from kindex.sessions import format_resume_context, start_tag

    end, says = ending
    rule = store.add_node("zqlifted rule")
    tag = start_tag(store, "pump-work", focus="pumps")
    extra = store.get_node(tag)["extra"]
    store.update_node(tag, extra={**extra, "linked_nodes": [rule]})
    assert "ended" not in format_resume_context(store, "pump-work", trusted_only=False)
    end(store, rule)
    resumed = format_resume_context(store, "pump-work", max_tokens=4000, trusted_only=False)
    assert re.search(says, resumed.replace("\\", ""))


@pytest.fixture(params=["attention", "prompt"])
def hook(request, tmp_path, monkeypatch, capsys):
    """One of the two hooks, on a graph with one rule: ``judge`` queues a review
    and runs it, ``run`` is the hook, ``state`` what it remembers."""
    import kindex.attention as attention
    import kindex.cli as cli

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr(attention, "spawn_background_attention_drain", lambda config: None)
    cfg = Config(data_dir=str(tmp_path / "data"), llm=LLMConfig(enabled=True),
                 budget=BudgetConfig(daily=1.0, weekly=5.0, monthly=10.0),
                 attention=AttentionConfig(enabled=True, tick_interval=1, max_check_cost=0.05,
                                           max_conversation_cost=0.5))
    monkeypatch.setattr(cli, "_config", lambda args: cfg)
    store = Store(cfg)
    rule = store.add_node("Deploy checklist", node_type="directive",
                          extra={"attention_triggers": ["deploy"]})

    def run(conversation="s", deadline_ms=50):
        payload = {"hook_event_name": "UserPromptSubmit", "session_id": conversation, "prompt": "deploy this"}
        monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(payload)))
        command = {"attention": cli.cmd_attention_hook, "prompt": cli.cmd_prompt_check}[request.param]
        command(Namespace(adapter="claude", event="UserPromptSubmit", deadline_ms=deadline_ms,
                          text=None, conversation_id=None, data_dir=cfg.data_dir))
        return capsys.readouterr().out

    def judge(conversation="s"):
        """Returns how many notes the review picked."""
        prepared = attention._prepare_attention_job(store, cfg, "deploy this", conversation, force=True)
        if not prepared.get("job"):
            return 0
        attention.enqueue_attention_review(store, cfg, prepared["job"])
        return attention.drain_attention_queue(store, cfg, client=_judge(f"node:{rule}"))["flagged"]

    yield SimpleNamespace(store=store, rule=rule, note=f"node:{rule}", run=run, judge=judge,
                          state=lambda conversation="s": attention._load_state(store, conversation))
    store.close()


SAID = "Verify the build first"


@pytest.mark.parametrize("withdrawn", ["before judgement", "before pickup", "while the hook works"])
def test_a_hook_does_not_hand_over_a_lifted_rule(monkeypatch, ending, hook, withdrawn):
    """Each hook itself, from a judged note to what the agent is told."""
    import kindex.attention as attention

    assert hook.judge("before") == 1 and SAID in hook.run("before")
    told = hook.state("before")
    assert list(told["injected"]) == [hook.note] and not told["claims"]

    if withdrawn == "before judgement":
        ending[0](hook.store, hook.rule)
        assert hook.judge() == 0
    else:
        assert hook.judge() == 1
        if withdrawn == "before pickup":
            ending[0](hook.store, hook.rule)
        else:
            queue_next = attention.prepare_async_attention_review

            def withdrawn_meanwhile(*args, **kwargs):
                # The note is in the hook's hands, and off limits to the review it queues.
                state = hook.state()
                assert [claim["notes"] for claim in state["claims"].values()] == [[hook.note]]
                assert not state["injected"]
                ending[0](hook.store, hook.rule)
                return queue_next(*args, **kwargs)

            monkeypatch.setattr(attention, "prepare_async_attention_review", withdrawn_meanwhile)
    assert SAID not in hook.run()
    kept_quiet = hook.state()
    assert not kept_quiet["injected"] and not kept_quiet.get("claims")
    assert not kept_quiet.get("pheromone_deposits"), "a note nobody was told of was recorded as delivered"


@pytest.mark.parametrize("step", ["prepare_async_attention_review", "wait_for_pending_attention"])
def test_a_note_in_hand_is_still_said_when_the_next_review_fails(monkeypatch, hook, step):
    import kindex.attention as attention

    assert hook.judge() == 1
    if step == "wait_for_pending_attention":
        monkeypatch.setattr(attention, "prepare_async_attention_review",
                            lambda *args, **kwargs: {"job": {"job_id": "next"}, "ticks": 1})
    failed = Mock(side_effect=RuntimeError("synthetic failure"))
    monkeypatch.setattr(attention, step, failed)
    assert SAID in hook.run(deadline_ms=30_000) and failed.called
    state = hook.state()
    assert list(state["injected"]) == [hook.note] and not state["claims"]


@pytest.mark.parametrize("step", ["kindex.attention.format_attention_injections",
                                  "kindex.attention.AttentionClaim.ready"])
def test_a_note_that_was_not_said_can_be_chosen_again(monkeypatch, hook, step):
    assert hook.judge() == 1
    with monkeypatch.context() as broken:
        broken.setattr(step, Mock(side_effect=RuntimeError("synthetic failure")))
        assert SAID not in hook.run()
    state = hook.state()
    assert not state["injected"] and not state["claims"] and not state.get("pheromone_deposits")
    assert hook.judge() and SAID in hook.run()


def test_a_note_picked_up_twice_is_said_once(monkeypatch, hook):
    import kindex.attention as attention

    assert hook.judge() == 1
    pop = attention.pop_pending_attention_injections
    monkeypatch.setattr(attention, "pop_pending_attention_injections",
                        lambda *args, **kwargs: pop(*args, **kwargs) * 2)
    laid = []
    monkeypatch.setattr(attention, "_deposit_injection_pheromone",
                        lambda store, config, note_id, context: laid.append(note_id) or True)
    assert hook.run().count(SAID) == 1 and laid == [hook.note]


def test_a_note_in_a_hooks_hands_is_not_chosen_again(store):
    """Until that hook is done, or a minute after it was killed."""
    import datetime

    import kindex.attention as attention

    item = attention.AttentionInjection(id="node:rule", title="Rule", message="Open the valve first.")
    first, second = (attention.AttentionClaim(store, Config(), "s") for _ in range(2))

    def eligible(state=None):
        return attention._filter_cooldown([item], state or attention._load_state(store, "s"), Config()) == [item]

    assert eligible()
    first.take([item])
    assert not eligible()
    second.take([item])
    first.settle()
    assert not eligible(), "one hook gave up a note that another still holds"
    second.settle()
    assert eligible()
    killed = datetime.datetime.now() - datetime.timedelta(seconds=attention._RESERVATION_SECONDS + 1)
    assert eligible({"claims": {"killed": {"at": killed.isoformat(), "notes": ["node:rule"]}}})


@pytest.mark.parametrize("write", ["give up", "deliver", "pick up", "count", "review", "turn off", "inherit", "grade"])
def test_a_note_picked_up_during_another_write_stays_reserved(tmp_path, monkeypatch, write):
    """Two processes, one conversation: a second hook picks the note up between
    the first writer's read of the state and its save."""
    import kindex.attention as attention
    import kindex.reinforce as reinforce

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    cfg = Config(data_dir=str(tmp_path / "data"), llm=LLMConfig(enabled=True),
                 attention=AttentionConfig(enabled=True, tick_interval=9))
    store = Store(cfg)
    item = attention.AttentionInjection(id=f"node:{store.add_node('Pump rule')}", title="Pump rule",
                                        message="Open the valve first.")
    claim = attention.AttentionClaim(store, cfg, "s")
    claim.take([item])
    claim.printed = [item] if write == "deliver" else []
    other_id = []

    def pick_up():
        with contextlib.closing(Store(cfg)) as other_store:
            other = attention.AttentionClaim(other_store, cfg, "s")
            other_id.append(other.id)
            other.take([item])

    other = threading.Thread(target=pick_up)
    save = attention._save_state

    def save_late(*args):
        if not other_id:
            other.start()
            other.join(0.5)
        save(*args)

    monkeypatch.setattr(attention, "_save_state", save_late)
    grader = SimpleNamespace(messages=SimpleNamespace(create=lambda **kwargs: SimpleNamespace(
        content=[SimpleNamespace(text='{"outcomes": []}')],
        usage=SimpleNamespace(input_tokens=1, output_tokens=1, cache_creation_input_tokens=0,
                              cache_read_input_tokens=0))))
    changed = {
        "give up": (claim.settle, lambda state: claim.id not in state["claims"]),
        "deliver": (claim.settle, lambda state: item.id in state["injected"] and claim.id not in state["claims"]),
        "pick up": (lambda: claim.take([item]), lambda state: len(state["claims"][claim.id]["notes"]) == 2),
        "count": (lambda: attention._prepare_attention_job(store, cfg, "deploy", "s"),
                  lambda state: state["ticks"] == 1),
        "review": (lambda: attention._prepare_attention_job(store, cfg, "deploy", "s", force=True),
                   lambda state: state["ticks"] == 1),
        "turn off": (lambda: attention.set_runtime_enabled(store, False, conversation_id="s"),
                     lambda state: state["enabled"] is False),
        "inherit": (lambda: attention.clear_runtime_enabled(store, conversation_id="s"),
                    lambda state: "enabled" not in state),
        "grade": (lambda: reinforce.reinforce_session(store, cfg, "s", "a finished session", client=grader),
                  lambda state: state["reinforced_at"]),
    }
    act, took_effect = changed[write]
    act()
    other.join(10)
    state = attention._load_state(store, "s")
    assert took_effect(state)
    assert state["claims"][other_id[0]]["notes"] == [item.id], "one write undid another's"
    store.close()


def test_a_rule_withdrawn_while_the_judge_thinks_is_not_returned(tmp_path, monkeypatch):
    import kindex.attention as attention

    cfg = Config(data_dir=str(tmp_path / "data"), attention=AttentionConfig(enabled=True))
    store = Store(cfg)
    rule = store.add_node("Deploy checklist", node_type="directive")
    picked = attention.AttentionInjection(id=f"node:{rule}", title="Deploy checklist",
                                          message="Verify the build first.", reason="", confidence=0.9)
    monkeypatch.setattr(attention, "_prepare_attention_job",
                        lambda *args, **kwargs: {"job": {"candidates": [], "snippet": "deploy this"}})

    def judge(*args, **kwargs):
        store.invalidate_node(rule, invalidated_by="tester", disposition_code="lifted")
        return [picked], {}

    monkeypatch.setattr(attention, "judge_candidates", judge)
    assert attention.run_attention_check(store, cfg, None, "deploy this", "c")["injections"] == []
    assert not attention._load_state(store, "c")["injected"]
    store.close()


def _judge(candidate_id):
    """A model that always picks one candidate."""
    answer = json.dumps({"inject": [{"id": candidate_id, "message": "Verify the build first.",
                                     "reason": "deploying", "confidence": 0.9}]})
    usage = SimpleNamespace(input_tokens=1, output_tokens=1, cache_creation_input_tokens=0,
                            cache_read_input_tokens=0)
    reply = SimpleNamespace(content=[SimpleNamespace(text=answer)], usage=usage)
    return SimpleNamespace(messages=SimpleNamespace(create=lambda **kwargs: reply))


# ── What a scope withholds ────────────────────────────────────────────

QUERY = "valve order for the pump"
READS = {
    "search": lambda server: server.search(QUERY),
    "search by tag": lambda server: server.search(QUERY, tags="pump"),
    "context": lambda server: server.context(topic=QUERY),
    "context full": lambda server: server.context(topic=QUERY, level="full"),
    "context evidence": lambda server: server.context(topic=QUERY, level="evidence"),
    "ask": lambda server: server.ask(QUERY),
    "prime": lambda server: server.prime(topic=QUERY),
}


@pytest.mark.parametrize("read", READS)
def test_a_state_never_names_a_note_scoped_to_another_client(store, server, monkeypatch, read):
    """A rival or a replacement that this client may not read is said to exist,
    without its title, its id or its words."""
    monkeypatch.setenv("KIN_CLIENT", "claude")
    disputed = store.add_node("zqdisputed valve order for the pump", node_type="constraint", domains=["pump"])
    rival = store.add_node("zqsecretrival valve order for the pump", domains=["pump", "client:codex"])
    store.add_edge(disputed, rival, edge_type="contradicts")
    old = store.add_node("zqold valve order for the pump", node_type="constraint", domains=["pump"])
    new = store.supersede_node(old, "zqsecretnew valve order for the pump", reason="zqsecretreason")["id"]
    store.update_node(new, domains=["pump", "client:codex"])
    said = READS[read](server)
    assert "zqdisputed" in said
    for secret in ("zqsecretrival", "zqsecretnew", rival, new):
        assert secret not in said, said
    assert "another note, not shown here, contradicts it" in said
    if read != "prime":
        line = next(line for line in said.splitlines() if "zqold" in line)
        assert "ended" in line and "replaced" in line


def test_a_state_never_names_a_note_the_tag_filter_leaves_out(store, server):
    disputed = store.add_node("zqdisputed valve order for the pump", domains=["pump"])
    rival = store.add_node("zqrival valve order for the boiler", domains=["boiler"])
    store.add_edge(disputed, rival, edge_type="contradicts")
    assert "zqrival" in server.search(QUERY)
    for said in (server.search(QUERY, tags="pump"), server.list_nodes(tags="pump")):
        assert "zqdisputed" in said and "zqrival" not in said and rival not in said


def test_trusted_recall_never_names_an_unverified_rival(store, server):
    verified = store.add_node("zqverified valve order for the pump")
    store.verify_node(verified, verified_by="tester", prov_method="read")
    rival = store.add_node("zqunverified valve order for the pump")
    store.add_edge(verified, rival, edge_type="contradicts")
    for said in (server.search(QUERY, trusted_only=True), server.context(topic=QUERY, trusted_only=True)):
        assert "zqverified" in said and "zqunverified" not in said and rival not in said


# ── A small budget ────────────────────────────────────────────────────

def test_what_holds_never_makes_room_for_what_ended(store):
    """Every budget: the current notes read exactly as if nothing had ended,
    and the ended ones take only what is left."""
    from kindex.retrieve import _estimate_tokens, format_context_block, hybrid_search

    store.add_node("Valve order", node_type="constraint",
                   content="Open the valve before the pump starts, on every line in the plant.")
    lifted = store.add_node("Lifted valve order for the pump", node_type="constraint")
    withdraw(store, lifted)
    results = hybrid_search(store, QUERY)
    ended = [store.get_node(lifted)]
    marker = _estimate_tokens("\n\n[1 ended]\n")
    forms = set()
    for budget in range(10, 260, 4):
        alone = format_context_block(store, results, level="full", max_tokens_approx=budget)
        both = format_context_block(store, results, level="full", max_tokens_approx=budget, ended=ended)
        assert both.startswith(alone.rstrip()), budget
        added = both[len(alone.rstrip()):].strip()
        forms.add("named" if "Lifted valve" in added else added)
        assert added, "an ended match left out without a word"
        assert _estimate_tokens(both) <= max(budget, _estimate_tokens(alone) + marker), budget
        if "Lifted valve" in added or "search names them" in added:
            assert _estimate_tokens(both) <= budget
    assert forms == {"[1 ended]", "1 matching note no longer in force; search names them.", "named"}


@pytest.mark.parametrize("tool", ["context", "ask"])
def test_a_small_mcp_budget_keeps_the_current_note(store, server, tool):
    store.add_node("Valve order for the pump", content="Open the valve before the pump starts.")
    lifted = store.add_node("Lifted valve order for the pump")

    def read(budget):
        return (server.context(topic=QUERY, max_tokens=budget) if tool == "context"
                else server.ask(QUERY, max_tokens=budget))

    store.update_node(lifted, title="Nothing alike")
    store.update_node(lifted, content="")
    alone = {budget: read(budget) for budget in (74, 120, 400)}
    store.update_node(lifted, title="Lifted valve order for the pump")
    withdraw(store, lifted)
    for budget, before in alone.items():
        after = read(budget)
        assert ("before the pump starts" in after) == ("before the pump starts" in before), budget
        assert "ended" in after or "no longer in force" in after, budget


def test_directives_beside_the_evidence_say_their_state(store, server):
    one = store.add_node("Answer in French", node_type="directive", content="Always answer in French.")
    two = store.add_node("Answer in Welsh", node_type="directive", content="Always answer in Welsh.")
    store.add_edge(one, two, edge_type="contradicts")
    store.add_node("Valve order for the pump", content="Open the valve before the pump starts.")
    said = server.ask(QUERY)
    assert re.search(r"answer in French.*\[disputed: contradicts \"Answer in Welsh\"", said, re.S)


def test_an_answer_with_only_ended_matches_keeps_to_its_budget(store, server):
    for number in range(8):
        withdraw(store, store.add_node(f"Valve order {number} for the pump, with a title that runs on"))
    assert "Valve order 1" in server.ask(QUERY)
    short = server.ask(QUERY, max_tokens=40)
    assert "8 matching notes no longer in force" in short and "Valve order 1" not in short


# ── What ended takes no place from what holds ─────────────────────────


def test_recent_notes_are_found_behind_a_batch_of_withdrawals(store, server):
    store.add_node("Pump line three is live")
    for number in range(40):
        withdraw(store, store.add_node(f"Lifted order {number}"))
    said = server.context()
    assert "Pump line three is live" in said and "Lifted order" not in said


@pytest.mark.parametrize("end", ["withdrawn", "deprecated"])
def test_keyword_matches_are_found_behind_better_ones_that_ended(store, end):
    from kindex.retrieve import hybrid_search

    live = store.add_node("Notes on the plant", content="Among much else, a word about the valve. " + "x " * 200)
    for number in range(40):
        lifted = store.add_node(f"Valve valve {number}")
        if end == "withdrawn":
            withdraw(store, lifted)
        else:
            store.update_node(lifted, status="deprecated")
    assert [node["id"] for node in hybrid_search(store, "valve", top_k=5)] == [live]


def test_semantic_matches_are_found_behind_nearer_ones_that_ended(store, monkeypatch):
    sqlite_vec = pytest.importorskip("sqlite_vec")
    from kindex import vectors
    from kindex.retrieve import hybrid_search

    vectors._load_sqlite_vec(store)
    store.conn.execute(
        "CREATE VIRTUAL TABLE node_vectors USING vec0(node_id TEXT PRIMARY KEY, embedding float[2])")
    vectors._ensure_vector_meta_table(store)
    monkeypatch.setattr(vectors, "_embedding_index_mismatch", lambda store: False)
    monkeypatch.setattr(vectors, "ensure_vec_table", lambda store: True)
    monkeypatch.setattr(vectors, "is_available", lambda: True)
    monkeypatch.setattr(vectors, "embed_text", lambda *args, **kwargs: [1.0, 0.0])

    def place(title, embedding):
        node_id = store.add_node(title)
        store.conn.execute("INSERT INTO node_vectors (node_id, embedding) VALUES (?, ?)",
                           (node_id, sqlite_vec.serialize_float32(embedding)))
        store.conn.commit()
        return node_id

    live = place("Open the seal first", [0.8, 0.6])
    for number in range(20):
        withdraw(store, place(f"Lifted order {number}", [1.0, 0.0]))
    assert [node["id"] for node in hybrid_search(store, "startup sequence", top_k=3)] == [live]


def test_the_codebook_and_the_predicted_notes_leave_out_what_ended(store):
    from kindex.retrieve import generate_codebook, predict_tier2

    hit = store.add_node("Pump order")
    lifted = store.add_node("Lifted valve order", weight=0.9)
    store.add_edge(hit, lifted)
    withdraw(store, lifted)
    assert "Lifted valve order" not in generate_codebook(store, min_weight=0.1)[0]
    assert [node["id"] for node in predict_tier2(store, "pump", [store.get_node(hit)])] == [hit]


@pytest.mark.parametrize("audience, kept", [("team", True), ("org", False), ("public", False)])
def test_a_shared_export_leaves_out_the_reason(store, audience, kept, capsys):
    from kindex.cli import cmd_export

    lifted = store.add_node("Old rule", audience=audience)
    withdraw(store, lifted, "sam@example.com said so in /home/sam/notes.txt")
    data_dir = store.config.data_dir
    cmd_export(Namespace(audience=audience, format="jsonl", current_only=False, include_archived=True,
                         data_dir=data_dir, config=None, profile=None))
    [row] = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")]
    assert row["invalid_at"] and ("end_reason" in row["extra"]) is kept


# ── Dates and chains ──────────────────────────────────────────────────

EARLIEST, LATEST = "0001-01-01T00:00:00+14:00", "9999-12-31T23:59:59-14:00"


@pytest.mark.parametrize("value", [EARLIEST, LATEST, "2026-02-30T00:00:00Z", "soon", 7])
@pytest.mark.parametrize("field", ["valid_at", "invalid_at", "effective_from", "effective_until", "expires"])
def test_no_stored_date_stops_a_read(store, server, field, value):
    """Imported and old notes hold dates that no calendar can place."""
    rule = store.add_node("Valve order for the pump", node_type="constraint")
    if field in ("valid_at", "invalid_at"):
        store.conn.execute(f"UPDATE nodes SET {field} = ? WHERE id = ?", (value, rule))
        store.conn.commit()
    elif field == "expires":
        store.update_node(rule, extra={"expires": value})
    else:
        store.update_node(rule, extra={"kinbase": {field: value}})
    node = store.get_node(rule)
    state = state_of(store, node)
    assert isinstance(holds(node), bool) and state.holds == holds(node)
    if field in ("invalid_at", "effective_until"):
        assert state.name == "ended"
    elif field in ("valid_at", "effective_from"):
        assert state.name == "not yet"
    for read in READS.values():
        assert read(server)


def test_an_end_date_that_cannot_be_read_is_said(store):
    rule = store.add_node("Pump rule", extra={"expires": "when the pump is sold"})
    assert text_of(store, rule) == "check: its end date can't be read"


@pytest.fixture
def zone(monkeypatch):
    if not hasattr(time, "tzset"):
        pytest.skip("this platform cannot change its time zone")

    def move(name):
        monkeypatch.setenv("TZ", name)
        time.tzset()
    yield move
    monkeypatch.undo()
    time.tzset()


def test_days_are_the_reader_s_own(store, zone):
    """A note expires at the end of the reader's day, not at midnight in London,
    and a moment is shown as the day it was where the reader is."""
    zone("Pacific/Kiritimati")  # UTC+14
    rule = store.add_node("Pump rule", extra={"expires": "2026-07-01"})
    node = store.get_node(rule)
    assert holds(node, "2026-07-01T09:59:00Z") and not holds(node, "2026-07-01T10:01:00Z")
    withdrawn = store.add_node("Valve rule")
    store.invalidate_node(withdrawn, invalidated_by="t", disposition_code="x", invalid_at="2026-07-01T20:00:00Z")
    assert text_of(store, withdrawn).startswith("ended 2026-07-02")
    zone("Pacific/Pago_Pago")  # UTC-11
    assert holds(node, "2026-07-02T10:59:00Z") and not holds(node, "2026-07-02T11:01:00Z")
    assert text_of(store, withdrawn).startswith("ended 2026-07-01")


@pytest.mark.parametrize("lose", ["withdraw", "archive", "delete"])
def test_a_replacement_that_ends_does_not_revive_what_it_replaced(store, lose):
    old = store.add_node("Old rule")
    new = store.supersede_node(old, "New rule", reason="typo")["id"]
    if lose == "withdraw":
        withdraw(store, new)
    elif lose == "archive":
        store.update_node(new, status="archived")
    else:
        store.conn.execute("PRAGMA foreign_keys = OFF")
        store.conn.execute("DELETE FROM nodes WHERE id = ?", (new,))
        store.conn.commit()
    said = text_of(store, old)
    assert said.startswith("ended") and "there is no current replacement" in said
    assert not holds(store.get_node(old))


def test_a_loop_of_replacements_ends(store):
    one = store.add_node("Rule one")
    two = store.supersede_node(one, "Rule two", reason="a")["id"]
    store.update_node(two, extra={**store.get_node(two)["extra"], "superseded_by": one})
    assert "there is no current replacement" in text_of(store, one)


def test_a_link_alone_retires_nothing(store):
    """`supersedes` drawn by hand is a relation; only a replacement retires."""
    old, new = store.add_node("Old rule"), store.add_node("New rule")
    store.add_edge(new, old, edge_type="supersedes")
    assert text_of(store, old) == text_of(store, new) == "current"


def test_the_first_of_two_ends_and_the_last_of_two_starts_are_the_ones_given(store):
    both = store.add_node("Old rule", extra={"expires": "2026-06-30"})
    withdraw(store, both)
    assert text_of(store, both) == "ended 2026-06-30: that was its last day, reason: the pump was sold"
    waiting = store.add_node("New rule", extra={"kinbase": {
        "effective_from": "2098-05-05T12:00:00Z"}})
    store.conn.execute("UPDATE nodes SET valid_at = ? WHERE id = ?", ("2097-05-05T12:00:00Z", waiting))
    assert text_of(store, waiting) == "not yet: starts 2098-05-05"
