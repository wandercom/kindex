"""Every read of a note says whether the note still holds.

One graph holds a rule in each state. Each way of reading the graph, on the
MCP server and the command line, is checked against each state: a live rule is
shown, and a rule that ended, has not begun, is disputed or lost its file is
never shown without saying so.
"""

import datetime
import json
import os
import re
import subprocess
import sys
from functools import partial

import pytest

from kindex.config import Config
from kindex.store import Store

QUERY = "pump rule valve opens before pump starts"
LONG_AGO = "2026-07-01T12:00:00Z"
FAR_OFF = "2999-01-01T12:00:00Z"
YESTERDAY = (datetime.date.today() - datetime.timedelta(days=1)).isoformat()

LIVE = ("current", "verified", "replacing")
#: What the text beside a rule in each other state must say.
SAYS = {
    "archived": r"ended: archived",
    "expired": rf"ended {YESTERDAY}",
    "withdrawn": r"ended 2026-07-01: withdrawn, reason: the pump was sold",
    "replaced": r"ended [\d-]{10}: replaced by .*\(id=.*reason: burst seal",
    "notyet": r"not yet: starts 2999-01-01",
    "stale": r"check: the file it describes has changed",
    "sidea": r"disputed: contradicts .*zqsideb.*neither is settled",
    "sideb": r"disputed: contradicts .*zqsidea.*neither is settled",
}
STATES = (*LIVE, *SAYS)
ENDED = ("archived", "expired", "withdrawn", "replaced", "notyet")


def build(data_dir, workspace):
    """The graph under test; returns the id of each state's rule."""
    from kindex.referent import hash_file, stale_sweep

    workspace.mkdir(parents=True, exist_ok=True)
    watched = workspace / "pump.toml"
    watched.write_text("rate = 5\n")
    store = Store(Config(data_dir=str(data_dir)))
    ids = {}
    for state in STATES:
        if state == "replacing":
            continue
        binding = {}
        if state == "stale":
            binding = {"referent": {"path": str(watched), "digest_scope": "file",
                                    "content_digest": hash_file(watched)}}
        ids[state] = store.add_node(
            f"zq{state} valve opens before the pump starts", node_type="constraint", domains=["pump"],
            content=f"Pump rule for valve zq{state}: it opens before the pump starts, on every line.",
            extra={"expires": YESTERDAY} if state == "expired" else None, **binding)
    store.verify_node(ids["verified"], verified_by="tester", prov_method="read")
    store.update_node(ids["archived"], status="archived")
    store.invalidate_node(ids["withdrawn"], invalidated_by="tester",
                          disposition_code="the pump was sold", invalid_at=LONG_AGO)
    store.conn.execute("UPDATE nodes SET valid_at = ? WHERE id = ?", (FAR_OFF, ids["notyet"]))
    store.conn.commit()
    store.add_edge(ids["sidea"], ids["sideb"], edge_type="contradicts")
    ids["replacing"] = store.supersede_node(
        ids["replaced"], "zqreplacing valve opens after the pump starts, a pump rule for every line",
        reason="burst seal")["id"]
    watched.write_text("rate = 9\n")
    stale_sweep(store)
    store.close()
    return ids


def mcp_reads(ids):
    """Each MCP read as ``name -> call``; ``show`` returns one text per state."""
    import kindex.mcp_server as server

    return {
        "search": partial(server.search, QUERY, top_k=20),
        "search trusted_only": partial(server.search, QUERY, top_k=20, trusted_only=True),
        "search include_archived": partial(server.search, QUERY, top_k=20, include_archived=True),
        "ask": partial(server.ask, QUERY),
        "context": partial(server.context, topic=QUERY),
        "context full": partial(server.context, topic=QUERY, level="full"),
        "context executive": partial(server.context, topic=QUERY, level="executive"),
        "context index": partial(server.context, topic=QUERY, level="index"),
        "context evidence": partial(server.context, topic=QUERY, level="evidence"),
        "context without a topic": server.context,
        "list_nodes": partial(server.list_nodes, tags="pump"),
        "show": lambda: PAGE.join(server.show(node_id) for node_id in ids.values()),
        "recent resource": server.resource_recent,
        "prime": partial(server.prime, topic=QUERY),
    }


CLI_READS = {
    "kin search": ["search", QUERY, "--top-k", "20"],
    "kin search --json": ["search", QUERY, "--top-k", "20", "--json"],
    "kin ask": ["ask", QUERY],
    "kin context": ["context", "--topic", QUERY, "--depth", "20"],
    "kin context json": ["context", "--topic", QUERY, "--depth", "20", "--format", "json"],
    "kin show": ["show"],
    "kin list": ["list", "--tags", "pump"],
    "kin list --json": ["list", "--tags", "pump", "--json"],
    "kin recent": ["recent", "--n", "20"],
    "kin status": ["status", "--type", "constraint"],
    "kin prime": ["prime", "--topic", QUERY],
    "session start": ["prime", "--topic", QUERY, "--for", "hook"],
}

#: Between the pages of a read that shows one note at a time.
PAGE = "\n\n=====\n\n"
#: Reads that answer a question: a match is always accounted for.
ANSWERS = ("search", "search include_archived", "ask", "context", "context full", "context evidence",
           "kin search", "kin search --json", "kin ask", "kin context", "kin context json")
#: Reads that list notes whatever their state.
LISTS = ("list_nodes", "show", "kin show", "kin list", "kin list --json", "kin recent", "recent resource")
#: The two smallest tiers run every note together on one line, title first.
ONE_LINE = ("context index", "context executive")


def run_cli(args, data_dir, home):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("KIN_", "CLAUDE", "CODEX", "XDG_"))}
    home.mkdir(exist_ok=True)
    done = subprocess.run([sys.executable, "-m", "kindex.cli", *args, "--data-dir", str(data_dir)],
                          input="", capture_output=True, text=True, timeout=120, cwd=home, env={**env, "HOME": str(home)})
    assert done.returncode == 0, done.stderr
    # What was done today is history, not a statement of what holds.
    return re.sub(r"### Recent activity.*?(?=\n###|\Z)", "", done.stdout, flags=re.S) + (
        done.stderr if "--json" in args else "")


def entries(read, text, state, ids):
    """The passages that present a state's rule as their subject."""
    if read in ONE_LINE:
        return [note for note in re.split(r"(?=\bzq[a-z]+ valve opens )", text)
                if note.startswith(f"zq{state} ")]
    found = []
    if re.match(r"\{|\[\s*\{", text):
        document, end = json.JSONDecoder().raw_decode(text)
        rows = document if isinstance(document, list) else document["results"] + document.get("ended", [])
        found = [json.dumps(row, ensure_ascii=False) for row in rows if row["id"] == ids[state]]
        text = text[end:]
    pages = [page for page in text.split(PAGE) if re.search(rf"ID:\W* {ids[state]}\n", page)]
    if pages:
        return pages
    blocks = re.split(r"\n(?=\s*(?:- |\d+\. |#+ |\[|! |\d{4}-))|\n\n", text)
    # A note named inside another's entry (its rival, what it replaced) is not its own entry.
    return found + [block for block in blocks
                    if (at := re.search(r"zq([a-z]+)", block)) and at.group(1) == state]


def verdict(read, state, text, ids):
    """"" when the read treats the state correctly, else what is wrong."""
    found = entries(read, text, state, ids)
    if state in LIVE:
        if any(re.search(r"\b(ended|not yet|disputed|check):? ", entry.split("zq", 1)[0])
               or re.search(r"State:\W*(ended|not yet|disputed|check)\b", entry)
               or re.search(r"[\[)\"]:? ?(ended|not yet|disputed|check)\b", entry) for entry in found):
            return "a live rule is marked"
        if read in ANSWERS + LISTS and not found:
            return "a live rule is missing"
        return ""
    # On one line there is room for the word, not the story.
    says = SAYS[state] if read not in ONE_LINE else SAYS[state].split(":")[0]
    unmarked = [entry for entry in found if not re.search(says, entry, re.S)]
    if read == "search trusted_only":
        return "shown as trusted" if found else ""
    if unmarked:
        return f"shown without its state: {unmarked[0][:160]!r}"
    if not found and read in LISTS:
        return "missing"
    if not found and read in ANSWERS and not (state == "replaced" and entries(read, text, "replacing", ids)):
        # `replaced` may be left out only because its replacement is there.
        return "left out without a word"
    if found and state in ENDED and read in ("prime", "kin prime", "session start", "kin status", "context without a topic"):
        return "an ended rule is among the current ones"
    return ""


def table(data_dir, workspace, home):
    """``{(read, state): verdict}`` for the whole table."""
    import kindex.mcp_server as server

    ids = build(data_dir, workspace)
    texts = {}
    config = Config(data_dir=str(data_dir))
    server._store, server._config = Store(config), config
    try:
        for name, call in mcp_reads(ids).items():
            texts[name] = call()
    finally:
        server._store.close()
        server._store = server._config = None
    for name, args in CLI_READS.items():
        texts[name] = (PAGE.join(run_cli(["show", node_id], data_dir, home) for node_id in ids.values())
                       if name == "kin show" else run_cli(args, data_dir, home))
    return {(read, state): verdict(read, state, text, ids)
            for read, text in texts.items() for state in STATES}, texts


def test_every_read_says_whether_every_rule_still_holds(tmp_path, monkeypatch):
    pytest.importorskip("mcp", reason="mcp not installed")
    monkeypatch.chdir(tmp_path)
    results, texts = table(tmp_path / "data", tmp_path / "work", tmp_path / "home")
    wrong = {cell: problem for cell, problem in results.items() if problem}
    assert not wrong, "\n".join(f"{read} / {state}: {problem}" for (read, state), problem in wrong.items())


@pytest.fixture
def store(tmp_path):
    opened = Store(Config(data_dir=str(tmp_path / "data")))
    yield opened
    opened.close()


def test_a_rule_that_ended_is_the_only_match(store):
    """Search must not answer "nothing" when it knows the rule was lifted."""
    from kindex.retrieve import ended_lines, ended_matches, format_context_block, hybrid_search

    rule = store.add_node("No deploys on Fridays", node_type="constraint")
    store.invalidate_node(rule, invalidated_by="tester", disposition_code="the freeze is over")

    results = hybrid_search(store, "deploys on Fridays")
    ended = ended_matches(store, "deploys on Fridays", results)
    assert results == [] and [node["id"] for node in ended] == [rule]
    assert "withdrawn, reason: the freeze is over" in ended_lines(store, ended)[0]
    block = format_context_block(store, results, ended=ended)
    assert "No current notes match" in block and "No deploys on Fridays" in block


def test_the_ended_list_counts_what_it_leaves_out(store):
    from kindex.retrieve import ENDED_SHOWN, ended_lines, ended_section

    ended = []
    for i in range(ENDED_SHOWN + 3):
        node_id = store.add_node(f"Lifted rule {i}", extra={"expires": YESTERDAY})
        ended.append(store.get_node(node_id))
    lines = ended_lines(store, ended)
    whole = ended_section(lines, len(ended))
    assert whole.count("Lifted rule") == ENDED_SHOWN and whole.endswith("- and 3 more")
    short = ended_section(lines, len(ended), lambda text: len(text) < 320)
    assert short.count("Lifted rule") == 2 and short.endswith("- and 6 more")
    assert ended_section(lines, len(ended), lambda text: len(text) < 80) == (
        "8 matching notes no longer in force; search names them.")
    assert ended_section(lines, len(ended), lambda text: False) == "[8 ended]"


def test_verifying_a_withdrawn_note_makes_it_current_again(store):
    from kindex.trust import state_of

    rule = store.add_node("Pump rule")
    store.invalidate_node(rule, invalidated_by="tester", disposition_code="a mistake")
    assert state_of(store, store.get_node(rule)).name == "ended"
    store.verify_node(rule, verified_by="tester", prov_method="read", invalid_at=None)
    restored = state_of(store, store.get_node(rule))
    assert restored.text() == "current", "the old reason must not outlive the withdrawal"


def test_a_reason_logged_before_it_was_kept_on_the_note_is_still_read(store):
    from kindex.trust import state_of

    rule = store.add_node("Pump rule")
    store.invalidate_node(rule, invalidated_by="tester", disposition_code="seal replaced")
    store.conn.execute("UPDATE nodes SET extra = json_remove(extra, '$.end_reason') WHERE id = ?", (rule,))
    store.conn.commit()
    assert "reason: seal replaced" in state_of(store, store.get_node(rule)).text()


def test_a_replaced_note_names_the_one_that_holds_now(store):
    """Two replacements in a row point at the last one, not at another ended note."""
    from kindex.trust import state_of

    first = store.add_node("Rule one")
    second = store.supersede_node(first, "Rule two", reason="typo")["id"]
    third = store.supersede_node(second, "Rule three", reason="new pump")["id"]
    text = state_of(store, store.get_node(first)).text()
    assert third in text and second not in text and text.endswith("reason: typo")


def test_a_dispute_ends_when_one_side_does(store):
    from kindex.trust import state_of

    left, right = store.add_node("Opens before"), store.add_node("Opens after")
    store.add_edge(left, right, edge_type="contradicts")
    assert state_of(store, store.get_node(left)).name == "disputed"
    store.invalidate_node(right, invalidated_by="tester", disposition_code="wrong")
    assert state_of(store, store.get_node(left)).text() == "current"


def test_a_note_holds_through_its_last_day_and_says_when_it_ends(store):
    from kindex.trust import state_of

    today = datetime.date.today().isoformat()
    rule = store.add_node("Holiday rule", extra={"expires": today})
    assert state_of(store, store.get_node(rule)).text() == f"current: until {today}"


def test_session_start_says_how_many_rules_it_leaves_out(store):
    """Ten rules fit; an ended one takes no place, and the rest are counted."""
    from kindex.hooks import STANDING_RULES_SHOWN, prime_context

    for i in range(STANDING_RULES_SHOWN + 3):
        store.add_node(f"Standing rule number {i}", node_type="constraint")
    lifted = store.add_node("Lifted standing rule", node_type="constraint")
    store.invalidate_node(lifted, invalidated_by="tester", disposition_code="lifted")
    text = prime_context(store, topic="nothing matches this", max_tokens=4000)
    assert text.count("- [warn] Standing rule number") == STANDING_RULES_SHOWN
    assert "10 of 13" in text and "[warn] Lifted standing rule" not in text
