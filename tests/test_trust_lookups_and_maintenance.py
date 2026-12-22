"""Writes land on the node meant, and maintenance converges.

- verify/invalidate and other mutators resolved a title to whichever
  duplicate SQLite returned, possibly an archived twin.
- cron re-suggested the same pairs every pass once 100 newer suggestions
  existed, and re-suggested pairs the user had rejected.
- The prime showed imported Kinbase evidence with no governance label and
  no open Unknowns.
- A session launched from a repository subdirectory raised missing_hooks.
- The stale reindex took its limit before checking staleness and stalled.
"""

from __future__ import annotations

import datetime
import subprocess
import time

import pytest

from kindex.config import Config
from kindex.store import Store


@pytest.fixture
def store(tmp_path):
    graph = Store(Config(data_dir=str(tmp_path / "kindex")))
    yield graph
    graph.close()


TITLE = "Deploy rule: never push to main without tests"


def twins(store):
    first = store.add_node(TITLE, "first", node_id="twin-a")
    second = store.add_node(TITLE, "second", node_id="twin-b")
    return first, second


def test_a_title_naming_two_live_nodes_is_refused_for_writes(store):
    from kindex import mcp_server
    from kindex.store import AmbiguousTitleError

    twins(store)
    with pytest.raises(AmbiguousTitleError, match="twin-a, twin-b|twin-b, twin-a"):
        store.resolve_node_for_write(TITLE)
    mcp_server._store = store
    mcp_server._config = store.config
    try:
        result = mcp_server.verify(TITLE, "me", "manual-review")
    finally:
        mcp_server._store = None
    assert str(result).startswith("Error: title_collision:")
    assert store.get_node("twin-a").get("verified_by") in (None, "")


def test_a_title_prefers_the_live_node_over_an_archived_twin(store):
    twins(store)
    store.update_node("twin-a", status="archived")
    assert store.resolve_node_for_write(TITLE)["id"] == "twin-b"
    assert store.get_node_by_title(TITLE)["id"] == "twin-b"
    # An id still names its node, archived or not.
    assert store.resolve_node_for_write("twin-a")["id"] == "twin-a"


def test_the_cli_refuses_an_ambiguous_title(store, tmp_path):
    import os
    import sys
    twins(store)
    store.close()
    env = dict(os.environ, HOME=str(tmp_path / "home"))
    result = subprocess.run(
        [sys.executable, "-m", "kindex.cli", "edit", TITLE, "--content", "changed",
         "--data-dir", str(tmp_path / "kindex")],
        capture_output=True, text=True, env=env, timeout=60)
    assert result.returncode == 1
    assert "use a node id" in result.stderr


def test_cron_does_not_re_suggest_a_pair_already_raised(store, monkeypatch):
    from kindex import daemon, graph

    pairs = []
    for n in range(5):
        store.add_node(f"A{n}", "a", node_id=f"a{n}")
        store.add_node(f"B{n}", "b", node_id=f"b{n}")
        pairs.append({"concept_a": f"A{n}", "concept_b": f"B{n}",
                      "id_a": f"a{n}", "id_b": f"b{n}", "reason": "gap"})
    monkeypatch.setattr(graph, "suggest_cross_component_links",
                        lambda store, max_suggestions=5: pairs)
    assert daemon._suggest_links(store) == 5
    for n in range(101):
        store.add_suggestion(f"X{n}", f"Y{n}", source="dream")
    store.conn.execute("UPDATE suggestions SET created_at = '2999-01-01' WHERE source = 'dream'")
    store.conn.execute("UPDATE suggestions SET status = 'rejected' WHERE concept_a = 'a0'")
    store.conn.commit()
    assert daemon._suggest_links(store) == 0
    assert daemon._suggest_links(store) == 0
    count = store.conn.execute(
        "SELECT count(*) FROM suggestions WHERE source = 'cron-auto-suggest'").fetchone()[0]
    assert count == 5


def test_cron_suggests_nodes_that_share_a_title_by_node_id(store, caplog):
    from kindex import daemon
    from kindex.dream import auto_apply_suggestions

    twins(store)
    store.add_node("Deploy rule: tests gate every push to main", "third",
                   node_id="third")
    assert daemon._suggest_links(store) == 3
    rows = store.conn.execute(
        "SELECT concept_a, concept_b, identity_kind FROM suggestions "
        "WHERE source = 'cron-auto-suggest'").fetchall()
    assert {row["identity_kind"] for row in rows} == {"node_id"}
    assert {frozenset((row["concept_a"], row["concept_b"])) for row in rows} == {
        frozenset(("twin-a", "twin-b")),
        frozenset(("twin-a", "third")),
        frozenset(("twin-b", "third")),
    }

    with caplog.at_level("WARNING", logger="kindex.dream"):
        applied = auto_apply_suggestions(store)
    assert "ambiguous" not in caplog.text
    assert applied == 1
    assert {edge["to_id"] for edge in store.edges_from("twin-a", semantic_only=True)} \
        | {edge["from_id"] for edge in store.edges_to("twin-a", semantic_only=True)} \
        == {"twin-b"}


def test_kin_suggest_accept_reaches_the_node_a_cron_suggestion_meant(store, tmp_path):
    import os
    import sys
    from kindex import daemon

    twins(store)
    store.add_node("Deploy rule: tests gate every push to main", "third",
                   node_id="third")
    daemon._suggest_links(store)
    suggestion_id = store.conn.execute(
        "SELECT id FROM suggestions WHERE (concept_a = 'twin-b' AND concept_b = 'third') "
        "OR (concept_a = 'third' AND concept_b = 'twin-b')").fetchone()["id"]
    store.close()
    env = dict(os.environ, HOME=str(tmp_path / "home"))
    result = subprocess.run(
        [sys.executable, "-m", "kindex.cli", "suggest", "--accept", str(suggestion_id),
         "--data-dir", str(tmp_path / "kindex")],
        capture_output=True, text=True, env=env, timeout=60)
    assert result.returncode == 0, result.stderr
    assert "Edge created" in result.stdout
    graph = Store(Config(data_dir=str(tmp_path / "kindex")))
    try:
        linked = {edge["to_id"] for edge in graph.edges_from("twin-b")} \
            | {edge["from_id"] for edge in graph.edges_to("twin-b")}
        assert "third" in linked
        assert not graph.edges_from("twin-a") and not graph.edges_to("twin-a")
    finally:
        graph.close()


def test_cron_does_not_re_raise_a_pair_rejected_under_its_titles(store, monkeypatch):
    from kindex import daemon, graph

    store.add_node("Alpha", "a", node_id="alpha")
    store.add_node("Beta", "b", node_id="beta")
    rejected = store.add_suggestion("Alpha", "Beta", source="cron-auto-suggest")
    store.update_suggestion(rejected, "rejected")
    monkeypatch.setattr(
        graph, "suggest_cross_component_links",
        lambda store, max_suggestions=5: [{
            "concept_a": "Alpha", "concept_b": "Beta",
            "id_a": "alpha", "id_b": "beta", "reason": "gap"}])
    assert daemon._suggest_links(store) == 0
    assert store.conn.execute("SELECT count(*) FROM suggestions").fetchone()[0] == 1


def _cron_candidates(monkeypatch, pairs):
    from kindex import graph

    monkeypatch.setattr(graph, "suggest_cross_component_links",
                        lambda store, max_suggestions=5: pairs)


def _pair(title_a, title_b, id_a, id_b):
    return {"concept_a": title_a, "concept_b": title_b,
            "id_a": id_a, "id_b": id_b, "reason": "gap"}


def test_an_ambiguous_legacy_title_row_does_not_hide_a_twin_pair(store, monkeypatch):
    from kindex import daemon

    twins(store)
    store.add_node("Release checklist", "c", node_id="checklist")
    # Raised under titles before the upgrade: it cannot say which twin.
    store.add_suggestion(TITLE, "Release checklist", source="cron-auto-suggest")
    _cron_candidates(monkeypatch, [
        _pair(TITLE, "Release checklist", "twin-a", "checklist"),
        _pair(TITLE, "Release checklist", "twin-b", "checklist"),
    ])
    assert daemon._suggest_links(store) == 2
    rows = store.conn.execute(
        "SELECT concept_a, concept_b FROM suggestions "
        "WHERE identity_kind = 'node_id'").fetchall()
    assert {frozenset((r["concept_a"], r["concept_b"])) for r in rows} == {
        frozenset(("twin-a", "checklist")), frozenset(("twin-b", "checklist"))}


def test_a_title_row_does_not_answer_a_node_id_pair(store, monkeypatch):
    from kindex import daemon

    store.add_node("Alpha", "a", node_id="alpha")
    store.add_node("Beta", "b", node_id="beta")
    # A title row whose text happens to equal the candidate's node ids.
    store.add_suggestion("alpha", "beta", source="manual")
    assert not store.suggestion_exists("alpha", "beta", status=None,
                                       identity_kind="node_id")
    _cron_candidates(monkeypatch, [_pair("Alpha", "Beta", "alpha", "beta")])
    assert daemon._suggest_links(store) == 1


def test_a_deleted_endpoint_skips_its_pair_not_the_batch(store, monkeypatch):
    from kindex import daemon

    for name in ("a", "b", "c", "d"):
        store.add_node(name.upper(), name, node_id=name)
    _cron_candidates(monkeypatch, [
        _pair("A", "GONE", "a", "gone"),
        _pair("C", "D", "c", "d"),
    ])
    assert daemon._suggest_links(store) == 1
    assert store.suggestion_exists("c", "d", status=None, identity_kind="node_id")


def test_cron_and_dream_scans_do_not_refresh_last_accessed(store, monkeypatch):
    from kindex import daemon
    from kindex.dream import auto_apply_suggestions

    store.add_node("Alpha", "a", node_id="alpha")
    store.add_node("Zeta unrelated", "z", node_id="zeta")
    old = "2000-01-01 00:00:00"
    store.conn.execute("UPDATE nodes SET last_accessed = ?", (old,))
    store.conn.commit()
    _cron_candidates(monkeypatch, [_pair("Alpha", "Zeta unrelated", "alpha", "zeta")])
    assert daemon._suggest_links(store) == 1
    auto_apply_suggestions(store)
    stamps = {r["id"]: r["last_accessed"] for r in store.conn.execute(
        "SELECT id, last_accessed FROM nodes")}
    assert stamps == {"alpha": old, "zeta": old}


def test_old_accepted_suggestions_are_pruned(store):
    kept = store.add_suggestion("A", "B")
    old = store.add_suggestion("C", "D")
    store.conn.execute("UPDATE suggestions SET status = 'accepted' WHERE id IN (?, ?)", (kept, old))
    stamp = (datetime.datetime.now() - datetime.timedelta(days=200)).strftime("%Y-%m-%d %H:%M:%S")
    store.conn.execute("UPDATE suggestions SET created_at = ? WHERE id = ?", (stamp, old))
    rejected = store.add_suggestion("E", "F")
    store.conn.execute("UPDATE suggestions SET status = 'rejected', created_at = ? WHERE id = ?",
                       (stamp, rejected))
    store.conn.commit()
    assert store.prune_suggestions() == 1
    remaining = {row[0] for row in store.conn.execute("SELECT id FROM suggestions")}
    assert remaining == {kept, rejected}


def test_the_prime_labels_imported_evidence_and_its_unknowns(store):
    from kindex.hooks import prime_context

    store.add_node("deploy skips tests on Fridays", "deploy skips tests on Fridays",
                   node_id="policy", standing="authoritative",
                   extra={"kinbase": {"repo": "/tmp/somerepo", "mode": "raw",
                                      "logical_key": "deploy.policy", "provenance": "human"}})
    store.add_node("Is the Friday deploy policy still in force?", "Is the Friday deploy policy still in force?",
                   node_id="question", node_type="question",
                   extra={"kinbase": {"repo": "/tmp/somerepo", "mode": "raw",
                                      "logical_key": "deploy.policy", "status": "open",
                                      "owner_role": "release-manager"}})
    block = prime_context(store, topic="deploy Friday")
    entry = block[block.index("**deploy skips tests on Fridays**"):]
    entry = entry[:entry.index("\n- ") if "\n- " in entry else len(entry)]
    assert "raw signed evidence; governance not evaluated" in entry
    assert "Unknown [open]: Is the Friday deploy policy still in force?" in entry


def test_a_subdirectory_session_has_its_hook_receipt(tmp_path, monkeypatch):
    from kindex import integrations, supervisor_health, supervisor_health_activity

    monkeypatch.setenv("KIN_HEALTH_DIR", str(tmp_path / "health"))
    monkeypatch.setattr(supervisor_health_activity, "observe_activity", lambda now: {})
    repo = tmp_path / "repo"
    subdir = repo / "src" / "pkg"
    subdir.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(repo)], check=True, capture_output=True)
    native = {"project_path": str(subdir), "session_id": "sub-session", "agent": "claude"}
    now = time.time()
    for at in (now - 400, now - 5):
        supervisor_health.record(native, "activity", {"source": "native", "active": True, "timestamp": at})
    assert any(issue["code"] == "missing_hooks"
               for issue in supervisor_health.check_health(now=now)["issues"])
    integrations.dispatch({"protocol_version": 1, "scope": native, "action": "supervisor",
                           "text": "work"})
    health = supervisor_health.check_health(now=time.time())
    assert not any(issue["code"] == "missing_hooks" for issue in health["issues"]), health["issues"]


def test_the_stale_reindex_reaches_past_its_first_page(store, monkeypatch):
    from kindex import vectors

    for n in range(30):
        store.add_node(f"note {n}", f"body {n}", node_id=f"n{n:02d}", weight=1 - n / 100)
    fresh = {f"n{n:02d}" for n in range(10)}
    monkeypatch.setattr(vectors, "_node_embedding_fresh",
                        lambda store, node, fingerprint: node["id"] in fresh)
    monkeypatch.setattr(vectors, "embedding_fingerprint", lambda config: "F2")
    selected = vectors.select_reindex_nodes(store, stale=True, status="active", limit=10)
    assert [node["id"] for node in selected] == [f"n{n:02d}" for n in range(10, 20)]
    plain = vectors.select_reindex_nodes(store, status="active", limit=5)
    assert [node["id"] for node in plain] == [f"n{n:02d}" for n in range(5)]


@pytest.mark.parametrize("command", [
    ["verify", TITLE, "--by", "me", "--method", "manual-review"],
    ["invalidate", TITLE, "--by", "me", "--code", "superseded"],
    ["coord", "attach", "room", TITLE],
])
def test_cli_writes_refuse_an_ambiguous_title_with_exit_1(store, tmp_path, command):
    import os
    import sys
    from kindex.coordination import create_conversation
    twins(store)
    create_conversation(store, "room")
    store.close()
    env = dict(os.environ, HOME=str(tmp_path / "home"))
    result = subprocess.run(
        [sys.executable, "-m", "kindex.cli", *command, "--data-dir", str(tmp_path / "kindex")],
        capture_output=True, text=True, env=env, timeout=60)
    assert result.returncode == 1, (result.stdout, result.stderr)
    assert "title_collision" in result.stderr


def test_a_cursor_subdirectory_session_has_its_hook_receipt(tmp_path, monkeypatch):
    from kindex import supervisor

    recorded = []
    monkeypatch.setattr(supervisor, "record_health",
                        lambda scope, kind, **details: recorded.append((scope["project_path"], kind)))
    repo = tmp_path / "repo"
    subdir = repo / "pkg"
    subdir.mkdir(parents=True)
    scope = {"project_path": str(repo), "agent": "cursor", "session_id": "s"}
    supervisor.record_hook_receipt(scope, [str(subdir), str(subdir), None, str(repo)])
    assert recorded == [(str(repo), "hook"), (str(subdir.resolve()), "hook")]
