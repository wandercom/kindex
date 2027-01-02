"""Cluster identity must survive unrelated display-title collisions."""

import hashlib
import json
import sqlite3
import subprocess
import sys
from contextlib import closing

import pytest

from kindex import dream, dream_deep
from kindex.config import Config
from kindex.locks import lock_node, unlock_node
from kindex.store import Store


@pytest.fixture
def local_summary(monkeypatch):
    def summarise(cluster, *, timeout):
        return {"title": "Final beat", "content": "Lift the moon on the last cue."}

    monkeypatch.setattr(dream_deep, "_llm_summarise_cluster", summarise)


def _evidence(store, cue_id, curtain_title, curtain_content):
    curtain = store.get_node("curtain")
    assert curtain["status"] == "active"
    assert curtain["title"] == curtain_title
    assert curtain["content"] == curtain_content

    supports = [
        source for source in ("rope", "light")
        for edge in store.edges_from(source)
        if edge["to_id"] == "moon" and edge["type"] == "supports"
    ]
    assert supports == ["rope", "light"]
    summaries = [
        node for node in store.all_nodes()
        if node["prov_source"] == dream_deep.CLUSTER_SUMMARY_SOURCE
    ]
    assert len(summaries) == 1
    summary = summaries[0]
    assert summary["status"] == "active"
    signature = hashlib.sha256(f"{cue_id}\nlight\nmoon\nrope".encode()).hexdigest()
    assert summary["extra"]["cluster_signature"] == signature
    assert summary["content"] == "Lift the moon on the last cue."
    assert store.resolve_node_for_write(curtain_title)["id"] == "curtain"
    assert summary["id"] != "curtain"
    members = sorted(
        edge["to_id"] for edge in store.edges_from(summary["id"])
        if edge["type"] == "context_of"
    )
    assert members == [cue_id, "light", "moon", "rope"]
    return summary["id"], (len(supports), len(summaries), len(members))


def _organize(path, reverse, seed, curtain_title, curtain_content, staged):
    config = Config(data_dir=str(path))
    with closing(Store(config)) as store:
        # Vary the member signature independently of support insertion order.
        cue_id = f"cue-{seed}"
        store.add_node("Cue sheet", node_id=cue_id, domains=["stage"])
        store.add_node("Lift the moon", node_id="moon", domains=["stage"])
        store.add_edge(cue_id, "moon")
        notes = [("rope", "Check rigging"), ("light", "Spotlight ready")]
        if reverse:
            notes.reverse()
        for key, title in notes:
            store.add_node(title, node_id=key, domains=["stage"])
            store.add_edge(key, "moon", edge_type="supports")
        if staged:
            dream_deep.dream_deep(config, store)
        store.add_node(curtain_title, curtain_content, node_id="curtain")
        if not staged:
            dream_deep.dream_deep(config, store)
        first = _evidence(store, cue_id, curtain_title, curtain_content)

    with closing(Store(config)) as store:
        assert dream_deep.dream_deep(config, store)["cluster_summaries"] == 0
        for cycle in (dream.dream_lightweight, dream.dream_full):
            cycle(config, store)
            assert _evidence(store, cue_id, curtain_title, curtain_content) == first
        assert dream_deep.dream_deep(config, store)["cluster_summaries"] == 0
        assert _evidence(store, cue_id, curtain_title, curtain_content) == first
    return first[1]


@pytest.mark.parametrize("reverse", [False, True], ids=["rope-first", "light-first"])
@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("curtain_title", ["Final beat", "Curtain call"])
@pytest.mark.parametrize("curtain_content", [
    "Close the velvet curtain.",
    "Lift the curtain on the last cue.",
])
def test_cluster_identity(tmp_path, local_summary, reverse, seed, curtain_title, curtain_content):
    args = reverse, seed, curtain_title, curtain_content
    batch = _organize(tmp_path / "batch", *args, staged=False)
    staged = _organize(tmp_path / "staged", *args, staged=True)
    assert staged == batch == (2, 1, 4)


def test_disjoint_clusters_keep_identical_summaries(tmp_path, local_summary):
    config = Config(data_dir=str(tmp_path))
    groups = [("moon", "rope", "cue", "light"), ("rain", "drum", "wind", "mist")]

    def memberships(store):
        return {
            node["id"]: sorted(
                edge["to_id"] for edge in store.edges_from(node["id"])
                if edge["type"] == "context_of"
            )
            for node in store.all_nodes(status="active")
            if node["prov_source"] == dream_deep.CLUSTER_SUMMARY_SOURCE
        }

    with closing(Store(config)) as store:
        for group in groups:
            for key in group:
                store.add_node(key, node_id=key, domains=[group[0]])
            for key in group[1:]:
                store.add_edge(key, group[0])
        assert dream_deep.dream_deep(config, store)["cluster_summaries"] == 2
        first = memberships(store)
        assert sorted(first.values()) == sorted(sorted(group) for group in groups)
        for summary_id, members in first.items():
            signature = hashlib.sha256("\n".join(members).encode()).hexdigest()
            assert store.get_node(summary_id)["title"] == f"{signature[:8]} · Final beat"

    with closing(Store(config)) as store:
        assert dream_deep.dream_deep(config, store)["cluster_summaries"] == 0
        for cycle in (dream.dream_lightweight, dream.dream_full):
            cycle(config, store)
            assert memberships(store) == first
        assert dream_deep.dream_deep(config, store)["cluster_summaries"] == 0
        assert memberships(store) == first


def test_summary_does_not_shadow_alias(tmp_path, local_summary):
    config = Config(data_dir=str(tmp_path))
    with closing(Store(config)) as store:
        signature = hashlib.sha256(b"cue\nlight\nmoon\nrope").hexdigest()
        qualified = f"{signature[:8]} · Final beat"
        store.add_node("Curtain call", node_id="curtain", aka=["FINAL BEAT", qualified])
        store.add_node("Moon", node_id="moon", domains=["stage"])
        for key in ("rope", "light", "cue"):
            store.add_node(key, node_id=key, domains=["stage"])
            store.add_edge(key, "moon")
        assert dream_deep.dream_deep(config, store)["cluster_summaries"] == 1
        assert store.resolve_node_for_write("Final beat")["id"] == "curtain"
        assert store.resolve_node_for_write(qualified)["id"] == "curtain"
        assert store.resolve_node_for_write(f"2 · {qualified}")["prov_source"] == (
            dream_deep.CLUSTER_SUMMARY_SOURCE
        )


def test_shared_signature_prefix(tmp_path, monkeypatch):
    config = Config(data_dir=str(tmp_path))
    monkeypatch.setattr(
        dream_deep, "_llm_summarise_cluster",
        lambda cluster, timeout: {
            "title": "Final beat for the moon lift and the closing curtain on the stage",
            "content": "Lift moon",
        },
    )
    groups = [{f"g{i}-{j}" for j in range(4)} for i in (8, 469)]
    with closing(Store(config)) as store:
        for domain, group in zip(("stage", "weather"), groups):
            for key, title in zip(sorted(group), ("Moon", "Cue", "Light", "Rope")):
                store.add_node(f"{title} {domain}", node_id=key, domains=[domain])
                if key != min(group):
                    store.add_edge(key, min(group))
        assert dream_deep.dream_deep(config, store)["cluster_summaries"] == 2
    with closing(Store(config)) as store:
        dream.dream_lightweight(config, store)
        dream.dream_full(config, store)
        assert dream_deep.dream_deep(config, store)["cluster_summaries"] == 0
        memberships = [
            {e["to_id"] for e in store.edges_from(n["id"]) if e["type"] == "context_of"}
            for n in store.all_nodes(status="active")
            if n["prov_source"] == dream_deep.CLUSTER_SUMMARY_SOURCE
        ]
        assert sorted(map(sorted, memberships)) == sorted(map(sorted, groups))


@pytest.mark.parametrize("interrupt", [False, True])
def test_summary_retry_preserves_independent_notes(tmp_path, monkeypatch, interrupt):
    config = Config(data_dir=str(tmp_path))
    monkeypatch.setattr(
        dream_deep, "_llm_summarise_cluster",
        lambda cluster, timeout: {"title": "Final beat", "content": "Lift moon"},
    )
    with closing(Store(config)) as store:
        store.add_node("Moon", node_id="moon", domains=["stage"])
        for key in ("cue", "light", "rope"):
            store.add_node(key, node_id=key, domains=["stage"])
            store.add_edge(key, "moon")
        store.add_node("Final beat", node_id="curtain")
        if interrupt:
            add_edge = store.add_edge
            written = 0

            def interrupted(*args, **kwargs):
                nonlocal written
                if written == 2:
                    raise OSError("interrupted write")
                add_edge(*args, **kwargs)
                written += 1

            monkeypatch.setattr(store, "add_edge", interrupted)
            with pytest.raises(OSError, match="interrupted write"):
                dream_deep.dream_deep(config, store)
        else:
            store.add_node("e182c5b0 · Final beat!", "Lift moon", node_id="copy")
            assert dream_deep.dream_deep(config, store)["cluster_summaries"] == 1

    with closing(Store(config)) as store:
        dream.dream_lightweight(config, store)
        assert dream_deep.dream_deep(config, store)["cluster_summaries"] == 0
        if not interrupt:
            assert store.get_node("copy")["status"] == "active"
            assert not store.edges_from("copy")
        assert not store.edges_from("curtain")
        summary, = [n for n in store.all_nodes(status="active")
                    if n["prov_source"] == dream_deep.CLUSTER_SUMMARY_SOURCE]
        assert sorted(e["to_id"] for e in store.edges_from(summary["id"])
                      if e["type"] == "context_of") == ["cue", "light", "moon", "rope"]


@pytest.mark.parametrize("modes,copy_title", [
    (("deep", "lightweight", "deep"), "e182c5b0 · Final beat!"),
    (("lightweight", "deep"), "e182c5b0 · Final beat!"),
    (("lightweight", "deep"), None),
])
def test_late_note_survives_routine_merge(tmp_path, monkeypatch, modes, copy_title):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    config = Config(data_dir=str(tmp_path))
    monkeypatch.setattr(
        dream_deep, "_llm_summarise_cluster",
        lambda cluster, timeout: {"title": "Final beat", "content": "Lift moon"},
    )
    with closing(Store(config)) as store:
        store.add_node("Moon", node_id="moon", domains=["stage"])
        for key in ("cue", "light", "rope"):
            store.add_node(key, node_id=key, domains=["stage"])
            store.add_edge(key, "moon")
        assert dream.dream_cycle(config, store, mode="deep")["cluster_summaries"] == 1
        summary, = [n for n in store.all_nodes()
                    if n["prov_source"] == dream_deep.CLUSTER_SUMMARY_SOURCE]
        # A user can copy the displayed title regardless of its qualifier.
        if copy_title is None:
            copy_title = summary["title"] + "!"
        store.add_node(copy_title, "Lift moon", node_id="copy")

    with closing(Store(config)) as store:
        for mode in modes:
            result = dream.dream_cycle(config, store, mode=mode)
            assert "skipped" not in result
            assert not result.get("merges_skipped_unprotected")
            if mode == "deep":
                assert result["cluster_summaries"] == 0
            assert store.get_node("copy")["status"] == "active"
            assert not store.edges_from("copy")
            assert store.get_node(summary["id"])["status"] == "active"
            assert sorted(e["to_id"] for e in store.edges_from(summary["id"])
                          if e["type"] == "context_of") == ["cue", "light", "moon", "rope"]


def _add_moon_cluster(store):
    members = ["cue", "light", "moon", "rope"]
    for key in members:
        store.add_node(key, node_id=key, domains=["stage"])
    for key in ("cue", "light", "rope"):
        store.add_edge(key, "moon")
    return members


@pytest.mark.parametrize("mode,copy_weight", [("lightweight", 0.2), ("full", 0.8)])
def test_fresh_routine_run_keeps_exact_copy_independent(
    tmp_path, local_summary, mode, copy_weight,
):
    config = Config(data_dir=str(tmp_path))
    with closing(Store(config)) as store:
        members = _add_moon_cluster(store)
        assert dream.dream_cycle(config, store, mode="deep")["cluster_summaries"] == 1
        summary, = [
            node for node in store.all_nodes()
            if node["prov_source"] == dream_deep.CLUSTER_SUMMARY_SOURCE
        ]
        # Store accepts a copied title and body under a different ID. Vary
        # weight so both merge directions are exercised across the two runs.
        store.add_node(
            summary["title"], summary["content"], node_id="copy", weight=copy_weight,
        )
        for key in ("prop-a", "prop-b"):
            store.add_node("Prop inventory", "Count the chairs.", node_id=key)

    # Scheduled runs can start without importing the deep module at all.
    command = [
        sys.executable, "-m", "kindex.cli", "dream", "--data-dir", str(tmp_path), "--json",
    ]
    if mode == "lightweight":
        command.append("--lightweight")
    proc = subprocess.run(command, capture_output=True, text=True, timeout=15)
    assert proc.returncode == 0, proc.stderr
    result = json.loads(proc.stdout)
    assert result["mode"] == mode
    assert result["merged"] == 1

    with closing(Store(config)) as store:
        assert sorted(store.get_node(key)["status"] for key in ("prop-a", "prop-b")) == [
            "active", "archived",
        ]
        assert store.get_node("copy")["status"] == "active"
        assert not store.edges_from("copy")
        assert store.get_node(summary["id"])["status"] == "active"
        assert sorted(
            edge["to_id"] for edge in store.edges_from(summary["id"], semantic_only=True)
            if edge["type"] == "context_of"
        ) == members
        assert dream.dream_cycle(config, store, mode="deep")["cluster_summaries"] == 0


def test_deep_retry_preserves_legacy_concept_and_late_note(tmp_path, local_summary):
    config = Config(data_dir=str(tmp_path))
    with closing(Store(config)) as store:
        members = _add_moon_cluster(store)
        signature = hashlib.sha256("\n".join(members).encode()).hexdigest()
        store.add_node(
            "Final beat", "Lift moon", node_id="legacy", node_type="concept",
            prov_activity="dream-cycle", prov_source=dream_deep.CLUSTER_SUMMARY_SOURCE,
            extra={"cluster_signature": signature, "cluster_members": members},
        )
        for member in members:
            store.add_edge("legacy", member, edge_type="context_of")
        store.add_node("Final beat", "Lift moon", node_id="copy")

    with closing(Store(config)) as store:
        assert dream_deep.dream_deep(config, store, dry_run=True)["cluster_summaries"] == 0
        assert store.get_node("legacy")["title"] == "Final beat"
        assert dream_deep.dream_deep(config, store)["cluster_summaries"] == 0
        assert dream.dream_lightweight(config, store)["merged"] == 0
        assert store.resolve_node_for_write("Final beat")["id"] == "copy"
        assert not store.edges_from("copy")
        assert store.get_node("legacy")["type"] == "concept"
        assert store.get_node("legacy")["status"] == "active"
        assert sorted(edge["to_id"] for edge in store.edges_from("legacy")) == members


@pytest.mark.parametrize("curtain_title", ["Curtain call", "Final beat"])
def test_summary_corrections_survive_retry(tmp_path, local_summary, curtain_title):
    config = Config(data_dir=str(tmp_path))
    with closing(Store(config)) as store:
        members = _add_moon_cluster(store)
        store.add_node(curtain_title, "Lower the curtain.", node_id="curtain")
        assert dream_deep.dream_deep(config, store)["cluster_summaries"] == 1
        summary, = [
            node for node in store.all_nodes()
            if node["prov_source"] == dream_deep.CLUSTER_SUMMARY_SOURCE
        ]
        corrected = store.edit_node(summary["id"], content="Lift the moon one cue earlier.")
        assert corrected["type"] == "concept"

    with closing(Store(config)) as store:
        assert dream_deep.dream_deep(config, store)["cluster_summaries"] == 0
        assert store.get_node(summary["id"])["content"] == "Lift the moon one cue earlier."
        assert store.get_node("curtain")["content"] == "Lower the curtain."
        assert sorted(
            edge["to_id"] for edge in store.edges_from(summary["id"])
            if edge["type"] == "context_of"
        ) == members


@pytest.mark.parametrize("legacy", [False, True])
def test_multiline_member_ids_remain_separate(tmp_path, local_summary, legacy):
    # Markdown filename stems can contain newlines. These disjoint groups
    # serialize identically when the IDs are simply joined with newlines.
    first = ["a", "b\nc", "d\ne", "f\ng\nh"]
    second = ["a\nb", "c\nd", "e\nf\ng", "h"]
    assert "\n".join(first) == "\n".join(second)
    config = Config(data_dir=str(tmp_path))
    with closing(Store(config)) as store:
        for domain, group in (("moon", first), ("rain", second)):
            for index, key in enumerate(group):
                store.add_node(f"{domain} cue {index}", node_id=key, domains=[domain])
                if index:
                    store.add_edge(key, group[0])
        if legacy:
            signature = hashlib.sha256("\n".join(first).encode()).hexdigest()
            store.add_node(
                "Earlier summary", node_id="legacy", prov_activity="dream-cycle",
                prov_source=dream_deep.CLUSTER_SUMMARY_SOURCE,
                extra={"cluster_signature": signature, "cluster_members": first},
            )
            # Simulate a partial write by a previous version.
            store.add_edge("legacy", first[0], edge_type="context_of")
            assert dream_deep.dream_deep(config, store, dry_run=True)["cluster_summaries"] == 1
            assert [edge["to_id"] for edge in store.edges_from("legacy")] == first[:1]
        assert dream_deep.dream_deep(config, store)["cluster_summaries"] == (1 if legacy else 2)

    with closing(Store(config)) as store:
        assert dream_deep.dream_deep(config, store)["cluster_summaries"] == 0
        summaries = [
            node for node in store.all_nodes(status="active")
            if node["prov_source"] == dream_deep.CLUSTER_SUMMARY_SOURCE
        ]
        assert sorted(node["extra"]["cluster_members"] for node in summaries) == [first, second]
        assert len({node["extra"]["cluster_signature"] for node in summaries}) == 2
        for node in summaries:
            assert sorted(
                edge["to_id"] for edge in store.edges_from(node["id"])
                if edge["type"] == "context_of"
            ) == node["extra"]["cluster_members"]
        if legacy:
            assert store.get_node("legacy")["extra"]["cluster_members"] == first


def test_signature_alone_does_not_authorize_edge_repair(tmp_path, local_summary):
    config = Config(data_dir=str(tmp_path))
    with closing(Store(config)) as store:
        members = _add_moon_cluster(store)
        signature = hashlib.sha256("\n".join(members).encode()).hexdigest()
        store.add_node(
            "Older summary", node_id="older", prov_source=dream_deep.CLUSTER_SUMMARY_SOURCE,
            extra={"cluster_signature": signature},
        )
        assert dream_deep.dream_deep(config, store)["cluster_summaries"] == 0
        assert not store.edges_from("older")


@pytest.mark.parametrize("conflict", ["rename", "content"])
def test_late_title_conflict_leaves_unrelated_prefix_alone(tmp_path, local_summary, conflict):
    config = Config(data_dir=str(tmp_path))
    with closing(Store(config)) as store:
        _add_moon_cluster(store)
        assert dream_deep.dream_deep(config, store)["cluster_summaries"] == 1
        summary, = [
            node for node in store.all_nodes()
            if node["prov_source"] == dream_deep.CLUSTER_SUMMARY_SOURCE
        ]
        title = summary["title"]
        store.add_node(f"{title[:4]} inventory", "Count the props.", node_id="props")
        assert store.get_node(summary["id"])["title"] == title
        if conflict == "rename":
            store.edit_node("props", title=title, content=summary["content"])
            assert store.resolve_node_for_write(title)["id"] == "props"
        else:
            store.edit_node("props", title=title + "!")
            assert store.get_node(summary["id"])["title"] == title
            store.edit_node("props", content=summary["content"])
        assert store.get_node(summary["id"])["title"] != title
        store.check_fts_integrity()

    with closing(Store(config)) as store:
        assert dream.dream_lightweight(config, store)["merged"] == 0
        assert not store.edges_from("props")
        assert dream_deep.dream_deep(config, store)["cluster_summaries"] == 0


def _cli(path, *args):
    proc = subprocess.run(
        [sys.executable, "-m", "kindex.cli", *args, "--data-dir", str(path)],
        capture_output=True, text=True, timeout=15,
    )
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


def _moon_summary(config, store):
    _add_moon_cluster(store)
    assert dream_deep.dream_deep(config, store)["cluster_summaries"] == 1
    summary, = [
        node for node in store.all_nodes()
        if node["prov_source"] == dream_deep.CLUSTER_SUMMARY_SOURCE
    ]
    return summary


@pytest.mark.parametrize("mode", ["lightweight", "full"])
@pytest.mark.parametrize("weight", [0.2, 0.8])
def test_separate_edit_then_routine_dream(tmp_path, local_summary, mode, weight):
    config = Config(data_dir=str(tmp_path))
    with closing(Store(config)) as store:
        summary = _moon_summary(config, store)
        store.add_node("Curtain call", summary["content"], node_id="curtain", weight=weight)

    # Neither this editor nor the scheduled Dream process has run deep Dream.
    _cli(tmp_path, "edit", "curtain", "--title", summary["title"])
    flags = ["--lightweight"] if mode == "lightweight" else []
    result = json.loads(_cli(tmp_path, "dream", "--json", *flags))
    assert result["mode"] == mode
    assert result["merges_skipped_unprotected"] == 0

    with closing(Store(config)) as store:
        curtain = store.peek_node("curtain")
        assert curtain["status"] == "active"
        assert curtain["title"] == summary["title"]
        assert curtain["content"] == summary["content"]
        assert not store.edges_from("curtain")
        assert result["merged"] == 0
        assert dream_deep.dream_deep(config, store)["cluster_summaries"] == 0
        assert store.resolve_node_for_write(curtain["title"])["id"] == "curtain"
        assert store.peek_node(summary["id"])["status"] == "active"
        assert sorted(
            edge["to_id"] for edge in store.edges_from(summary["id"])
            if edge["type"] == "context_of"
        ) == ["cue", "light", "moon", "rope"]


def test_reopened_title_collision_with_unrelated_content(tmp_path, local_summary):
    config = Config(data_dir=str(tmp_path))
    with closing(Store(config)) as store:
        summary = _moon_summary(config, store)
        store.add_node("Curtain call", "Fold the velvet drape.", node_id="curtain")

    _cli(tmp_path, "edit", "curtain", "--title", summary["title"])
    with closing(Store(config)) as store:
        assert dream_deep.dream_deep(config, store)["cluster_summaries"] == 0
        assert store.resolve_node_for_write(summary["title"])["id"] == "curtain"
        updated = store.peek_node(summary["id"])
        assert updated["title"] != summary["title"]
        assert updated["content"] == summary["content"]
        assert dream_deep.dream_deep(config, store)["cluster_summaries"] == 0
        assert store.peek_node(summary["id"])["title"] == updated["title"]
        store.check_fts_integrity()

    _cli(tmp_path, "edit", summary["title"], "--content", "Pack the drape.")
    with closing(Store(config)) as store:
        assert store.peek_node("curtain")["content"] == "Pack the drape."
        assert store.peek_node(summary["id"])["content"] == summary["content"]


def test_reopened_collision_preserves_note_alias(tmp_path, local_summary):
    config = Config(data_dir=str(tmp_path))
    with closing(Store(config)) as store:
        summary = _moon_summary(config, store)
        store.edit_node(summary["id"], aka=["Moon lift"])

    with closing(Store(config)) as store:
        store.add_node("Final beat", "Fold the drape.", node_id="curtain")
        assert dream_deep.dream_deep(config, store)["cluster_summaries"] == 0
        store.edit_node("curtain", title="Curtain call")

    # After the note moves, only its alias should own the old display title.
    _cli(tmp_path, "edit", "Final beat", "--content", "Pack the drape.")
    with closing(Store(config)) as store:
        assert store.resolve_node_for_write("Final beat")["id"] == "curtain"
        assert store.peek_node("curtain")["content"] == "Pack the drape."
        renamed = store.peek_node(summary["id"])
        assert renamed["aka"] == ["Moon lift"]
        assert renamed["content"] == summary["content"]


@pytest.mark.parametrize("rename_summary", [True, False], ids=["summary", "note"])
def test_reopened_collision_rechecks_both_titles_under_lock(
    tmp_path, local_summary, rename_summary,
):
    config = Config(data_dir=str(tmp_path))
    with closing(Store(config)) as store:
        summary = _moon_summary(config, store)

    with closing(Store(config)) as store, closing(Store(config)) as editor:
        store.add_node("Final beat", "Fold the drape.", node_id="curtain")
        target = summary["id"] if rename_summary else "curtain"
        new_title = "Moon finale" if rename_summary else "Curtain call"
        committed = []

        def rename_before_lock(sql):
            if sql == "BEGIN IMMEDIATE" and not committed:
                committed.append(editor.edit_node(target, title=new_title))

        store.conn.set_trace_callback(rename_before_lock)
        try:
            assert dream.dream_lightweight(config, store)["merged"] == 0
        finally:
            store.conn.set_trace_callback(None)

        assert len(committed) == 1
        assert store.peek_node(target) == committed[0]
        if not rename_summary:
            assert store.peek_node(summary["id"]) == summary
        assert not any(
            event["actor"] == "dream-cycle" and event["target_id"] == summary["id"]
            and event["action"] in ("edit_node", "update_node")
            for event in store.recent_activity()
        )


def test_reopened_collision_rolls_back_if_audit_fails(tmp_path, local_summary):
    config = Config(data_dir=str(tmp_path))
    with closing(Store(config)) as store:
        summary = _moon_summary(config, store)

    with closing(Store(config)) as store:
        store.add_node("Final beat", "Fold the drape.", node_id="curtain")
        store.conn.execute("""
            CREATE TEMP TRIGGER reject_audit BEFORE INSERT ON activity_log
            WHEN NEW.actor = 'dream-cycle'
            BEGIN SELECT RAISE(ABORT, 'audit unavailable'); END
        """)
        with pytest.raises(sqlite3.IntegrityError, match="audit unavailable"):
            dream.dream_lightweight(config, store)
        assert not store.conn.in_transaction

    with closing(Store(config)) as store:
        assert store.peek_node(summary["id"]) == summary
        store.check_fts_integrity()
        assert dream.dream_lightweight(config, store)["merged"] == 0
        assert store.resolve_node_for_write("Final beat")["id"] == "curtain"


def test_summary_relocation_respects_lock_and_records_rename(tmp_path, local_summary):
    config = Config(data_dir=str(tmp_path))
    with closing(Store(config)) as store:
        summary = _moon_summary(config, store)
        nid = summary["id"]
        lock = lock_node(store, nid, "editor")
        store.add_node(summary["title"], summary["content"], node_id="curtain")
        assert store.peek_node(nid)["title"] == summary["title"]
        assert dream_deep.dream_deep(config, store)["cluster_summaries"] == 0
        locked = store.peek_node(nid)
        assert locked["title"] == summary["title"]
        assert locked["extra"]["lock"] == lock
        assert unlock_node(store, nid, "editor")
        assert dream_deep.dream_deep(config, store)["cluster_summaries"] == 0
        assert store.resolve_node_for_write(summary["title"])["id"] == "curtain"
        renamed = store.peek_node(nid)
        assert renamed["title"] != summary["title"]
        edits = [
            event for event in store.recent_activity()
            if event["target_id"] == nid and event["action"] == "edit_node"
        ]
        assert [event["details"]["diffs"]["title"] for event in edits] == [
            {"old": summary["title"], "new": renamed["title"]},
        ]


def test_immediate_rename_is_audited_once(tmp_path, local_summary):
    config = Config(data_dir=str(tmp_path))
    with closing(Store(config)) as store:
        summary = _moon_summary(config, store)
        store.add_node("Curtain call", "Fold the drape.", node_id="curtain")
        store.edit_node("curtain", title=summary["title"])
        assert store.resolve_node_for_write(summary["title"])["id"] == "curtain"
        new_title = store.peek_node(summary["id"])["title"]
        assert new_title != summary["title"]
        store.check_fts_integrity()

    with closing(Store(config)) as store:
        assert dream_deep.dream_deep(config, store)["cluster_summaries"] == 0
        changes = [
            event for event in store.recent_activity()
            if event["target_id"] == summary["id"]
            and event["action"] in ("update_node", "edit_node")
        ]
        assert len(changes) == 1
        assert changes[0]["actor"] == "dream-cycle"
        assert changes[0]["details"]["diffs"]["title"] == {
            "old": summary["title"], "new": new_title,
        }


@pytest.mark.parametrize("suffix", ["", " take"])
def test_reopened_summary_is_never_a_fuzzy_duplicate(tmp_path, local_summary, suffix):
    config = Config(data_dir=str(tmp_path))
    with closing(Store(config)) as store:
        summary = _moon_summary(config, store)

    with closing(Store(config)) as store:
        # An exact copy would merge. A slightly longer title would be suggested.
        note_id = store.add_node(summary["title"] + suffix, summary["content"])
        summary_id = summary["id"]
        assert dream.find_duplicates(store) == {"merge": [], "suggest": []}
        assert not dream.merge_nodes(store, note_id, summary_id)
        assert not dream.merge_nodes(store, summary_id, note_id)
        assert store.peek_node(note_id)["status"] == "active"
        assert not store.edges_from(note_id)
        assert store.peek_node(summary_id)["status"] == "active"
        assert sorted(
            e["to_id"] for e in store.edges_from(summary_id) if e["type"] == "context_of"
        ) == ["cue", "light", "moon", "rope"]


@pytest.mark.parametrize("mode", ["lightweight", "full"])
def test_routine_dream_resolves_reopened_title_for_writes(tmp_path, local_summary, mode):
    config = Config(data_dir=str(tmp_path))
    with closing(Store(config)) as store:
        summary = _moon_summary(config, store)

    with closing(Store(config)) as store:
        title = summary["title"].upper()
        store.add_node(title, "Fold the velvet drape.", node_id="curtain")
        assert dream.dream_cycle(config, store, mode=mode, dry_run=True)["merged"] == 0
        assert store.peek_node(summary["id"])["title"] == summary["title"]
        for _ in range(2):
            assert dream.dream_cycle(config, store, mode=mode)["merged"] == 0
            assert store.resolve_node_for_write(title)["id"] == "curtain"
            assert store.peek_node("curtain")["title"] == title
        edits = [
            event for event in store.recent_activity()
            if event["target_id"] == summary["id"] and event["action"] == "edit_node"
        ]
        assert len(edits) == 1
        assert edits[0]["actor"] == "dream-cycle"
        assert edits[0]["details"]["diffs"]["title"]["old"] == summary["title"]
        store.check_fts_integrity()


@pytest.mark.parametrize("protection", ["lock", "policy"])
def test_reopened_protected_summary_survives_routine_dream(tmp_path, local_summary, protection):
    config = Config(data_dir=str(tmp_path))
    with closing(Store(config)) as store:
        summary = _moon_summary(config, store)
        if protection == "lock":
            lock_node(store, summary["id"], "editor")

    if protection == "policy":
        config = Config(data_dir=str(tmp_path), edit_policy={"concept": "additive"})
    with closing(Store(config)) as store:
        store.add_node(summary["title"], summary["content"], node_id="curtain")
        before = store.peek_node(summary["id"])
        for mode in ("lightweight", "full", "deep"):
            result = dream.dream_cycle(config, store, mode=mode)
            assert result["merged"] == 0
            assert result.get("cluster_summaries", 0) == 0
            assert store.peek_node(summary["id"]) == before
            assert store.peek_node("curtain")["status"] == "active"
            assert not store.edges_from("curtain")


def test_reopened_member_only_summary_keeps_note_addressable(tmp_path, local_summary):
    config = Config(data_dir=str(tmp_path))
    with closing(Store(config)) as store:
        members = _add_moon_cluster(store)
        # Older summaries can record the members without a digest.
        store.add_node(
            "Final beat", "Lift the moon.", node_id="earlier",
            prov_source=dream_deep.CLUSTER_SUMMARY_SOURCE,
            extra={"cluster_members": members},
        )

    with closing(Store(config)) as store:
        store.add_node("Final beat", "Lower the curtain.", node_id="curtain")
        assert dream_deep.dream_deep(config, store)["cluster_summaries"] == 0
        assert store.resolve_node_for_write("Final beat")["id"] == "curtain"
        assert store.peek_node("earlier")["extra"] == {"cluster_members": members}
        assert sorted(
            e["to_id"] for e in store.edges_from("earlier") if e["type"] == "context_of"
        ) == members
        assert not store.edges_from("curtain")


def test_copying_one_label_leaves_similar_cluster_label_unchanged(tmp_path, monkeypatch):
    config = Config(data_dir=str(tmp_path))
    title = "Final beat for the moon lift and the closing curtain on the stage"
    monkeypatch.setattr(
        dream_deep, "_llm_summarise_cluster",
        lambda cluster, timeout: {"title": title, "content": "Lift moon"},
    )
    with closing(Store(config)) as store:
        # The two signatures begin with 6ef0, but their members are disjoint.
        for group in (8, 469):
            for index, name in enumerate(("Moon", "Cue", "Light", "Rope")):
                key = f"g{group}-{index}"
                store.add_node(f"{name} {group}", node_id=key, domains=[str(group)])
                if index:
                    store.add_edge(key, f"g{group}-0")
        assert dream_deep.dream_deep(config, store)["cluster_summaries"] == 2
        copied, other = [
            n for n in store.all_nodes()
            if n["prov_source"] == dream_deep.CLUSTER_SUMMARY_SOURCE
        ]
        store.add_node(copied["title"], copied["content"], node_id="curtain")
        assert store.resolve_node_for_write(copied["title"])["id"] == "curtain"
        assert store.peek_node(other["id"]) == other
        assert dream_deep.dream_deep(config, store)["cluster_summaries"] == 0
        assert store.peek_node(other["id"]) == other


@pytest.mark.parametrize("fmt", ["json", "jsonl"])
def test_transferred_summary_keeps_its_members(tmp_path, local_summary, fmt):
    source, destination = tmp_path / "source", tmp_path / "destination"
    with closing(Store(Config(data_dir=str(source)))) as store:
        members = _add_moon_cluster(store)
        # The previous version stored the generated title verbatim.
        store.add_node(
            "Final beat", "Lift the moon on the last cue.", node_id="earlier",
            prov_activity="dream-cycle", prov_source=dream_deep.CLUSTER_SUMMARY_SOURCE,
            extra={
                "cluster_members": members,
                "cluster_signature": hashlib.sha256("\n".join(members).encode()).hexdigest(),
            },
        )
        for member in members:
            store.add_edge(
                "earlier", member, "context_of", provenance="dream-cycle cluster summary",
            )

    transfer = tmp_path / f"graph.{fmt}"
    transfer.write_text(_cli(source, "export", "--audience", "private", "--format", fmt))
    _cli(destination, "import", str(transfer))

    config = Config(data_dir=str(destination))
    for _ in range(2):
        with closing(Store(config)) as store:
            earlier = store.peek_node("earlier")
            assert "cluster_members" not in earlier["extra"]
            assert "cluster_signature" not in earlier["extra"]
            assert sorted(
                e["to_id"] for e in store.edges_from("earlier") if e["type"] == "context_of"
            ) == members
            assert dream_deep.dream_deep(config, store, dry_run=True)["cluster_summaries"] == 0
            assert dream_deep.dream_deep(config, store)["cluster_summaries"] == 0
            assert [
                n["id"] for n in store.all_nodes()
                if n["prov_source"] == dream_deep.CLUSTER_SUMMARY_SOURCE
            ] == ["earlier"]


@pytest.mark.parametrize("audience", ["private", "public"])
def test_transferred_summary_with_changed_context_links(tmp_path, local_summary, audience):
    source = Config(data_dir=str(tmp_path / "source"))
    with closing(Store(source)) as store:
        summary = _moon_summary(source, store)
        if audience == "public":
            store.add_node("Rehearsal log", node_id="log")
            for node_id in store.node_ids():
                store.update_node(node_id, audience="public")

    # A private transfer keeps the new attribution on one existing link.
    # A public transfer erases attribution on all links, including extra context.
    target = "log" if audience == "public" else "rope"
    _cli(source.data_dir, "link", summary["id"], target, "context_of", "--why", "Rehearsal")
    transfer = tmp_path / "graph.jsonl"
    transfer.write_text(
        _cli(source.data_dir, "export", "--audience", audience, "--format", "jsonl")
    )
    destination = Config(data_dir=str(tmp_path / "destination"))
    _cli(destination.data_dir, "import", str(transfer))

    members = ["cue", "light", "moon", "rope"]
    if audience == "public":
        expected = dict.fromkeys([*members, "log"], "")
    else:
        expected = dict.fromkeys(members, "dream-cycle cluster summary")
        expected["rope"] = "Rehearsal"
    for _ in range(2):
        with closing(Store(destination)) as store:
            extra = store.peek_node(summary["id"])["extra"]
            assert "cluster_members" not in extra and "cluster_signature" not in extra
            preview = dream_deep.dream_deep(destination, store, dry_run=True)
            result = dream_deep.dream_deep(destination, store)
            assert preview["cluster_summaries"] == result["cluster_summaries"] == 0
            assert [
                node["id"] for node in store.all_nodes()
                if node["prov_source"] == dream_deep.CLUSTER_SUMMARY_SOURCE
            ] == [summary["id"]]
            assert {
                edge["to_id"]: edge["provenance"] for edge in store.edges_from(summary["id"])
                if edge["type"] == "context_of"
            } == expected


def test_transferred_summaries_cannot_pool_partial_memberships(tmp_path, local_summary):
    config = Config(data_dir=str(tmp_path))
    with closing(Store(config)) as store:
        members = _add_moon_cluster(store)
        store.add_node("Rehearsal log", node_id="log")
        for key, missing in (("first", "cue"), ("second", "rope")):
            store.add_node(key, node_id=key, prov_source=dream_deep.CLUSTER_SUMMARY_SOURCE)
            for member in [*members, "log"]:
                if member != missing:
                    store.add_edge(key, member, "context_of")

        assert dream_deep.dream_deep(config, store)["cluster_summaries"] == 1
        assert dream_deep.dream_deep(config, store)["cluster_summaries"] == 0
        generated = store.resolve_node_for_write("Final beat")
        assert sorted(edge["to_id"] for edge in store.edges_from(generated["id"])) == members


def test_uncontested_summary_is_editable_by_generated_title(tmp_path, local_summary):
    config = Config(data_dir=str(tmp_path))
    with closing(Store(config)) as store:
        store.add_node("Curtain call", "Lower the curtain.", node_id="curtain")
        summary = _moon_summary(config, store)

    _cli(tmp_path, "edit", "Final beat", "--content", "Lift the moon earlier.")
    with closing(Store(config)) as store:
        assert dream_deep.dream_deep(config, store)["cluster_summaries"] == 0
        assert store.peek_node(summary["id"])["title"] == "Final beat"
        assert store.peek_node(summary["id"])["content"] == "Lift the moon earlier."
        assert store.peek_node("curtain")["content"] == "Lower the curtain."


def test_retry_while_reading_summary_members(tmp_path, local_summary):
    config = Config(data_dir=str(tmp_path))
    with closing(Store(config)) as store:
        summary = _moon_summary(config, store)
        rows = store.conn.execute(
            "SELECT to_id FROM edges WHERE from_id = ? AND type = 'context_of' ORDER BY to_id",
            (summary["id"],),
        )
        assert rows.fetchone()[0] == "cue"
        assert dream_deep.dream_deep(config, store)["cluster_summaries"] == 0
        assert [row[0] for row in rows] == ["light", "moon", "rope"]


def test_followup_content_edits_leave_resolved_title_alone(tmp_path, monkeypatch):
    config = Config(data_dir=str(tmp_path))
    title = "Final beat for the moon lift and the closing curtain on the stage"
    content = "Lift the moon on the last cue."
    monkeypatch.setattr(
        dream_deep, "_llm_summarise_cluster",
        lambda cluster, timeout: {"title": title, "content": content},
    )
    with closing(Store(config)) as store:
        store.add_node(title, "Fold the drape.", node_id="curtain")
        summary = _moon_summary(config, store)
        store.add_node(summary["title"] + "!", content, node_id="copy")
        resolved = store.peek_node(summary["id"])["title"]
        assert resolved != summary["title"]
        for punctuation in ("!", "?", "."):
            store.edit_node("copy", content=content[:-1] + punctuation)
            assert store.peek_node(summary["id"])["title"] == resolved
        assert store.resolve_node_for_write(resolved)["id"] == summary["id"]


def test_followup_edit_cannot_move_a_similar_summary_from_an_earlier_run(tmp_path, monkeypatch):
    config = Config(data_dir=str(tmp_path))
    title = "Final beat for the moon lift and the closing curtain on the stage"
    monkeypatch.setattr(
        dream_deep, "_llm_summarise_cluster",
        lambda cluster, timeout: {"title": title, "content": "Lift moon"},
    )
    with closing(Store(config)) as store:
        store.add_node(title, "Fold the drape.", node_id="curtain")
        # These disjoint groups share the first four characters of their
        # signatures. The second is created after the first Dream run.
        for group in (8, 469):
            for index, name in enumerate(("Moon", "Cue", "Light", "Rope")):
                key = f"g{group}-{index}"
                store.add_node(f"{name} {group}", node_id=key, domains=[str(group)])
                if index:
                    store.add_edge(key, f"g{group}-0")
            assert dream_deep.dream_deep(config, store)["cluster_summaries"] == 1

        first = store.resolve_node_for_write(f"6ef005f8 · {title}")
        second = store.resolve_node_for_write(f"6ef04c2f · {title}")
        store.add_node(second["title"], second["content"], node_id="copy")
        assert store.resolve_node_for_write(second["title"])["id"] == "copy"
        resolved = store.peek_node(second["id"])["title"]
        store.edit_node("copy", content="Lift moon!")
        assert store.peek_node(first["id"])["title"] == first["title"]
        assert store.peek_node(second["id"])["title"] == resolved


def test_partial_context_links_cannot_suppress_the_whole_cluster(tmp_path, local_summary):
    config = Config(data_dir=str(tmp_path))
    with closing(Store(config)) as store:
        members = _add_moon_cluster(store)
        store.add_node(
            "Final beat", node_id="earlier", prov_source=dream_deep.CLUSTER_SUMMARY_SOURCE,
        )
        for member in members[:-1]:
            store.add_edge("earlier", member, "context_of")
        store.add_edge(members[-1], "earlier", "context_of", bidirectional=False)
        store.add_edge("earlier", members[-1], "relates_to")

        assert dream_deep.dream_deep(config, store)["cluster_summaries"] == 1
        assert dream_deep.dream_deep(config, store)["cluster_summaries"] == 0
        assert sorted(
            e["to_id"] for e in store.edges_from("earlier") if e["type"] == "context_of"
        ) == members[:-1]


@pytest.mark.parametrize("fmt", ["json", "jsonl"])
@pytest.mark.parametrize("with_curtain", [False, True])
def test_transferred_summary_keeps_manual_context_separate(
    tmp_path, local_summary, fmt, with_curtain,
):
    source = Config(data_dir=str(tmp_path / "source"))
    with closing(Store(source)) as store:
        summary = _moon_summary(source, store)
        store.add_node("Rehearsal log", node_id="log")
        store.add_edge(summary["id"], "log", "context_of", provenance="Rehearsal notes")

    transfer = tmp_path / f"graph.{fmt}"
    transfer.write_text(_cli(source.data_dir, "export", "--audience", "private", "--format", fmt))
    destination = Config(data_dir=str(tmp_path / "destination"))
    _cli(destination.data_dir, "import", str(transfer))
    if with_curtain:
        with closing(Store(destination)) as store:
            store.add_node("Final beat", "Lower the curtain.", node_id="curtain")

    for _ in range(2):
        with closing(Store(destination)) as store:
            assert "cluster_members" not in store.peek_node(summary["id"])["extra"]
            preview = dream_deep.dream_deep(destination, store, dry_run=True)
            result = dream_deep.dream_deep(destination, store)
            assert preview["cluster_summaries"] == result["cluster_summaries"] == 0
            assert [
                n["id"] for n in store.all_nodes()
                if n["prov_source"] == dream_deep.CLUSTER_SUMMARY_SOURCE
            ] == [summary["id"]]
            assert {
                edge["to_id"]: edge["provenance"] for edge in store.edges_from(summary["id"])
                if edge["type"] == "context_of"
            } == {
                **dict.fromkeys(["cue", "light", "moon", "rope"], "dream-cycle cluster summary"),
                "log": "Rehearsal notes",
            }
            if with_curtain:
                assert store.resolve_node_for_write("Final beat")["id"] == "curtain"
                assert not store.edges_from("curtain")


@pytest.mark.parametrize("provenance", ["", "import"])
def test_manual_context_after_a_transfer_without_provenance(tmp_path, local_summary, provenance):
    config = Config(data_dir=str(tmp_path))
    with closing(Store(config)) as store:
        members = _add_moon_cluster(store)
        # Public exports clear edge provenance. Older records may omit it.
        store.add_node(
            "Final beat", node_id="earlier", prov_source=dream_deep.CLUSTER_SUMMARY_SOURCE,
        )
        for member in members:
            store.add_edge("earlier", member, "context_of", provenance=provenance)
        assert dream_deep.dream_deep(config, store)["cluster_summaries"] == 0
        store.add_node("Rehearsal log", node_id="log")
        store.add_edge("earlier", "log", "context_of", provenance="Rehearsal notes")
        assert dream_deep.dream_deep(config, store)["cluster_summaries"] == 0
        assert sorted(e["to_id"] for e in store.edges_from("earlier")) == sorted(members + ["log"])


@pytest.mark.parametrize("reopen", [False, True])
@pytest.mark.parametrize("node_type,other_title", [
    ("decision", "Final beat take 2"),
    ("decision", "Final beat take 1!"),
    ("concept", "Final beat take 2"),
    ("concept", "Final beat take 1!"),
])
def test_distinct_title_preserves_edited_summary(
    tmp_path, local_summary, reopen, node_type, other_title,
):
    config = Config(data_dir=str(tmp_path))
    with closing(Store(config)) as store:
        summary = _moon_summary(config, store)
        title = "Final beat take 1"
        store.edit_node(summary["id"], title=title)
        if reopen:
            store.close()  # Store opens a fresh connection on the next write.
        other = store.add_node(other_title, summary["content"], node_type=node_type)
        assert store.peek_node(summary["id"])["title"] == title
        assert store.resolve_node_for_write(title)["id"] == summary["id"]
        assert dream_deep.dream_deep(config, store)["cluster_summaries"] == 0
        assert store.resolve_node_for_write(other_title)["id"] == other
        assert store.resolve_node_for_write(title)["id"] == summary["id"]


def _add_weather_cluster(store, domain):
    members = [f"{domain}-{name}" for name in ("bell", "chime", "drum", "mist")]
    for key in members:
        store.add_node(key, node_id=key, domains=[domain])
        if key != members[0]:
            store.add_edge(key, members[0])
    return members


def test_interrupted_generation_keeps_completed_cluster(tmp_path, monkeypatch):
    config = Config(data_dir=str(tmp_path))
    calls = []

    def summarise(cluster, *, timeout):
        calls.append(sorted(node["id"] for node in cluster))
        if len(calls) == 2:
            raise KeyboardInterrupt
        return {"title": "Final beat", "content": "Finish on the last cue."}

    monkeypatch.setattr(dream_deep, "_llm_summarise_cluster", summarise)
    with closing(Store(config)) as store:
        moon = _add_moon_cluster(store)
        rain = _add_weather_cluster(store, "rain")
        with pytest.raises(KeyboardInterrupt):
            dream.dream_cycle(config, store, mode="deep")
        assert calls == [moon, rain]

    with closing(Store(config)) as store:
        first, = [
            n for n in store.all_nodes()
            if n["prov_source"] == dream_deep.CLUSTER_SUMMARY_SOURCE
        ]
        assert sorted(
            edge["to_id"] for edge in store.edges_from(first["id"]) if edge["type"] == "context_of"
        ) == moon
        assert dream.dream_cycle(config, store, mode="deep")["cluster_summaries"] == 1
        assert dream.dream_cycle(config, store, mode="deep")["cluster_summaries"] == 0
        assert calls == [moon, rain, rain]
        memberships = {
            node["id"]: sorted(
                edge["to_id"] for edge in store.edges_from(node["id"])
                if edge["type"] == "context_of"
            )
            for node in store.all_nodes()
            if node["prov_source"] == dream_deep.CLUSTER_SUMMARY_SOURCE
        }
        assert memberships[first["id"]] == moon
        assert sorted(memberships.values()) == [moon, rain]


def test_shared_generated_title_is_not_an_alias(tmp_path, local_summary):
    config = Config(data_dir=str(tmp_path))
    with closing(Store(config)) as store:
        _add_moon_cluster(store)
        _add_weather_cluster(store, "rain")
        _add_weather_cluster(store, "wind")
        assert dream_deep.dream_deep(config, store)["cluster_summaries"] == 3
        assert store.get_node_by_title("Final beat") is None
        summaries = [
            n for n in store.all_nodes() if n["prov_source"] == dream_deep.CLUSTER_SUMMARY_SOURCE
        ]
        assert len(summaries) == 3
        for node in summaries:
            assert node["title"] == f'{node["extra"]["cluster_signature"][:8]} · Final beat'
        assert dream_deep.dream_deep(config, store)["cluster_summaries"] == 0


@pytest.mark.parametrize("change", ["rename", "lock"])
def test_first_summary_can_change_during_next_generation(tmp_path, monkeypatch, change):
    config = Config(data_dir=str(tmp_path))
    with closing(Store(config)) as store:
        moon = _add_moon_cluster(store)
        rain = _add_weather_cluster(store, "rain")

        def summarise(cluster, *, timeout):
            if sorted(node["id"] for node in cluster) == rain:
                with closing(Store(config)) as editor:
                    first = editor.resolve_node_for_write("Final beat")
                    assert first is not None
                    assert sorted(edge["to_id"] for edge in editor.edges_from(first["id"])) == moon
                    if change == "rename":
                        editor.edit_node(first["id"], title="Moon finale")
                    else:
                        lock_node(editor, first["id"], "editor")
            return {"title": "Final beat", "content": "Finish on the last cue."}

        monkeypatch.setattr(dream_deep, "_llm_summarise_cluster", summarise)
        assert dream_deep.dream_deep(config, store)["cluster_summaries"] == 2
        expected = "Moon finale" if change == "rename" else "Final beat"
        first = store.resolve_node_for_write(expected)
        assert first["title"] == expected
        assert first["extra"]["cluster_members"] == moon
        assert dream_deep.dream_deep(config, store)["cluster_summaries"] == 0


@pytest.mark.parametrize("order", ["summary", "note"])
def test_pending_suggestion_does_not_move_to_the_note(tmp_path, local_summary, order):
    config = Config(data_dir=str(tmp_path))
    with closing(Store(config)) as store:
        summary = _moon_summary(config, store)
        store.add_node("Final beat cue", "Count the chairs.", node_id="chairs")
        pair = ["final beat", "Final beat cue"]
        if order == "note":
            pair.reverse()
        named = store.add_suggestion(*pair, source="daemon-cron")
        other = store.add_suggestion("Final beat cue", "Later idea", source="daemon-cron")

    with closing(Store(config)) as store:
        store.add_node("Final beat", "Fold the drape.", node_id="curtain")
        assert dream.dream_lightweight(config, store)["suggestions_applied"] == 0
        assert store.peek_node(summary["id"])["title"] != "Final beat"
        assert not store.edges_from("curtain")
        assert not store.edges_from("chairs")
        # The row keeps its wording, and the pair can be raised again.
        rows = {r["id"]: r for r in store.conn.execute("SELECT * FROM suggestions")}
        assert [rows[named]["concept_a"], rows[named]["concept_b"]] == pair
        assert rows[named]["status"] == "stale"
        assert rows[other]["status"] == "pending"
        assert not store.suggestion_exists(*pair, status=None)
        retired, = [e for e in store.recent_activity() if e["action"] == "retire_suggestions"]
        assert retired["details"]["ids"] == [named]


@pytest.mark.parametrize("other_title", ["Final élan", "Final élan!"])
@pytest.mark.parametrize("edited", [False, True])
def test_accented_labels_stay_apart_as_in_title_lookups(
    tmp_path, monkeypatch, other_title, edited,
):
    config = Config(data_dir=str(tmp_path))
    content = "Lift the moon on the last cue."
    monkeypatch.setattr(
        dream_deep, "_llm_summarise_cluster",
        lambda cluster, timeout: {
            "title": "Draft" if edited else "Final Élan", "content": content,
        },
    )
    with closing(Store(config)) as store:
        summary = _moon_summary(config, store)
        if edited:
            store.edit_node(summary["id"], title="Final Élan")
        store.add_node(other_title, content, node_id="curtain")
        assert dream.dream_lightweight(config, store)["merged"] == 0
        assert store.resolve_node_for_write("Final Élan")["id"] == summary["id"]
        assert store.resolve_node_for_write(other_title)["id"] == "curtain"


@pytest.mark.parametrize("when", ["immediate", "reopened", "next-cluster"])
def test_qualified_label_refreshes_its_embedding(tmp_path, local_summary, when):
    from kindex.vectors import _load_embedding_queue, _write_embedding_meta

    config = Config(data_dir=str(tmp_path))
    with closing(Store(config)) as store:
        summary = _moon_summary(config, store)
        _write_embedding_meta(store, [], {}, commit=True)
        if when == "immediate":
            store.add_node("Final beat", "Fold the drape.", node_id="curtain")
        elif when == "next-cluster":
            dream_deep._qualify_previous_summary(store, summary["id"], "Final beat")
    with closing(Store(config)) as store:
        if when == "reopened":
            store.add_node("Final beat", "Fold the drape.", node_id="curtain")
            dream.dream_lightweight(config, store)
        assert store.peek_node(summary["id"])["title"] != "Final beat"
        assert summary["id"] in _load_embedding_queue(store)


@pytest.mark.parametrize("links", [0, 4])
def test_summary_imported_during_generation_is_not_repeated(tmp_path, monkeypatch, links):
    config = Config(data_dir=str(tmp_path))

    def summarise(cluster, *, timeout):
        members = sorted(node["id"] for node in cluster)
        # Another process adds the earlier version's summary meanwhile.
        with closing(Store(config)) as other:
            other.add_node(
                "Final beat", "Lift moon", node_id="earlier",
                prov_source=dream_deep.CLUSTER_SUMMARY_SOURCE,
                extra={} if links else {"cluster_members": members},
            )
            for member in members[:links]:
                other.add_edge("earlier", member, "context_of")
        return {"title": "Final beat", "content": "Lift moon"}

    monkeypatch.setattr(dream_deep, "_llm_summarise_cluster", summarise)
    with closing(Store(config)) as store:
        members = _add_moon_cluster(store)
        assert dream_deep.dream_deep(config, store)["cluster_summaries"] == 0
        summary, = [
            n for n in store.all_nodes() if n["prov_source"] == dream_deep.CLUSTER_SUMMARY_SOURCE
        ]
        assert summary["id"] == "earlier" and summary["title"] == "Final beat"
        assert sorted(e["to_id"] for e in store.edges_from("earlier")) == members


def test_generated_title_leaves_an_alias_to_its_owner(tmp_path, local_summary):
    config = Config(data_dir=str(tmp_path))
    with closing(Store(config)) as store:
        store.add_node("Curtain call", "Fold the drape.", node_id="curtain", aka=["final beat"])
        summary = _moon_summary(config, store)
        assert summary["title"].endswith(" · Final beat")
    _cli(tmp_path, "edit", "Final beat", "--content", "Pack the drape.")
    _cli(tmp_path, "link", "Final beat", "cue", "relates_to", "--why", "Rehearsal")
    with closing(Store(config)) as store:
        assert store.peek_node("curtain")["content"] == "Pack the drape."
        assert [e["to_id"] for e in store.edges_from("curtain")] == ["cue"]
        assert store.peek_node(summary["id"]) == summary


@pytest.mark.parametrize("modes", [
    ("lightweight", "deep", "full", "deep"), ("full", "deep", "lightweight", "deep"),
])
def test_routine_dream_changes_only_a_shared_label(tmp_path, local_summary, modes):
    config = Config(data_dir=str(tmp_path))
    with closing(Store(config)) as store:
        groups = [_add_moon_cluster(store), _add_weather_cluster(store, "rain")]
        # Two summaries and a note with one title and body, as an import can leave them.
        for key, group in zip(("first", "second"), groups):
            signature = hashlib.sha256("\n".join(group).encode()).hexdigest()
            store.add_node(
                "Final beat", "Lift moon", node_id=key, aka=[f"{key} alias"],
                prov_source=dream_deep.CLUSTER_SUMMARY_SOURCE,
                extra={"cluster_signature": signature, "cluster_members": group},
            )
            for member in group:
                store.add_edge(key, member, "context_of")
        store.add_node("Final beat", "Lift moon", node_id="curtain", weight=0.9)
        before = {n["id"]: n for n in store.all_nodes()}
        edges = [tuple(r) for r in store.conn.execute("SELECT * FROM edges ORDER BY id")]

    with closing(Store(config)) as store:
        for mode in modes:
            dream.dream_cycle(config, store, mode=mode)
        after = {n["id"]: n for n in store.all_nodes()}
        assert after.keys() == before.keys()
        assert [tuple(r) for r in store.conn.execute("SELECT * FROM edges ORDER BY id")] == edges
        changed = {
            (key, field) for key in before for field in before[key]
            if field not in ("last_accessed", "updated_at")
            and before[key][field] != after[key][field]
        }
        assert changed == {("first", "title"), ("second", "title")}
        # The new title ends with the old one, and the change log keeps both.
        for key in ("first", "second"):
            assert after[key]["title"].endswith(" · Final beat")
            edit, = [e for e in store.recent_activity() if e["target_id"] == key
                     and e["action"] == "edit_node"]
            assert edit["details"]["diffs"]["title"] == {
                "old": "Final beat", "new": after[key]["title"],
            }
