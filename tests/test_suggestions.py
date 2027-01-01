"""Tests for the suggestion system — add, list, accept, reject, CLI."""

import json
import subprocess
import sys

import pytest

from kindex.config import Config
from kindex.store import Store


@pytest.fixture
def store(tmp_path):
    cfg = Config(data_dir=str(tmp_path))
    s = Store(cfg)
    yield s
    s.close()


def run(*args, data_dir=None):
    cmd = [sys.executable, "-m", "kindex.cli", *args]
    if data_dir:
        cmd.extend(["--data-dir", data_dir])
    return subprocess.run(cmd, capture_output=True, text=True, timeout=30)


class TestAddAndListSuggestions:
    def test_add_suggestion(self, store):
        """Add a suggestion and verify it exists."""
        sid = store.add_suggestion(
            concept_a="Machine Learning",
            concept_b="Graph Theory",
            reason="Both use optimization",
            source="test",
        )

        assert sid > 0

    def test_add_multiple_suggestions(self, store):
        """Add multiple suggestions and verify count."""
        store.add_suggestion("A", "B", reason="link 1")
        store.add_suggestion("C", "D", reason="link 2")
        store.add_suggestion("E", "F", reason="link 3")

        pending = store.pending_suggestions()
        assert len(pending) == 3

    def test_pending_suggestions_list(self, store):
        """Verify pending list returns correct data."""
        store.add_suggestion(
            concept_a="Neural Networks",
            concept_b="Stigmergy",
            reason="Both are distributed",
            source="session-end",
        )

        pending = store.pending_suggestions()
        assert len(pending) == 1
        s = pending[0]
        assert s["concept_a"] == "Neural Networks"
        assert s["concept_b"] == "Stigmergy"
        assert s["reason"] == "Both are distributed"
        assert s["source"] == "session-end"
        assert s["status"] == "pending"

    def test_pending_suggestions_limit(self, store):
        """Limit parameter should cap results."""
        for i in range(10):
            store.add_suggestion(f"A{i}", f"B{i}")

        limited = store.pending_suggestions(limit=3)
        assert len(limited) == 3

    def test_suggestion_exists_matches_either_order(self, store):
        """Pair lookup deduplicates direct and reversed suggestions."""
        store.add_suggestion("Alpha", "Beta", reason="test")

        assert store.suggestion_exists("Alpha", "Beta") is True
        assert store.suggestion_exists("Beta", "Alpha") is True
        assert store.suggestion_exists("Alpha", "Gamma") is False

    def test_suggestion_exists_honors_status(self, store):
        """Rejected/accepted suggestions do not count as pending."""
        sid = store.add_suggestion("Alpha", "Beta", reason="test")
        store.update_suggestion(sid, "accepted")

        assert store.suggestion_exists("Alpha", "Beta") is False
        assert store.suggestion_exists("Alpha", "Beta", status="accepted") is True
        assert store.suggestion_exists("Alpha", "Beta", status=None) is True

    def test_suggestions_have_dream_indexes(self, store):
        """Schema includes indexes needed by scheduled dream runs."""
        rows = store.conn.execute("PRAGMA index_list('suggestions')").fetchall()
        names = {row["name"] for row in rows}

        assert "idx_suggestions_status_created" in names
        assert "idx_suggestions_status_pair" in names
        assert "idx_suggestions_pair" in names
        columns = {
            row["name"]
            for row in store.conn.execute(
                "PRAGMA table_info(suggestions)"
            ).fetchall()
        }
        assert "identity_kind" in columns

    def test_node_id_identity_requires_existing_endpoints(self, store):
        with pytest.raises(ValueError, match="do not exist"):
            store.add_suggestion(
                "missing-a",
                "missing-b",
                source="custom-id-producer",
                identity_kind="node_id",
            )


class TestAcceptSuggestion:
    def test_accept_suggestion(self, store):
        """Accept a suggestion, verify edge created."""
        # Create the concept nodes first
        store.add_node("Machine Learning", node_id="ml", node_type="concept")
        store.add_node("Graph Theory", node_id="gt", node_type="concept")
        store.add_edge("ml", "gt", provenance="initial")  # prevent orphan issues

        # Add suggestion
        sid = store.add_suggestion(
            concept_a="Machine Learning",
            concept_b="Graph Theory",
            reason="optimization link",
        )

        # Accept it
        store.update_suggestion(sid, "accepted")

        # Verify status changed
        pending = store.pending_suggestions()
        assert len(pending) == 0

    def test_accept_creates_edge_via_cli(self, tmp_path):
        """Accept through suggest --accept creates an edge."""
        d = str(tmp_path)
        run("init", data_dir=d)

        # Create nodes with known titles directly via store
        cfg = Config(data_dir=d)
        s = Store(cfg)
        s.add_node("Alpha Concept", node_id="alpha", node_type="concept")
        s.add_node("Beta Concept", node_id="beta", node_type="concept")
        s.add_edge("alpha", "beta")  # prevent orphan

        sid = s.add_suggestion(
            concept_a="Alpha Concept",
            concept_b="Beta Concept",
            reason="both use optimization",
        )
        s.close()

        # Accept via CLI
        r = run("suggest", "--accept", str(sid), data_dir=d)
        assert r.returncode == 0
        assert "Accepted" in r.stdout or "created" in r.stdout.lower()

    def test_accept_resolves_stable_node_ids_via_cli(self, tmp_path):
        """Dream proposals use IDs so duplicate titles stay unambiguous."""
        d = str(tmp_path)
        run("init", data_dir=d)

        cfg = Config(data_dir=d)
        s = Store(cfg)
        s.add_node("Alpha Concept", node_id="alpha", node_type="concept")
        s.add_node("Beta Concept", node_id="beta", node_type="concept")
        sid = s.add_suggestion(
            concept_a="alpha",
            concept_b="beta",
            reason="shared domain",
            source="dream-cycle-domain",
            identity_kind="node_id",
        )
        assert s.pending_suggestions()[0]["identity_kind"] == "node_id"
        s.close()

        result = run("suggest", "--accept", str(sid), data_dir=d)

        assert result.returncode == 0
        assert "Accepted" in result.stdout
        reopened = Store(cfg)
        assert reopened.edges_from("alpha", semantic_only=True)
        reopened.close()

    def test_accept_uses_identity_kind_to_disambiguate_title_from_node_id(
        self, tmp_path
    ):
        """A title equal to another node's ID must not redirect the edge."""
        d = str(tmp_path)
        run("init", data_dir=d)

        cfg = Config(data_dir=d)
        store = Store(cfg)
        store.add_node("Wrong ID match", node_id="shared-label")
        store.add_node("shared-label", node_id="title-owner")
        store.add_node("Destination", node_id="destination")
        suggestion_id = store.add_suggestion(
            concept_a="shared-label",
            concept_b="Destination",
            reason="human title suggestion",
            source="mcp-learn",
        )
        store.close()

        result = run("suggest", "--accept", str(suggestion_id), data_dir=d)

        assert result.returncode == 0
        reopened = Store(cfg)
        assert any(
            edge["to_id"] == "destination"
            for edge in reopened.edges_from(
                "title-owner", semantic_only=True
            )
        )
        assert not reopened.edges_from("shared-label", semantic_only=True)
        reopened.close()

    def test_accept_refuses_ambiguous_title(self, tmp_path):
        """A mutable display title is never resolved by arbitrary row order."""
        d = str(tmp_path)
        run("init", data_dir=d)

        cfg = Config(data_dir=d)
        store = Store(cfg)
        store.add_node("Duplicate", node_id="first")
        store.add_node("Duplicate", node_id="second")
        store.add_node("Destination", node_id="destination")
        suggestion_id = store.add_suggestion(
            "Duplicate",
            "Destination",
            source="mcp-learn",
            identity_kind="title",
        )
        store.close()

        result = run("suggest", "--accept", str(suggestion_id), data_dir=d)

        assert result.returncode == 0
        assert "ambiguous" in result.stderr
        reopened = Store(cfg)
        assert not reopened.edges_from("first", semantic_only=True)
        assert not reopened.edges_from("second", semantic_only=True)
        assert reopened.pending_suggestions()[0]["id"] == suggestion_id
        reopened.close()


class TestResolveSuggestionNode:
    def test_a_superseded_title_resolves_to_its_successor(self, store):
        # supersede_node gives the successor the same 60-character title.
        prefix = "Decision (2026-12-08, PR #12, branch cache-layout): the cache "
        old = store.add_node(prefix[:60], content=prefix + "keys by tenant.",
                             node_type="decision")
        new = store.supersede_node(old, prefix + "keys by tenant and region.")
        assert new["title"] == store.get_node(old)["title"]

        assert store.resolve_suggestion_node(
            prefix[:60].upper(), "title")["id"] == new["id"]

    def test_two_current_nodes_of_one_title_stay_ambiguous(self, store):
        old = store.add_node("Shared title", node_type="decision")
        store.supersede_node(old, "Shared title")
        store.add_node("Shared title")

        with pytest.raises(ValueError, match="ambiguous"):
            store.resolve_suggestion_node("Shared title", "title")

    def test_a_superseded_alias_resolves_to_its_successor(self, store):
        old = store.add_node("Old name", aka=["Nickname"])
        current = store.add_node("New name", aka=["Nickname"])
        store.update_node(old, status="superseded",
                          extra={"superseded_by": current})

        assert store.resolve_suggestion_node("Nickname", "title")["id"] == current

    def test_another_node_reusing_a_retitled_nodes_old_title_stays_ambiguous(
        self, store
    ):
        old = store.add_node("Cache layout decision", node_type="decision")
        store.supersede_node(old, "A different opening, then the cache layout")
        store.add_node("Cache layout decision")

        with pytest.raises(ValueError, match="ambiguous"):
            store.resolve_suggestion_node("Cache layout decision", "title")

    @pytest.mark.parametrize("wrap", [
        lambda node_id: [node_id],
        lambda node_id: {"id": node_id},
        lambda node_id: None,
    ], ids=["list", "object", "null"])
    @pytest.mark.parametrize("by_alias", [False, True], ids=["title", "alias"])
    def test_a_malformed_successor_link_stays_ambiguous(self, store, wrap, by_alias):
        aka = ["Shared name"] if by_alias else []
        current = store.add_node("Current" if by_alias else "Shared name", aka=aka)
        store.add_node("Old" if by_alias else "Shared name", aka=aka,
                       status="superseded",
                       extra={"superseded_by": wrap(current)})

        with pytest.raises(ValueError, match="ambiguous"):
            store.resolve_suggestion_node("Shared name", "title")

    def test_a_chain_of_supersedes_resolves_to_the_last(self, store):
        prefix = "Decision (2026-12-08, PR #12, branch cache-layout): the cache "
        first = store.add_node(prefix[:60], content=prefix + "keys by tenant.",
                               node_type="decision")
        second = store.supersede_node(first, prefix + "keys by tenant and region.")
        third = store.supersede_node(second["id"], prefix + "keys by region.")

        assert store.resolve_suggestion_node(prefix[:60], "title")["id"] == third["id"]


class TestRejectSuggestion:
    def test_reject_suggestion(self, store):
        """Reject and verify it's no longer pending."""
        sid = store.add_suggestion("A", "B", reason="test")

        # Should be pending
        assert len(store.pending_suggestions()) == 1

        # Reject
        store.update_suggestion(sid, "rejected")

        # Should no longer be pending
        assert len(store.pending_suggestions()) == 0

    def test_reject_via_cli(self, tmp_path):
        """Reject through suggest --reject removes from pending."""
        d = str(tmp_path)
        run("init", data_dir=d)

        # Add a suggestion directly
        cfg = Config(data_dir=d)
        s = Store(cfg)
        sid = s.add_suggestion("A", "B", reason="test")
        s.close()

        r = run("suggest", "--reject", str(sid), data_dir=d)
        assert r.returncode == 0
        assert "Rejected" in r.stdout


class TestSuggestCLI:
    def test_suggest_cli_list_empty(self, tmp_path):
        """Test suggest command with no suggestions."""
        d = str(tmp_path)
        run("init", data_dir=d)

        r = run("suggest", data_dir=d)
        assert r.returncode == 0
        assert "No pending" in r.stdout

    def test_suggest_cli_list_with_suggestions(self, tmp_path):
        """Test suggest command shows pending suggestions."""
        d = str(tmp_path)
        run("init", data_dir=d)

        # Add suggestions
        cfg = Config(data_dir=d)
        s = Store(cfg)
        s.add_suggestion("Concept Alpha", "Concept Beta", reason="analogy detected")
        s.add_suggestion("Concept Gamma", "Concept Delta", reason="co-occurrence")
        s.close()

        r = run("suggest", data_dir=d)
        assert r.returncode == 0
        assert "Concept Alpha" in r.stdout
        assert "Concept Beta" in r.stdout
        assert "Bridge Opportunities" in r.stdout

    def test_suggest_cli_json(self, tmp_path):
        """Test suggest --json output."""
        d = str(tmp_path)
        run("init", data_dir=d)

        cfg = Config(data_dir=d)
        s = Store(cfg)
        s.add_suggestion("X", "Y", reason="test")
        s.close()

        r = run("suggest", "--json", data_dir=d)
        assert r.returncode == 0
        data = json.loads(r.stdout)
        assert isinstance(data, list)
        assert len(data) == 1
        assert data[0]["concept_a"] == "X"


class TestRetireDepartedSuggestions:
    def test_a_cross_component_suggestion_whose_node_left_is_stale(self, store):
        kept = store.add_node("Kept concept")
        gone = store.add_node("Departed concept")
        store.add_node("Other concept")
        departed = store.add_suggestion(
            "Kept concept", "Departed concept", source="cron-auto-suggest")
        live = store.add_suggestion(
            "Kept concept", "Other concept", source="cron-auto-suggest")
        store.delete_node(gone)

        assert store.retire_departed_suggestions(dry_run=True) == 1
        assert {s["id"] for s in store.pending_suggestions()} == {departed, live}

        assert store.retire_departed_suggestions() == 1
        assert [s["id"] for s in store.pending_suggestions()] == [live]
        status = store.conn.execute(
            "SELECT status FROM suggestions WHERE id = ?", (departed,)).fetchone()[0]
        assert status == "stale"
        assert store.retire_departed_suggestions() == 0
        assert store.get_node(kept) is not None

    def test_a_node_id_suggestion_whose_node_left_is_stale(self, store):
        a = store.add_node("First concept")
        b = store.add_node("Second concept")
        store.add_suggestion(a, b, source="dream-cycle", identity_kind="node_id")
        store.delete_node(b)

        assert store.retire_departed_suggestions() == 1
        assert store.pending_suggestions() == []

    def test_an_alias_still_resolves(self, store):
        store.add_node("Kept concept")
        store.add_node("Renamed concept", aka=["Original concept"])
        store.add_suggestion(
            "Kept concept", "original CONCEPT", source="cron-auto-suggest")

        assert store.retire_departed_suggestions() == 0
        assert len(store.pending_suggestions()) == 1

    def test_a_title_another_producer_names_stays_pending(self, store):
        # It may name a concept someone has yet to add.
        store.add_node("Kept concept")
        store.add_suggestion("Kept concept", "Concept to add", source="mcp-learn")

        assert store.retire_departed_suggestions() == 0
        assert len(store.pending_suggestions()) == 1

    def test_a_retired_pair_can_be_raised_again_once_its_node_returns(self, store):
        store.add_node("Kept concept")
        gone = store.add_node("Departed concept")
        retired = store.add_suggestion(
            "Kept concept", "Departed concept", source="cron-auto-suggest")
        store.delete_node(gone)
        assert store.retire_departed_suggestions() == 1

        store.add_node("Departed concept")
        assert not store.suggestion_exists(
            "Kept concept", "Departed concept", status=None)
        raised = store.add_suggestion(
            "Kept concept", "Departed concept", source="cron-auto-suggest")
        assert raised != retired
        assert [s["id"] for s in store.pending_suggestions()] == [raised]

    def test_dream_retires_them_and_stops_warning(self, store, caplog, tmp_path):
        from kindex.config import Config
        from kindex.dream import dream_lightweight

        store.add_node("Kept concept")
        gone = store.add_node("Departed concept")
        store.add_suggestion(
            "Kept concept", "Departed concept", source="cron-auto-suggest")
        store.delete_node(gone)

        with caplog.at_level("WARNING", logger="kindex.dream"):
            results = dream_lightweight(Config(data_dir=str(tmp_path)), store)
        assert results["suggestions_retired"] == 1
        assert not [r for r in caplog.records if "not auto-applied" in r.getMessage()]
        assert store.pending_suggestions() == []
