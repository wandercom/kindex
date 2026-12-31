"""Tests for ingestion — project scanning, .conv files, session learning."""

import json
import sqlite3
import subprocess
from pathlib import Path

import pytest

from kindex.config import Config
from kindex.store import Store


def _canonical_checkout(path):
    """Positive ingestion fixtures represent real primary checkouts.

    Canonical/WIP contract: unclassified ordinary folders are no longer
    implicitly indexable. Keep the original ingestion outcomes and supply
    their canonical Git identity explicitly, without committing any content.
    """
    path.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", str(path)], check=True)
    return path


@pytest.fixture
def store_with_projects(tmp_path):
    """Create a store and fake project structure for testing."""
    data_dir = tmp_path / "data"
    projects_dir = tmp_path / "projects"

    # Create fake projects with CLAUDE.md
    proj_a = projects_dir / "project-alpha"
    proj_a.mkdir(parents=True)
    (proj_a / "CLAUDE.md").write_text(
        "# Project Alpha\n\nThis project uses stigmergy for coordination.\n"
        "It implements the Ambient Structure Discovery pattern.\n"
    )
    (proj_a / "pyproject.toml").write_text("[project]\nname = 'alpha'\n")

    proj_b = projects_dir / "project-beta"
    proj_b.mkdir(parents=True)
    (proj_b / "CLAUDE.md").write_text(
        "# Project Beta\n\nA database tool for graph analytics.\n"
    )
    (proj_b / "package.json").write_text("{}")

    # A project with no CLAUDE.md — should be skipped
    proj_c = projects_dir / "project-gamma"
    proj_c.mkdir(parents=True)
    (proj_c / "README.md").write_text("# Gamma\n")
    for project in (proj_a, proj_b, proj_c):
        _canonical_checkout(project)

    cfg = Config(data_dir=str(data_dir), project_dirs=[str(projects_dir)])
    s = Store(cfg)
    yield s, cfg, projects_dir
    s.close()


@pytest.mark.parametrize("with_claude_md", [False, True])
def test_project_adapter_counts_distinct_projects(tmp_path, with_claude_md):
    from kindex.adapters.projects import adapter

    root = tmp_path / "projects"
    project = _canonical_checkout(root / "iris")
    (project / "README.md").write_text("# Iris\n")
    if with_claude_md:
        (project / "CLAUDE.md").write_text("# Iris\nProject context.\n")
    config = project / ".kin" / "config"
    config.parent.mkdir()
    config.write_text("name: iris\ndescription: Example iris\n")
    cfg = Config(data_dir=str(tmp_path / "data"), project_dirs=[str(root)])
    store = Store(cfg)
    try:
        first = adapter.ingest(store, _config=cfg)
        assert (first.created, first.updated) == (1, 0)
        original, = store.all_nodes(node_type="project")

        repeat = adapter.ingest(store, _config=cfg)
        assert (repeat.created, repeat.updated) == (0, 1)
        repeated, = store.all_nodes(node_type="project")
        assert repeated["id"] == original["id"]

        config.write_text("name: iris\ndescription: Revised iris\n")
        changed = adapter.ingest(store, _config=cfg)
        assert (changed.created, changed.updated) == (0, 1)
        revised, = store.all_nodes(node_type="project")
        assert revised["id"] == original["id"]
        assert revised["content"] == "Revised iris"
    finally:
        store.close()


@pytest.mark.parametrize("shadow_function_list", [False, True])
def test_project_adapter_with_active_reader(tmp_path, shadow_function_list):
    from kindex.adapters.projects import adapter

    root = tmp_path / "projects"
    project = _canonical_checkout(root / "iris")
    (project / "README.md").write_text("# Iris\n")
    (project / ".kin").mkdir()
    (project / ".kin/config").write_text("name: iris\ndescription: Example iris\n")
    cfg = Config(data_dir=str(tmp_path / "data"), project_dirs=[str(root)])
    store = Store(cfg)
    observer = Store(cfg)
    try:
        conn = store.conn
        if shadow_function_list:
            conn.execute("CREATE TEMP TABLE pragma_function_list (label TEXT)")
        schema = "SELECT type, name FROM sqlite_temp_master ORDER BY type, name"
        before = conn.execute(schema).fetchall()
        reader = conn.execute("SELECT name FROM sqlite_master ORDER BY name")
        assert reader.fetchone() is not None
        for expected in [(1, 0), (0, 1)]:
            result = adapter.ingest(store, _config=cfg)
            assert len(observer.all_nodes(node_type="project")) == 1
            assert (result.created, result.updated) == expected
            assert not result.errors
            assert conn.execute(schema).fetchall() == before
        assert reader.fetchall()
    finally:
        observer.close()
        store.close()


@pytest.mark.parametrize("caller_transaction", [False, True])
def test_project_adapter_rollback_does_not_restore_triggers(
    store_with_projects, caller_transaction
):
    from kindex.adapters.projects import adapter

    store, cfg, root = store_with_projects
    config = root / "project-alpha" / ".kin" / "config"
    config.parent.mkdir()
    config.write_text("audience: null\n")
    conn = store.conn
    triggers = "SELECT name FROM sqlite_temp_master WHERE type='trigger' ORDER BY name"
    before = conn.execute(triggers).fetchall()
    if caller_transaction:
        conn.execute("BEGIN")

    with pytest.raises(sqlite3.IntegrityError, match="nodes.audience"):
        adapter.ingest(store, _config=cfg)
    conn.rollback()
    assert conn.execute(triggers).fetchall() == before

    config.write_text("audience: team\n")
    retry = adapter.ingest(store, _config=cfg)
    assert (retry.created, retry.updated) == (0, 1)


def test_project_adapter_preserves_uncommitted_caller_work(tmp_path):
    from kindex.adapters.projects import adapter

    root = tmp_path / "projects"
    project = _canonical_checkout(root / "iris")
    (project / ".kin").mkdir()
    (project / ".kin/config").write_text("audience: null\n")
    cfg = Config(data_dir=str(tmp_path / "data"), project_dirs=[str(root)])
    store = Store(cfg)
    try:
        conn = store.conn
        conn.execute("CREATE TEMP TABLE pending (value INTEGER)")
        conn.execute("INSERT INTO pending VALUES (1)")
        assert conn.in_transaction
        with pytest.raises(sqlite3.IntegrityError, match="nodes.audience"):
            adapter.ingest(store, _config=cfg)
        assert conn.execute("SELECT value FROM pending").fetchone()[0] == 1
        conn.rollback()
        assert conn.execute("SELECT value FROM pending").fetchone() is None
    finally:
        store.close()


def test_project_adapter_preserves_caller_trigger(store_with_projects):
    from kindex.adapters.projects import adapter

    store, cfg, _ = store_with_projects
    adapter.ingest(store, _config=cfg)
    store.conn.execute(
        "CREATE TEMP TRIGGER project_update AFTER UPDATE ON nodes BEGIN SELECT 1; END"
    )
    query = "SELECT sql FROM sqlite_temp_master WHERE type='trigger' AND name='project_update'"
    original = store.conn.execute(query).fetchone()[0]
    assert adapter.ingest(store, _config=cfg).created == 0
    assert store.conn.execute(query).fetchone()[0] == original


def test_project_adapter_refuses_before_opening_store(tmp_path):
    from kindex.adapters.projects import adapter

    (tmp_path / ".kindex-no-index").touch()
    data = tmp_path / "data"
    cfg = Config(data_dir=str(data), project_dirs=[])
    store = Store(cfg)
    try:
        with pytest.raises(ValueError, match="transient workspaces"):
            adapter.ingest(store, _config=cfg)
        assert not data.exists()
    finally:
        store.close()


def test_concurrent_project_ingestion_counts_one_insert(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    from unittest.mock import patch

    from kindex.adapters.projects import adapter

    root = tmp_path / "projects"
    project = _canonical_checkout(root / "iris")
    (project / "README.md").write_text("# Iris\n")
    (project / ".kin").mkdir()
    (project / ".kin/config").write_text("name: iris\ndescription: Example iris\n")
    cfg = Config(data_dir=str(tmp_path / "data"), project_dirs=[str(root)])
    ready = Barrier(2, timeout=15)

    def ingest():
        store = Store(cfg)
        add_node = store.add_node

        def synchronized_add(**kwargs):
            ready.wait()  # Both scans have already observed a missing project.
            return add_node(**kwargs)

        try:
            with patch.object(store, "add_node", synchronized_add):
                result = adapter.ingest(store, _config=cfg)
            return result.created, result.updated
        finally:
            store.close()

    reader = Store(cfg)
    try:
        assert not reader.all_nodes(node_type="project")
        with ThreadPoolExecutor(max_workers=2) as pool:
            requests = [pool.submit(ingest) for _ in range(2)]
            assert sorted(request.result() for request in requests) == [(0, 1), (1, 0)]
        assert len(reader.all_nodes(node_type="project")) == 1
    finally:
        reader.close()


class TestScanProjects:
    def test_finds_claude_md_projects(self, store_with_projects):
        s, cfg, _ = store_with_projects
        from kindex.ingest import scan_projects
        count = scan_projects(cfg, s)
        assert count == 2  # alpha and beta

    def test_creates_project_nodes(self, store_with_projects):
        s, cfg, _ = store_with_projects
        from kindex.ingest import scan_projects
        scan_projects(cfg, s)
        nodes = s.all_nodes(node_type="project")
        assert len(nodes) == 2
        titles = [n["title"] for n in nodes]
        assert "Project Alpha" in titles
        assert "Project Beta" in titles

    def test_infers_domains(self, store_with_projects):
        s, cfg, _ = store_with_projects
        from kindex.ingest import scan_projects
        scan_projects(cfg, s)
        nodes = {n["title"]: n for n in s.all_nodes(node_type="project")}
        assert "python" in nodes["Project Alpha"]["domains"]
        assert "javascript" in nodes["Project Beta"]["domains"]

    def test_idempotent(self, store_with_projects):
        s, cfg, _ = store_with_projects
        from kindex.ingest import scan_projects
        count1 = scan_projects(cfg, s)
        count2 = scan_projects(cfg, s)
        assert count1 == 2
        assert count2 == 0  # already exists

    def test_updates_on_content_change(self, store_with_projects):
        s, cfg, projects_dir = store_with_projects
        from kindex.ingest import scan_projects
        scan_projects(cfg, s)

        # Change CLAUDE.md content
        alpha_md = projects_dir / "project-alpha" / "CLAUDE.md"
        alpha_md.write_text("# Project Alpha\n\nUpdated content here.\n")

        count = scan_projects(cfg, s)
        assert count == 0  # not a new node, but content was updated

    def test_auto_links_to_existing_nodes(self, store_with_projects):
        s, cfg, _ = store_with_projects
        # Pre-add a concept node
        s.add_node("Stigmergy", content="Coordination through traces", node_id="stig")
        from kindex.ingest import scan_projects
        scan_projects(cfg, s)

        # Project Alpha mentions stigmergy — should be linked
        alpha_slug = "proj-projects-project-alpha"
        edges = s.edges_from(alpha_slug)
        linked_ids = [e["to_id"] for e in edges]
        assert "stig" in linked_ids


class TestKinFiles:
    def test_reads_kin_file(self, store_with_projects):
        s, cfg, projects_dir = store_with_projects
        from kindex.ingest import scan_kin_files, scan_projects

        # First create the project nodes
        scan_projects(cfg, s)

        # Add a .kin/config
        kin_dir = projects_dir / "project-alpha" / ".kin"
        kin_dir.mkdir(exist_ok=True)
        (kin_dir / "config").write_text("audience: team\ndomains: [engineering, ml]\n")

        count = scan_kin_files(cfg, s)
        assert count >= 1

        # Check audience was updated
        slug = "proj-projects-project-alpha"
        node = s.get_node(slug)
        assert node["audience"] == "team"

    def test_creates_from_conv_if_no_claude_md(self, tmp_path):
        data_dir = tmp_path / "data"
        projects_dir = tmp_path / "projects"

        proj = projects_dir / "solo-project"
        proj.mkdir(parents=True)
        _canonical_checkout(proj)
        kin_dir = proj / ".kin"
        kin_dir.mkdir(exist_ok=True)
        (kin_dir / "config").write_text(
            "title: Solo Project\naudience: private\n"
            "domains: [research]\ndescription: A research project.\n"
        )

        cfg = Config(data_dir=str(data_dir), project_dirs=[str(projects_dir)])
        s = Store(cfg)

        from kindex.ingest import scan_kin_files
        count = scan_kin_files(cfg, s)
        assert count == 1

        nodes = s.all_nodes(node_type="project")
        assert len(nodes) == 1
        assert nodes[0]["title"] == "Solo Project"
        assert nodes[0]["audience"] == "private"
        s.close()


class TestScanSessions:
    def test_scans_jsonl_sessions(self, tmp_path):
        data_dir = tmp_path / "data"
        project = _canonical_checkout(tmp_path / "canonical-project")
        claude_dir = tmp_path / "claude"
        projects_dir = claude_dir / "projects" / "-Users-test-Code-MyProject"
        projects_dir.mkdir(parents=True)

        # Create a fake session JSONL
        session_file = projects_dir / "abc123def456.jsonl"
        lines = [
            json.dumps({"cwd": str(project), "role": "user", "content": "Tell me about stigmergy"}),
            json.dumps({"role": "assistant", "content": "Stigmergy is coordination through environmental traces. Ambient Structure Discovery uses it."}),
            json.dumps({"role": "user", "content": "How does it relate to emergence?"}),
            json.dumps({"role": "assistant", "content": "Emergence Architecture builds on stigmergic principles to create self-organizing systems."}),
        ]
        session_file.write_text("\n".join(lines))

        cfg = Config(data_dir=str(data_dir), claude_dir=str(claude_dir))
        s = Store(cfg)

        from kindex.ingest import scan_sessions
        count = scan_sessions(cfg, s, limit=5)
        assert count >= 1

        sessions = s.all_nodes(node_type="session")
        assert len(sessions) >= 1
        s.close()

    def test_idempotent_sessions(self, tmp_path):
        data_dir = tmp_path / "data"
        project = _canonical_checkout(tmp_path / "canonical-project")
        claude_dir = tmp_path / "claude"
        projects_dir = claude_dir / "projects" / "-Users-test-Code-Proj"
        projects_dir.mkdir(parents=True)

        session_file = projects_dir / "session12345.jsonl"
        session_file.write_text(
            json.dumps({"cwd": str(project), "role": "assistant", "content": [{"type": "text", "text": "The Emergence Architecture pattern uses stigmergic coordination."}]})
        )

        cfg = Config(data_dir=str(data_dir), claude_dir=str(claude_dir))
        s = Store(cfg)

        from kindex.ingest import scan_sessions
        count1 = scan_sessions(cfg, s, limit=5)
        count2 = scan_sessions(cfg, s, limit=5)
        assert count2 == 0  # already ingested
        s.close()

    def test_scans_codex_jsonl_sessions(self, tmp_path):
        data_dir = tmp_path / "data"
        project = _canonical_checkout(tmp_path / "canonical-project")
        codex_dir = tmp_path / "codex"
        sessions_dir = codex_dir / "sessions" / "2026" / "05" / "03"
        sessions_dir.mkdir(parents=True)

        session_file = sessions_dir / "rollout-2026-05-03T11-20-01-abcdef123456.jsonl"
        lines = [
            json.dumps({
                "type": "session_meta",
                "payload": {
                    "id": "abcdef123456",
                    "cwd": str(project),
                    "cli_version": "0.128.0",
                    "model_provider": "openai",
                },
            }),
            json.dumps({
                "type": "response_item",
                "payload": {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "Tell me about kindex memory"}],
                },
            }),
            json.dumps({
                "type": "response_item",
                "payload": {
                    "type": "message",
                    "role": "assistant",
                    "content": [{
                        "type": "output_text",
                        "text": "Kindex memory stores Codex sessions as knowledge graph context. Ambient Structure Discovery uses session traces.",
                    }],
                },
            }),
        ]
        session_file.write_text("\n".join(lines))

        cfg = Config(data_dir=str(data_dir), codex_dir=str(codex_dir))
        s = Store(cfg)

        from kindex.ingest import scan_codex_sessions
        count = scan_codex_sessions(cfg, s, limit=5)

        assert count >= 1
        sessions = s.all_nodes(node_type="session")
        assert len(sessions) >= 1
        assert sessions[0]["id"].startswith("codex-session-")
        assert sessions[0]["extra"]["agent"] == "codex"
        s.close()

    def test_codex_sessions_idempotent(self, tmp_path):
        data_dir = tmp_path / "data"
        project = _canonical_checkout(tmp_path / "canonical-project")
        codex_dir = tmp_path / "codex"
        sessions_dir = codex_dir / "sessions" / "2026" / "05" / "03"
        sessions_dir.mkdir(parents=True)

        session_file = sessions_dir / "rollout-abcdef123456.jsonl"
        session_file.write_text("\n".join([
            json.dumps({"type": "session_meta", "payload": {"id": "abcdef123456", "cwd": str(project)}}),
            json.dumps({
                "type": "response_item",
                "payload": {
                    "type": "message",
                    "role": "assistant",
                    "content": [{
                        "type": "output_text",
                        "text": "Kindex memory stores Codex sessions as knowledge graph context. Ambient Structure Discovery uses session traces.",
                    }],
                },
            }),
        ]))

        cfg = Config(data_dir=str(data_dir), codex_dir=str(codex_dir))
        s = Store(cfg)

        from kindex.ingest import scan_codex_sessions
        count1 = scan_codex_sessions(cfg, s, limit=5)
        count2 = scan_codex_sessions(cfg, s, limit=5)

        assert count1 >= 1
        assert count2 == 0
        s.close()


class TestAudienceInference:
    def test_personal_is_private(self):
        from kindex.ingest import _infer_audience
        assert _infer_audience(Path("/Users/me/Personal/journal")) == "private"

    def test_code_is_team(self):
        from kindex.ingest import _infer_audience
        assert _infer_audience(Path("/Users/me/Code/webapp")) == "team"

    def test_work_is_team(self):
        from kindex.ingest import _infer_audience
        assert _infer_audience(Path("/Users/me/Work/project")) == "team"

    def test_default_is_private(self):
        from kindex.ingest import _infer_audience
        assert _infer_audience(Path("/tmp/random")) == "private"
