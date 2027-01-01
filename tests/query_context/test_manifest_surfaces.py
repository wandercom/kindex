"""Public CLI, FastMCP registration and real local stdio against the same graph."""
import asyncio
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.server.fastmcp.exceptions import ToolError

import kindex
from kindex import evidence_manifest, mcp_server, query_context
from kindex.schema import SCHEMA_VERSION
from kindex.store import Store
from kindex.trust import normalize_rfc3339

TOOL = "context_evidence_manifest"
ERROR = "Evidence manifest is unavailable"


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def verified(text):
    result = json.loads(text)
    assert canonical(result) == text
    expected = result.pop("manifest_sha256")
    assert hashlib.sha256(canonical(result).encode()).hexdigest() == expected
    instant = result.pop("evaluated_at")
    assert instant.endswith("Z") and normalize_rfc3339(instant, field="evaluated_at") == instant
    return result


def process_env(env):
    return {
        "PATH": os.environ.get("PATH", ""), "HOME": str(env.root / "home"),
        "XDG_CONFIG_HOME": str(env.root / "home" / ".config"), "XDG_STATE_HOME": str(env.root / "state"),
        "KIN_CLIENT": "claude-code", "KIN_PROJECT_PATH": env.project,
        "PYTHONDONTWRITEBYTECODE": "1", "KIN_NO_SCHEDULER_WRITES": "1",
        "PYTHONPATH": str(Path(kindex.__file__).resolve().parents[1]),
    }


def cli(env, ids, *extra, selectors=None):
    if selectors is None:
        selectors = ["--data-dir", env.cfg.data_dir, "--project-path", env.project]
    arguments = [sys.executable, "-m", "kindex.cli", "context-evidence",
                 "--evidence-session-id", env.session, *selectors]
    for eid in ids:
        arguments.extend(["--evidence-id", eid])
    return subprocess.run([*arguments, *extra], cwd=env.root, env=process_env(env),
                          capture_output=True, timeout=15, check=False)


def cli_refused(result):
    assert result.returncode == 2
    assert result.stdout == b""
    assert json.loads(result.stderr) == {"error": ERROR}


@pytest.fixture
def server(env, monkeypatch):
    monkeypatch.setattr(mcp_server, "_store", env.rw)
    monkeypatch.setattr(mcp_server, "_config", env.cfg)
    monkeypatch.setenv("KIN_CLIENT", "claude-code")
    monkeypatch.setattr(mcp_server, "_get_store", lambda: pytest.fail("writable MCP host"))
    return mcp_server.mcp


def call(server, **kwargs):
    response = asyncio.run(server.call_tool(TOOL, kwargs))
    assert len(response) == 1
    return verified(response[0].text)


def test_cli_and_full_mcp_return_canonical_library_payload(env, server, monkeypatch):
    node = env.source("invented source 雪 marker", tags=["client:claude"], audience="team",
                      node_id="native-Ω<&>")
    ids = [env.pin(node, "雪"), env.pin(node, "marker")]
    args = {"evidence_session_id": env.session, "evidence_ids": ids}
    before = tuple(env.rw.conn.iterdump())
    library = evidence_manifest.prepare_evidence_manifest(
        env.ro(), **args, project_path=env.project,
        client_scope=query_context.resolve_client_scope(explicit="claude"))
    expected = verified(canonical(library))
    assert expected["status"] == "complete"
    result = cli(env, ids[::-1], "--client", "claude", "--json")
    assert result.returncode == 0 and not result.stderr
    assert result.stdout.endswith(b"\n")
    assert verified(result.stdout[:-1].decode()) == expected
    small = cli(env, ids, "--manifest-bytes", "512")
    assert small.returncode == 0 and not small.stderr
    incomplete = verified(small.stdout[:-1].decode())
    assert incomplete == dict(expected, entries=[], status="incomplete")

    opens = []
    original = Store.__init__

    def track(self, config, **kwargs):
        opens.append(kwargs)
        original(self, config, **kwargs)

    monkeypatch.setattr(Store, "__init__", track)
    assert call(server, **args) == expected
    assert opens == [{"read_only": True, "migrate": False, "manage_project_storage": False}]
    assert call(server, **args, manifest_max_bytes=512) == incomplete
    monkeypatch.setenv("KIN_CLIENT", "codex")
    assert call(server, **args) == incomplete
    monkeypatch.delenv("KIN_CLIENT")
    assert call(server, **args) == incomplete
    assert tuple(env.rw.conn.iterdump()) == before


def test_full_mcp_only_and_strict_before_open(env, server, monkeypatch):
    from kindex import mcp_lite, mcp_remote

    matches = [t for t in asyncio.run(server.list_tools()) if t.name == TOOL]
    assert len(matches) == 1 and matches[0].annotations.readOnlyHint
    schema = matches[0].inputSchema
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == {"evidence_session_id", "evidence_ids"}
    props = schema["properties"]
    assert set(props) == {"evidence_session_id", "evidence_ids", "manifest_max_bytes"}
    assert props["evidence_ids"]["minItems"] == 1 and props["evidence_ids"]["maxItems"] == 12
    assert props["evidence_ids"]["uniqueItems"] and props["evidence_ids"]["items"]["pattern"]
    assert props["manifest_max_bytes"]["default"] == 4096
    assert TOOL not in mcp_lite.LOCAL_TOOLS and TOOL not in mcp_remote.REMOTE_TOOLS

    monkeypatch.setattr(query_context, "open_query_store", lambda *_: pytest.fail("premature Store open"))
    eid = str(uuid4())
    args = {"evidence_session_id": env.session, "evidence_ids": [eid]}
    for change in (
        {"manifest_max_bytes": False}, {"manifest_max_bytes": 4096.0}, {"manifest_max_bytes": "4096"},
        {"manifest_max_bytes": 511}, {"manifest_max_bytes": 8193}, {"evidence_ids": json.dumps([eid])},
        {"evidence_ids": [eid, eid]}, {"evidence_ids": []}, {"evidence_ids": ["PRIVATE_MARKER"]},
        {"evidence_session_id": "é" * 129}, {"client": "PRIVATE_MARKER"}, {"project_path": env.project},
        {"db_path": str(env.rw.db_path)}, {"evaluation_time": "PRIVATE_MARKER"},
    ):
        with pytest.raises(ToolError) as exc:
            call(server, **dict(args, **change))
        assert str(exc.value).endswith(ERROR)
        assert "PRIVATE_MARKER" not in str(exc.value) and env.project not in str(exc.value)
    monkeypatch.setenv("KINDEX_CLIENT", "codex")
    with pytest.raises(ToolError, match=ERROR):
        call(server, **args)


def test_cli_refusals_are_generic_without_writable_fallback(env):
    absent = env.root / "PRIVATE_MISSING_GRAPH"
    eid = str(uuid4())
    for ids, flags in (
        ([], []), ([eid, eid], []), (["PRIVATE_BAD_ID"], []), ([eid], ["--client", "codex"]),
        ([eid], ["--manifest-bytes", "4096.0"]), ([eid], ["--manifest-bytes", "8193"]),
        ([eid], ["--at", "PRIVATE_TIME"]), ([eid], ["--evidence-session-id", "second"]),
        ([eid], ["--client", "codex", "--client", "claude"]),
    ):
        cli_refused(cli(env, ids, *flags))
    cli_refused(cli(env, [eid], selectors=["--data-dir", str(absent)]))
    assert not absent.exists()
    config = env.root / "PRIVATE_CONFIG"
    config.write_text("not: [valid")
    cli_refused(cli(env, [eid], selectors=["--config", str(config)]))


@pytest.mark.parametrize("setup", ["empty", "invalid", "metadata_only"])
def test_cli_unusable_database_has_no_manifest_or_initialization(env, setup):
    directory = env.root / "PRIVATE_DATA"
    directory.mkdir()
    db = directory / "kindex.db"
    if setup == "metadata_only":
        conn = sqlite3.connect(db)
        conn.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)")
        conn.executemany("INSERT INTO meta VALUES (?, ?)",
                         [("schema_version", str(SCHEMA_VERSION)), ("graph_id", str(uuid4()))])
        conn.commit()
        conn.close()
    else:
        db.write_bytes(b"" if setup == "empty" else b"invalid fixture")
    original = db.read_bytes()
    cli_refused(cli(env, [str(uuid4())], selectors=["--data-dir", str(directory)]))
    assert db.read_bytes() == original and list(directory.iterdir()) == [db]


def test_profile_requires_existing_stamp_and_current_schema(env):
    config = env.root / "profiles.yaml"
    config.write_text(json.dumps({"profiles": {"local": {"data_dir": env.cfg.data_dir}}}))
    selectors = ["--config", str(config), "--profile", "local"]
    env.cfg.active_profile = "local"
    env.rw.set_meta("kin_profile", "local")
    ids = [env.pin(env.source("profile fixture", audience="public"), "profile")]
    assert verified(cli(env, ids, selectors=selectors).stdout[:-1].decode())["status"] == "complete"
    for statement in ("DELETE FROM meta WHERE key='kin_profile'",
                      "INSERT INTO meta(key,value) VALUES ('kin_profile','other')",
                      ("UPDATE meta SET value='local' WHERE key='kin_profile';"
                       "UPDATE meta SET value='1' WHERE key='schema_version'")):
        env.rw.conn.executescript(statement)
        before = tuple(env.rw.conn.iterdump())
        cli_refused(cli(env, ids, selectors=selectors))
        assert tuple(env.rw.conn.iterdump()) == before


def test_mcp_uses_request_graph_and_never_creates_missing_graph(env, server, monkeypatch):
    ids = [env.pin(env.source("a scoped request", audience="public"), "request")]
    args = {"evidence_session_id": env.session, "evidence_ids": ids}
    missing = env.root / "PRIVATE_MISSING_GRAPH"
    wrong_config = env.cfg.model_copy(update={"data_dir": str(missing)})
    monkeypatch.setattr(mcp_server, "_config", wrong_config)
    with pytest.raises(ToolError) as exc:
        call(server, **args)
    assert str(exc.value).endswith(ERROR) and str(missing) not in str(exc.value)
    assert not missing.exists()
    token = mcp_server._request_scope.set(SimpleNamespace(repo=env.project, config=env.cfg))
    try:
        assert call(server, **args)["status"] == "complete"
    finally:
        mcp_server._request_scope.reset(token)


def test_real_full_mcp_stdio(env):
    node = env.source("literal withheld from manifest", audience="public", tags=["client:claude"])
    args = {"evidence_session_id": env.session, "evidence_ids": [env.pin(node, "literal")]}
    restricted = env.source("visible span with synthetic-masked-suffix", audience="team")
    mixed = args["evidence_ids"] + [env.pin(restricted, "visible span")]
    mask = env.root / "fixture.mask"
    mask.write_text("FIXTURE_SECRET=synthetic-masked-suffix\n")
    config = env.root / "home" / ".config" / "kindex" / "kin.yaml"
    config.parent.mkdir(parents=True, exist_ok=True)
    settings = env.cfg.model_dump(mode="json")
    settings["secret_mask"] = {"files": [str(mask)]}
    config.write_text(json.dumps(settings))
    params = StdioServerParameters(command=sys.executable, args=["-m", "kindex.mcp_server"],
                                   cwd=env.project, env=process_env(env))
    before = tuple(env.rw.conn.iterdump())
    withheld = cli(env, mixed)
    assert withheld.returncode == 0 and not withheld.stderr
    diagnostic = verified(withheld.stdout[:-1].decode())
    assert diagnostic == {"schema": "kindex.selected_evidence_manifest/1", "requested_count": 2,
                          "status": "incomplete", "entries": []}

    async def exercise():
        async with (
            stdio_client(params) as (reader, writer),
            ClientSession(reader, writer) as client,
        ):
            await client.initialize()
            result = await client.call_tool(TOOL, args)
            assert not result.isError
            payload = verified(result.content[0].text)
            assert payload["status"] == "complete" and payload["entries"][0]["node_id"] == node
            assert "literal" not in result.content[0].text
            hidden = await client.call_tool(TOOL, dict(args, evidence_ids=mixed))
            assert not hidden.isError and verified(hidden.content[0].text) == diagnostic
            bad = await client.call_tool(TOOL, dict(args, db_path="PRIVATE_MARKER"))
            assert bad.isError and ERROR in bad.content[0].text
            assert "PRIVATE_MARKER" not in bad.content[0].text

    asyncio.run(asyncio.wait_for(exercise(), timeout=30))
    assert tuple(env.rw.conn.iterdump()) == before


@pytest.mark.parametrize("selector", ["--data-dir", "--project-path", "--config", "--profile"])
def test_manifest_refuses_duplicate_graph_options_before_config(monkeypatch, capsys, selector):
    from kindex import cli as command

    monkeypatch.setattr(command, "_config", lambda _: pytest.fail("configuration opened"))
    monkeypatch.setattr(sys, "argv", [
        "kin", "context-evidence", "--evidence-session-id", "fixture-session",
        "--evidence-id", str(uuid4()), f"{selector}=first-fixture", selector, "second-fixture",
    ])
    with pytest.raises(SystemExit) as stopped:
        command.main()
    assert stopped.value.code == 2
    captured = capsys.readouterr()
    assert not captured.out
    assert json.loads(captured.err) == {"error": ERROR}
