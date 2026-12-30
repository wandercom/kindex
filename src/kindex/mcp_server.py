"""Kindex MCP Server — agent plugin for the knowledge graph.

Exposes Kindex tools, resources, and prompts via the Model Context Protocol.
Run with: kin-mcp (stdio transport, for Claude Code, Codex, Gemini CLI,
Google Antigravity, OpenCode, Cursor, and other MCP clients)
"""

from __future__ import annotations

import atexit
from contextlib import contextmanager
from contextvars import ContextVar
import functools
import json
import os
import re
import sqlite3
import sys
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import Field as _QueryField

from . import evidence_manifest
from .privacy import redact, redact_serialized, safe_error, redacting_print as print

#: How long a reduced Kinbase sync may run inside one MCP tool call.
KINBASE_SYNC_BUDGET_S = 60.0
#: The most rows one tool call or resource renders; a caller's limit is
#: clamped to it (the host's context is the bound, not the graph's size).
MAX_TOOL_ROWS = 200


def _bounded(limit: int) -> int:
    try:
        value = int(limit)
    except (TypeError, ValueError):
        return MAX_TOOL_ROWS
    return max(1, min(value, MAX_TOOL_ROWS))

try:
    from mcp.server.fastmcp import FastMCP
except ImportError:
    print(
        "Error: the 'mcp' package is not installed.\n"
        "Install with: pip install kindex[mcp]  (or: uv tool install kindex[mcp])\n"
        "See: https://github.com/wandercom/kindex#installation",
        file=sys.stderr,
    )
    sys.exit(1)

# Shared with mcp_lite. Some clients cut long server instructions off, so this goes first.
LOOKUP_GUIDE = (
    "## Looking things up\n"
    "1. `search` with specific terms, such as a ticket ID or error text (`top_k` 5-8 is "
    "usually enough). Already have a node ID? Go straight to `show`\n"
    "2. `show` the 1-3 relevant results by ID before relying on them: `search` returns "
    "only the first 150 characters of each node\n"
    "- To list a tag, use `list_nodes(tags=..., status=\"active\")`; `search` applies `tags` "
    "after ranking, so it can miss matches. Without `status`, `list_nodes` includes archived "
    "and superseded nodes unmarked. It stops at `limit` (default 100, at most 200) without saying so\n"
    "- Re-check a result marked `[verify: ...]` against its source\n"
)

mcp = FastMCP(
    "kindex",
    instructions=(
        "Kindex is a persistent knowledge graph that remembers across sessions. "
        "Use these tools proactively: the user depends on this graph as external memory.\n\n"

        + LOOKUP_GUIDE +
        "- Omit `graph` unless you need one store; `global` needs a configured outer graph "
        "and no active profile\n"
        "- `ask` returns longer evidence, usually with standing directives: use it for broad "
        "questions, not lookups\n\n"

        "## Session lifecycle\n"
        "1. START: `tag_start` or `tag_resume` to name this session\n"
        "2. ORIENT: `search` the current topic to see what's already known\n"
        "3. DURING: capture as you go (see node types below)\n"
        "4. END: `tag_update` with your tag's name, action='end', and a summary\n\n"

        "## What to capture (use `add` with the right node_type)\n"
        "- concept: patterns, facts, key files, domain terms, how things work\n"
        "- decision: architectural choices, trade-offs, why X over Y\n"
        "- question: open problems, things to investigate later\n"
        "- task: actionable work items — link to related concepts so they surface contextually\n"
        "- skill: demonstrated abilities with evidence\n"
        "- constraint: invariants that MUST hold (hard rules, with trigger/action: warn|verify|block)\n"
        "- directive: behavioral guidelines, style rules (soft rules with scope)\n"
        "- watch: things that need monitoring — known instabilities, flaky tests, "
        "APIs that might break, items needing periodic attention (set owner + expires)\n"
        "- checkpoint: pre-flight checklists — things to verify before an event\n\n"

        "## When to use each tool\n"
        "- `search`: before adding — if a matching node already exists, "
        "prefer `edit`/`supersede` over `add` (edit, don't re-add)\n"
        "- Retain either `project:<session>:<id>` or `global:<session>:<id>` "
        "when returned; pass the full reference to follow-on reads and writes\n"
        "- Source-free captures write to the selected store; `graph=\"auto\"` reads "
        "include it and any allowed configured outer graph. Use `graph=\"project\"` "
        "for reads contained to the selected store\n"
        "- In graph-aware sessions, pass current qualified evidence references "
        "in `source_refs` for derived captures; bare IDs are not valid `source_refs`\n"
        "- `add`: capture NEW discoveries as they happen — don't batch, don't wait\n"
        "- `edit`: correct or extend an EXISTING node instead of re-adding a near "
        "duplicate (additive types — decision/constraint/directive/checkpoint/watch — "
        "accept append/expires only)\n"
        "- `supersede`: replace an additive node when its content must actually change — "
        "creates a fresh node linked via a supersedes edge, history preserved\n"
        "- `candidate_create`: stage a quarantined automatic capture; "
        "`candidate_list`/`candidate_show`: inspect quarantined automatic captures; "
        "use `candidate_accept` or `candidate_reject` only after explicit review\n"
        "- `verify`/`invalidate`: assert verification and valid-time state; use "
        "`trusted_only=True` on search/context for admission-controlled recall\n"
        "- `link`: when you notice two concepts relate — specify the relationship type "
        "(relates_to, depends_on, implements, contradicts, blocks, context_of)\n"
        "- `learn`: after reading long files/outputs — bulk-extracts multiple concepts at once\n"
        "- `task_add`: for work items — link them to relevant concepts with the link_to parameter\n"
        "- `task_claim`/`task_release`: coordinate shared work with expiring task claims\n"
        "- `task_done`/`task_list`: manage tasks — they surface contextually via graph proximity\n"
        "- `coord_start`/`coord_post`/`coord_read`/`coord_end`: short-lived agent coordination "
        "state; capture durable discoveries separately with `add` or `learn`\n"
        "- `coord_join`: become a member of a conversation — members get a read cursor "
        "(unread tracking) and receive standing messages in their session context\n"
        "- `coord_attach`: share a graph node with a conversation as a resource — "
        "members see who holds it when it is locked\n"
        "- `coord_inject`: set/clear/list standing messages pushed into member sessions "
        "until cleared (use for 'don't touch X until Y lands')\n"
        "- `lock_acquire`/`lock_release`: advisory node locks — `edit` refuses foreign "
        "locks; locks expire by TTL, so an expired lock never blocks anyone\n"
        "- `watch_add`: for ONGOING monitoring — flaky tests, unstable APIs, items to revisit. "
        "Set owner and expires. Watches surface in every session's context automatically.\n"
        "- `watch_resolve`: when a watched issue is fixed or no longer relevant\n"
        "- `remind_create`: for TIME-BASED triggers — use `action` for shell commands, "
        "`instructions` for Claude, or `wake` for Codex/OpenCode headless wakeups\n"
        "- `suggest`: check for bridge opportunities between disconnected graph clusters\n"
        "- `graph_heal`: diagnose graph health — find orphans, bridges, fading nodes\n"
        "- `graph_merge`: merge duplicate nodes (moves edges, archives source)\n\n"

        "## Linking strategy\n"
        "The graph's value is in connections: when you add a node, `link` it to the nodes it "
        "relates to. Edge types: relates_to (general), depends_on (prerequisite), "
        "implements (realization), contradicts (tension), blocks (impediment), "
        "context_of (background), answers (resolves a question), supersedes (replaces)."
    ),
)

# ── Lazy singleton ────────────────────────────────────────────────────

_store = None
_config = None
_global_write_stores = {}
# Explicit servers supply request-local dependencies without changing the full
# server's lazy singleton or another server's active graph.
_request_scope: ContextVar[Any | None] = ContextVar("kindex_mcp_scope", default=None)


def _reset_singletons():
    """Clear the store/config singletons so the next _get_store re-resolves.

    Registered with config._register_cache_invalidate so bind_root/unbind_root
    invalidate the MCP module-level cache (R1.1, R1.2, AMENDMENT 1 contract).
    """
    global _store, _config
    if _store is not None:
        try:
            _store.close()
        except Exception:
            pass
    _store = None
    _config = None
    for secondary in _global_write_stores.values():
        secondary.close()
    _global_write_stores.clear()


# Register the MCP singleton reset with config's cache-invalidation callback
# so bind_root/unbind_root clear the MCP store/config singletons (R1.2).
from .config import _register_cache_invalidate as _config_register_cb  # noqa: E402
_config_register_cb(_reset_singletons)


class MemoryUnavailableError(RuntimeError):
    """Store open/init failed; tools degrade to a typed error string
    instead of an unhandled exception."""

    def __init__(self, cause: BaseException):
        self.error_class = type(cause).__name__
        # A configuration refusal (an ambiguous scope, an unknown profile)
        # is something the caller can act on, so its remedy travels with the
        # error; a broken database says only its class.
        guidance = getattr(cause, "remedy", "")
        self.remedy = (
            f"{safe_error(cause, limit=600)}; {guidance}" if guidance
            else safe_error(cause, limit=600) if isinstance(cause, ValueError) else ""
        )
        super().__init__(f"memory unavailable ({self.error_class})")


def _safe_output(fn):
    """Project historical data at model egress without rewriting stored bytes.

    Resources and prompts get the tools' memory-unavailable answer here (they
    have no `_tool` guard), and a failure while redacting is reported like
    any other, never as the raw exception."""
    @functools.wraps(fn)
    def projected(*args, **kwargs):
        try:
            result = fn(*args, **kwargs)
            return redact_serialized(result) if isinstance(result, str) else redact(result)
        except MemoryUnavailableError as error:
            if error.remedy:
                return f"Error: memory unavailable ({error.error_class}): {error.remedy}"
            return f"Error: memory unavailable ({error.error_class})"
        except sqlite3.Error as error:
            return f"Error: memory unavailable ({type(error).__name__})"
        except Exception as error:
            raise RuntimeError(safe_error(error)) from None
    return projected


# Leading phrases of the plain-text refusals tools return.
_FAILURE_TEXT = re.compile(
    r"^(Error\b|(?:\w+ )?not found:|Unknown \w+|Invalid JSON\b|No such\b)",
)


def _health_outcome(result) -> str:
    """Whether a tool result is a refusal. Only an `Error:` prefix counted,
    so "Node not found: ..." and a JSON `{"ok": false}` string were successes."""
    if isinstance(result, dict):
        failed = result.get("ok") is False or "error" in result
    elif isinstance(result, str):
        failed = bool(_FAILURE_TEXT.match(result.lstrip()))
        if not failed and result.lstrip().startswith("{"):
            try:
                parsed = json.loads(result)
            except ValueError:
                parsed = None
            failed = isinstance(parsed, dict) and (
                parsed.get("ok") is False or parsed.get("error") is not None)
    else:
        failed = False
    return "failed" if failed else "success"


def _tool(*dargs, **dkwargs):
    """mcp.tool() plus the memory-unavailable guard: a broken store turns
    into a typed tool result on every tool, never a protocol error."""
    def decorate(fn):
        @functools.wraps(fn)
        def guarded(*a, **kw):
            health_outcome = "failed"
            try:
                result = fn(*a, **kw)
                health_outcome = _health_outcome(result)
                return result
            except MemoryUnavailableError as e:
                if e.remedy:
                    return f"Error: memory unavailable ({e.error_class}): {e.remedy}"
                return f"Error: memory unavailable ({e.error_class})"
            except sqlite3.Error as e:
                # The store opened but a query hit a broken/locked DB
                # mid-session — same degraded contract as an open failure
                # (the open-time probe in _get_store catches corruption
                # that SQLite would otherwise defer past open).
                try:
                    from .config import record_degraded
                    if _request_scope.get() is None:
                        record_degraded("mcp", e, config=_config)
                except Exception:
                    pass
                return f"Error: memory unavailable ({type(e).__name__})"
            finally:
                # Record only tool name/outcome, never arguments or result text.
                # Health failure must not replace the requested tool result.
                try:
                    from .supervisor_health import record_mcp
                    if _request_scope.get() is None:
                        record_mcp(fn.__name__, health_outcome)
                except Exception as health_error:
                    print(f"Kindex health recording unavailable ({type(health_error).__name__})", file=sys.stderr)
        return mcp.tool(*dargs, **dkwargs)(_safe_output(guarded))
    return decorate


#: Tools that change notes. An argument they don't know is refused, because
#: dropping it loses what the caller meant to record.
NOTE_WRITE_TOOLS = ("add", "edit", "supersede", "invalidate", "verify", "link", "learn")


def refuse_unknown_fields(server, name: str) -> None:
    """Make one registered tool refuse arguments it doesn't take.

    FastMCP ignores them, so a misspelled field looked saved and wasn't. The
    check runs before validation and names only the fields, never their values.
    """
    from mcp.server.fastmcp.utilities.func_metadata import FuncMetadata
    from pydantic import ConfigDict

    tool = server._tool_manager.get_tool(name)
    previous = tool.fn_metadata

    class KnownArguments(previous.arg_model):
        model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    accepted = list(KnownArguments.model_json_schema(by_alias=True).get("properties", {}))

    class KnownMetadata(FuncMetadata):
        async def call_fn_with_arg_validation(self, fn, fn_is_async, arguments, *rest):
            unknown = sorted(set(arguments) - set(accepted))
            if unknown:
                from .privacy import redact_text
                named = redact_text(", ".join(repr(str(field)[:40]) for field in unknown[:5]))
                raise ValueError(f"nothing was saved: {name} has no field {named}. "
                                 f"It takes: {', '.join(accepted)}.")
            return await super().call_fn_with_arg_validation(fn, fn_is_async, arguments, *rest)

    tool.fn_metadata = KnownMetadata(
        arg_model=KnownArguments, output_schema=previous.output_schema,
        output_model=previous.output_model, wrap_output=previous.wrap_output)
    tool.parameters = KnownArguments.model_json_schema(by_alias=True)


def _get_store():
    """Lazy-init Store and Config singletons.

    A config-load or store-open failure records a degraded-ledger event
    and raises MemoryUnavailableError for the _tool guard; the failed
    singleton stays unset so a later call may recover.
    """
    global _store, _config
    scoped = _request_scope.get()
    if scoped is not None:
        return scoped.store, scoped.config
    if _store is None:
        from .config import launch_config, record_degraded
        from .store import Store

        try:
            _config = launch_config()
        except Exception as e:
            record_degraded("mcp", e)
            raise MemoryUnavailableError(e) from e
        try:
            _store = Store(_config)
            # Force the deferred SQLite open + schema check now: a corrupt
            # DB file must surface HERE as an open/init failure, not as a
            # raw sqlite3 error on the first query inside a tool.
            _store.conn
        except Exception as e:
            broken, _store = _store, None
            try:
                if broken is not None:
                    broken.close()
            except Exception:
                pass
            record_degraded("mcp", e, config=_config)
            raise MemoryUnavailableError(e) from e
        atexit.register(_store.close)
    return _store, _config


def _global_store(store, config, *, write=False):
    """Open the configured outer graph after implicit project selection.

    Reads are SQLite read-only; writes require an explicit global target.
    Explicit profile selection retains its single-graph boundary.
    """
    if _request_scope.get() is not None:
        return None
    from .project_store import is_project_store
    from .store import Store

    project = str(config._project_path) if config._project_path else ""
    home_dir = getattr(config, "_global_data_dir", None)
    if not project or not home_dir or config.active_profile:
        return None
    from .config import Config, launch_profile, record_degraded

    home = None
    try:
        if not is_project_store(store, project):
            return None
        home_config = Config(**config._global_config_data)
        home_config.data_dir = home_dir
        # Profiles are anchored to the user config, not the project config.
        home_config.profiles = config.profiles
        launch_profile(home_config)
        matching_profiles = [name for name, entry in config.profiles.items()
                             if entry.data_dir and
                             home_config.data_path.resolve() ==
                             Path(entry.data_dir).expanduser().resolve()]
        if len(matching_profiles) > 1:
            raise ValueError("Configured global data directory matches multiple profiles")
        home_config.active_profile = matching_profiles[0] if matching_profiles else None
        # A secondary read must not claim, stamp, create, or migrate a user DB.
        home_config._stamp_on_open = False
        if home_config.data_path.resolve() == config.data_path.resolve():
            return None
        key = str(home_config.data_path.resolve())
        if write and key in _global_write_stores:
            return _global_write_stores[key]
        home = Store(home_config, read_only=not write, manage_project_storage=False)
        if not home.db_path.is_file():
            home.close()
            return None
        # An existing but unreadable secondary must fail visibly.
        home.conn
        if not home_config.active_profile:
            row = home.conn.execute(
                "SELECT value FROM meta WHERE key='kin_profile'").fetchone()
            if row is not None:
                raise ValueError("Configured global graph is stamped for a different profile")
    except Exception as error:
        if home is not None:
            try:
                home.close()
            except Exception:
                pass
        try:
            record_degraded("mcp", error, config=config)
        except Exception:
            pass
        raise MemoryUnavailableError(error) from error
    if write:
        _global_write_stores[key] = home
        atexit.register(home.close)
    return home


def _global_read_store(store, config):
    return _global_store(store, config)


@contextmanager
def _selected_read_stores(graph: str = "auto"):
    """Yield selected and optional outer read stores without changing the singleton.

    Explicit project reads never initialize the secondary. The caller owns
    neither store; this context closes only the temporary outer read handle.
    """
    if graph not in ("auto", "project", "global"):
        raise ValueError("graph must be 'auto', 'project', or 'global'")
    selected, config = _get_store()
    if graph == "project":
        yield selected, None
        return
    if graph == "global" and config.active_profile:
        raise ValueError("Global graph is unavailable with an explicit profile")
    outer = _global_read_store(selected, config)
    if graph == "global" and outer is None:
        raise ValueError("Configured global graph is unavailable or missing")
    try:
        yield (selected if graph == "auto" else None), outer
    finally:
        if outer is not None:
            active_error = sys.exc_info()[0]
            try:
                outer.close()
            except Exception as close_error:
                if active_error is None:
                    raise MemoryUnavailableError(close_error) from close_error


def _graph_ref(graph: str, node_id: str) -> str:
    """Bind a displayed node ID to this MCP store selection's lifetime."""
    import secrets

    store, _ = _get_store()
    if not hasattr(store, "_mcp_graph_scope"):
        store._mcp_graph_scope = secrets.token_hex(12)
    return f"{graph}:{store._mcp_graph_scope}:{node_id}"


def _graph_aware_session() -> bool:
    """Whether the selected project can address a configured outer graph.

    Formatting must not open the secondary database just to choose an ID.
    """
    # A lite server also qualifies IDs, binding source_refs and follow-on
    # writes to its fixed repository and stable server lifetime.
    if _request_scope.get() is not None:
        return True
    from .project_store import is_project_store

    store, config = _get_store()
    project = str(config._project_path) if config._project_path else ""
    return (bool(project and getattr(config, "_global_data_dir", None))
            and not config.active_profile and is_project_store(store, project)
            and config.data_path.resolve() !=
            Path(config._global_data_dir).expanduser().resolve())


def _display_ref(graph: str, node_id: str, *, incoming_ref: str = "") -> str:
    """Preserve graph identity for a routed ref or a dual-graph session."""
    if (graph == "global" or incoming_ref.startswith(("project:", "global:"))
            or _graph_aware_session()):
        return _graph_ref(graph, node_id)
    return node_id


def _display_task_record(record: dict | None, graph: str,
                         *, incoming_ref: str = "") -> dict | None:
    if record is not None:
        record["id"] = _display_ref(graph, record["id"], incoming_ref=incoming_ref)
        record["dependencies"] = [
            _display_ref(graph, dependency, incoming_ref=incoming_ref)
            for dependency in record["dependencies"]]
    return record


def _task_with_graph_ref(store, task: dict, graph: str) -> dict:
    """A task for ``format_task_list``: its reference on this server and its state."""
    ref = _display_ref(graph, task["id"])
    task = {**task, "state": _state(store, task, graph)[0]}
    return ({**task, "_graph_source": graph, "_graph_ref": ref}
            if ref != task["id"] else task)


def _split_graph_ref(ref: str) -> tuple[str, str] | None:
    """Reject references issued by a different MCP store selection."""
    if not ref.startswith(("project:", "global:")):
        return None
    graph, sep, rest = ref.partition(":")
    scope, sep, node_id = rest.partition(":")
    store, _ = _get_store()
    if not sep or not node_id or scope != getattr(store, "_mcp_graph_scope", None):
        raise ValueError("Stale graph reference; search again in this MCP session")
    return graph, node_id


def _routed_ref(ref: str, *, write: bool = False):
    """Resolve an MCP graph-qualified ID; caller closes read-only global Stores.

    Bare IDs and titles retain the selected graph. A global-qualified result
    always resolves in global, even when the same ID exists locally.
    """
    store, config = _get_store()
    qualified = _split_graph_ref(ref)
    if qualified and qualified[0] == "global":
        home = _global_store(store, config, write=write)
        if home is None:
            raise ValueError("Global graph is unavailable for this MCP session")
        return home, home.config, qualified[1], "global"
    if qualified:
        return store, config, qualified[1], "project"
    from .store import AmbiguousTitleError

    try:
        primary_match = store.resolve_node_for_write(ref)
    except AmbiguousTitleError as error:
        raise ValueError(f"title_collision: {error}") from error
    if primary_match:
        home = _global_read_store(store, config)
        if home is not None:
            try:
                try:
                    home_match = home.resolve_node_for_write(ref)
                except AmbiguousTitleError as error:
                    raise ValueError(f"title_collision: {error}") from error
                if home_match:
                    raise ValueError(
                        f"Node {ref} exists in both graphs; use a qualified search result ID")
            finally:
                home.close()
    return store, config, ref, "project"


def _write_store_for_graph(graph: str):
    store, config = _get_store()
    if graph in ("", "project"):
        return store, config
    if graph == "global":
        global_store = _global_store(store, config, write=True)
        if global_store is None:
            raise ValueError("Global graph is unavailable for this MCP session")
        return global_store, global_store.config
    raise ValueError("graph must be 'project' or 'global'")


def _derived_write_store(graph: str, source_refs: str, link_refs: str = ""):
    refs = [item.strip() for item in source_refs.split(",")] if source_refs else []
    if any(not ref for ref in refs):
        raise ValueError("Source references must be graph-qualified result IDs")
    sources = [_split_graph_ref(item) for item in refs]
    for ref, source in zip(refs, sources):
        if source is None:
            raise ValueError(f"Source reference {ref} must be a graph-qualified result ID")
    links = [item.strip() for item in link_refs.split(",") if item.strip()]
    link_sources = [_split_graph_ref(item) for item in links]
    primary, config = _get_store()
    for ref, source in zip(refs, sources):
        role, node_id = source
        evidence = primary if role == "project" else _global_read_store(primary, config)
        if evidence is None:
            raise ValueError(f"{role} graph is unavailable for this MCP session")
        try:
            if evidence.peek_node(node_id) is None:
                raise ValueError(f"Source node {ref} is unavailable")
        finally:
            if evidence is not primary:
                evidence.close()
    if any(source and source[0] == "global" for source in (*sources, *link_sources)):
        if graph == "project":
            raise ValueError("Global source requires graph='global' or automatic routing")
        graph = "global"
    graph = graph or "project"
    store, config = _write_store_for_graph(graph)
    return store, config, graph


def _durable_source_refs(source_refs: str) -> list[dict]:
    """Snapshot current session evidence into durable, graph-bound locators."""
    from .models import DurableSourceRef

    primary, config = _get_store()
    records = []
    for ref in dict.fromkeys(item.strip() for item in source_refs.split(",") if item.strip()):
        source = _split_graph_ref(ref)
        if source is None:
            raise ValueError("Source references must be graph-qualified result IDs")
        role, node_id = source
        evidence = primary if role == "project" else _global_read_store(primary, config)
        if evidence is None:
            raise ValueError(f"{role} graph is unavailable for this MCP session")
        try:
            if evidence.peek_node(node_id) is None:
                raise ValueError(f"Source node {ref} is unavailable")
            graph_id = evidence.graph_id
            if not graph_id and evidence is primary:
                # The session's own writable graph; its open skipped stamping
                # only because another writer held the lock at that moment.
                graph_id = primary.ensure_graph_identity()
            if not graph_id and role == "global":
                # This is the existing configured global write boundary, never
                # a write to an arbitrary saved locator or a secondary read.
                writable = _global_store(primary, config, write=True)
                if writable is None:
                    raise ValueError("Source graph has no persistent identity")
                graph_id = writable.ensure_graph_identity()
            if not graph_id:
                raise ValueError("Source graph has no persistent identity; open it writable first")
            records.append(DurableSourceRef(
                node_id=node_id, graph_id=graph_id,
                db_path=str(evidence.db_path.resolve()),
                project_path=str(evidence.config._project_path or ""),
                profile=evidence.config.active_profile or "",
            ).model_dump(mode="json"))
        finally:
            if evidence is not primary:
                evidence.close()
    return records


def _resolve_source_refs(records) -> list[dict]:
    """Inspect saved locators in SQLite read-only mode, without Store setup."""
    from .models import DurableSourceRef

    if not isinstance(records, list):
        return [{"status": "unresolved", "reason": "invalid_source_refs"}]
    results = []
    for raw in records[:MAX_TOOL_ROWS]:
        result = {"source_ref": raw, "status": "unresolved"}
        try:
            source = DurableSourceRef.model_validate(raw)
        except (ValueError, TypeError):
            result["reason"] = "invalid_source_ref"
            results.append(result)
            continue
        conn = None
        try:
            path = Path(source.db_path)
            scoped = _request_scope.get()
            if scoped is not None and path != scoped.store.db_path:
                # Saved provenance is data, not permission to open another
                # graph. Lite's scope remains fixed even when an imported
                # local node carries a valid locator for an outside database.
                result["reason"] = "outside_repository_scope"
                results.append(result)
                continue
            if not path.is_file():
                result["reason"] = "database_missing"
            else:
                conn = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
                conn.row_factory = sqlite3.Row
                conn.execute("PRAGMA query_only=ON")
                identity = conn.execute(
                    "SELECT value FROM meta WHERE key='graph_id'").fetchone()
                if identity is None:
                    result["reason"] = "graph_identity_missing"
                elif identity["value"] != str(source.graph_id):
                    result["reason"] = "graph_identity_mismatch"
                else:
                    node = conn.execute(
                        "SELECT id,title,content,status FROM nodes WHERE id=?",
                        (source.node_id,)).fetchone()
                    if node is None:
                        result["reason"] = "node_missing"
                    else:
                        result.update(status="resolved", node=dict(node))
        except (OSError, sqlite3.Error, ValueError):
            result["reason"] = "database_unavailable"
        finally:
            if conn is not None:
                conn.close()
        results.append(result)
    if len(records) > MAX_TOOL_ROWS:
        results.append({"status": "unresolved", "reason": "resolution_limit",
                        "remaining": len(records) - MAX_TOOL_ROWS})
    return results


def _validated_link_targets(store, graph: str, refs: list[str]) -> list[str]:
    """Resolve all requested links before writing; bare refs must be unambiguous."""
    from .store import AmbiguousTitleError

    primary, primary_config = _get_store()
    other = None
    checked_other = False
    targets = []
    try:
        for ref in refs:
            if not isinstance(ref, str) or not ref.strip():
                raise ValueError("Link target must be a non-empty node ID or title")
            qualified = _split_graph_ref(ref)
            if qualified and qualified[0] != graph:
                raise ValueError("cross-graph links are not supported")
            raw_ref = qualified[1] if qualified else ref
            try:
                target = store.resolve_node_for_write(raw_ref)
            except AmbiguousTitleError as exc:
                raise ValueError(f"title_collision: {exc}") from exc
            if target is None:
                raise ValueError(f"Link target {ref} is unavailable")
            if not qualified:
                if not checked_other:
                    other = (primary if graph == "global" else
                             _global_read_store(primary, primary_config))
                    checked_other = True
                if other is not None:
                    try:
                        other_match = other.resolve_node_for_write(ref)
                    except AmbiguousTitleError:
                        other_match = True
                    if other_match:
                        raise ValueError(
                            f"Node {ref} exists in both graphs; use a qualified search result ID")
            targets.append(target["id"])
    finally:
        if other is not None and other is not primary:
            other.close()
    return targets


def _get_config():
    """Config from the lazy singleton (shares _get_store init)."""
    _, config = _get_store()
    return config


def _node_for_write(store, ref: str):
    """``(node, error)`` for a mutating tool: a title must name one node."""
    from .store import AmbiguousTitleError
    try:
        return store.resolve_node_for_write(ref), ""
    except AmbiguousTitleError as error:
        return None, f"Error: title_collision: {error}"


def _default_agent(agent: str = "") -> str:
    """Explicit agent name, or the resolved stable agent identity."""
    if agent and agent.strip():
        return agent.strip()
    from .config import AgentNotNamedError, launch_config, resolve_agent_id
    from .locks import unnamed_agent_notice
    store, config = _get_store()
    notice = None if _request_scope.get() else unnamed_agent_notice(store, config)
    if notice:
        # The name may have been saved since this server read its configuration.
        config.agent_id = launch_config().agent_id
        if not config.agent_id:
            raise MemoryUnavailableError(AgentNotNamedError(notice))
    return resolve_agent_id(config)


def _agent_without_legacy_store(agent: str = "") -> str:
    """Return a validated inferred agent or leave project_scope to default."""
    if agent and agent.strip():
        return agent.strip()
    if os.environ.get("KIN_AGENT_ID", "").strip():
        return os.environ["KIN_AGENT_ID"].strip()
    try:
        resolved = _default_agent("")
    except MemoryUnavailableError:
        return ""
    from .integrations import HOST_IDENTIFIER_PATTERN
    return resolved if re.fullmatch(HOST_IDENTIFIER_PATTERN, resolved) else ""


def _mcp_client() -> str | None:
    """Client identity used to scope pulled context, from the KIN_CLIENT env.

    A per-client MCP config (this server runs one instance per client) can set
    KIN_CLIENT so context tools drop nodes scoped to a different client. Unset
    means no scoping — the unchanged default.
    """
    from .agent_adapters import normalize_adapter
    raw = os.environ.get("KIN_CLIENT") or os.environ.get("KINDEX_CLIENT")
    return normalize_adapter(raw) if raw else None


def _mcp_project_path() -> str:
    """The project this server speaks for: KIN_PROJECT_PATH, then KIN_PROJECT,
    then the process directory. Tools derived it four ways (cwd, $PWD, the
    health scope's variable, an explicit argument)."""
    scoped = _request_scope.get()
    if scoped is not None:
        return str(scoped.repo)
    return (os.environ.get("KIN_PROJECT_PATH") or os.environ.get("KIN_PROJECT")
            or os.getcwd())


def _scope_results(results: list[dict], client: str | None) -> list[dict]:
    """Drop search hits scoped to a different client, mirroring prime's retrieval
    filter so context tools scope both search hits and operational nodes."""
    if not client:
        return results
    from .agent_adapters import adapter_scoped_out
    return [r for r in results if not adapter_scoped_out(r.get("tags"), client)]


def _json(obj: Any, **kw) -> str:
    """JSON serialize with date/path handling."""
    import datetime
    from pathlib import Path

    def default(o):
        if isinstance(o, (datetime.date, datetime.datetime)):
            return o.isoformat()
        if isinstance(o, Path):
            return str(o)
        if isinstance(o, set):
            return sorted(o)
        raise TypeError(f"Not JSON serializable: {type(o)}")

    return json.dumps(obj, default=default, **kw)


def operation_now() -> str:
    """One normalized UTC instant for a time-dependent MCP operation.

    The seam is intentionally monkeypatchable in-process and is not exposed as
    an MCP argument.
    """
    from datetime import datetime, timezone

    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="microseconds")
        .replace("+00:00", "Z")
    )


def _state_error(exc: ValueError) -> str:
    """Stable machine prefix for state-resilience adapter errors."""
    from .store import (
        CandidateNotFoundError,
        CandidateStateError,
        InvalidIntervalError,
        StaleReviewError,
        TitleCollisionError,
    )

    if isinstance(exc, CandidateNotFoundError):
        code = "candidate_not_found"
    elif isinstance(exc, CandidateStateError):
        code = "candidate_state"
    elif isinstance(exc, StaleReviewError):
        code = "stale_review"
    elif isinstance(exc, TitleCollisionError):
        code = "title_collision"
    elif isinstance(exc, InvalidIntervalError):
        code = "invalid_interval"
    else:
        code = "invalid_input"
    return f"Error: {code}: {exc}"


def _read_sources(selected, outer):
    """Name stores yielded by _selected_read_stores in stable display order."""
    return {name: source for name, source in
            (("project", selected), ("global", outer)) if source is not None}


def _read_rows(sources, fetch, limit: int) -> list[dict]:
    """Fairly bound graph-local ordered lists without deduplicating raw IDs."""
    from .retrieve import federate_graph_results

    rows = {name: fetch(name, store, limit) for name, store in sources.items()}
    return federate_graph_results(rows.get("project", []), rows.get("global", []),
                                  top_k=limit)


def _state(store, node: dict, graph: str, incoming_ref: str = "", *, admits=None,
           end_date: bool = True):
    """The node's state as ``(line, mark)``, its references usable on this
    server; ``admits`` is the filter the read puts on its results."""
    from .trust import state_of

    def show_id(node_id: str) -> str:
        return _display_ref(graph, node_id, incoming_ref=incoming_ref)

    state = state_of(store, node, admits=admits)
    return state.text(show_id), state.mark(show_id, end_date=end_date)


def _ended(stores: dict, query: str, results: list[dict], client: str | None, *,
           top_k: int = 10, tags: str = "") -> tuple[list[str], int]:
    """The matching notes that no longer hold in every graph that was read: a
    line for each of the first ones, and how many there are."""
    from .retrieve import admission, ended_lines, ended_matches

    lines, total = [], 0
    for graph, store in stores.items():
        shown = [row for row in results if row["_graph_source"] == graph]
        admits = admission(store, client, tags=tags.split(","))
        ended = ended_matches(store, query, shown, top_k=top_k, node_filter=admits)
        lines += ended_lines(store, ended, admits=admits,
                             show_id=lambda node_id, graph=graph: _display_ref(graph, node_id))
        total += len(ended)
    return lines, total


def _node_summary(node: dict, *, graph: str = "project", mark: str = "") -> str:
    """One-line summary of a node; ``mark`` says when it does not simply hold."""
    ntype = node.get("type", "concept")
    title = node.get("title", node.get("id", "?"))
    weight = node.get("weight", 0)
    display_id = _display_ref(graph, node["id"])
    return f"[{ntype}] {title} (w={weight:.2f}, id={display_id}){mark}"


def _node_detail(store, node: dict, *, graph: str = "project",
                 incoming_ref: str = "") -> str:
    """Multi-line detail view of a node with edges."""
    display_id = _display_ref(graph, node["id"], incoming_ref=incoming_ref)
    lines = [
        f"# {node.get('title', node['id'])}",
        f"Type: {node.get('type', 'concept')}  |  Weight: {node.get('weight', 0):.2f}  |  "
        f"Audience: {node.get('audience', 'private')}",
        f"ID: {display_id}",
        f"State: {_state(store, node, graph, incoming_ref)[0]}",
    ]
    if node.get("domains"):
        lines.append(f"Tags: {', '.join(node.get('tags') or node.get('domains') or [])}")
    if node.get("aka"):
        lines.append(f"AKA: {', '.join(node['aka'])}")
    if node.get("content"):
        lines.append(f"\n{node['content']}")

    edges = store.edges_from(node["id"], semantic_only=True)
    if edges:
        lines.append(f"\n## Connections ({len(edges)})")
        for e in edges[:20]:
            target_id = _display_ref(graph, e["to_id"], incoming_ref=incoming_ref)
            lines.append(f"  -> {e.get('to_title', e['to_id'])} "
                         f"(id={target_id}, {e['type']}, w={e['weight']:.2f})")

    prov_parts = []
    if node.get("prov_who"):
        prov_parts.append(f"who={node['prov_who']}")
    if node.get("prov_activity"):
        prov_parts.append(f"activity={node['prov_activity']}")
    if node.get("prov_source"):
        prov_parts.append(f"source={node['prov_source']}")
    if node.get("prov_why"):
        prov_parts.append(f"why={node['prov_why']}")
    if prov_parts:
        lines.append(f"\nProvenance: {', '.join(prov_parts)}")

    extra = node.get("extra")
    if extra and isinstance(extra, dict):
        if "source_refs" in extra:
            lines.append(f"\nSource references: {_json(extra['source_refs'])}")
        state = extra.get("current_state")
        if state:
            lines.append(f"\nCurrent state: {_json(state)}")

    return "\n".join(lines)


# ── Tools ─────────────────────────────────────────────────────────────


class _PracticalConfigError(ValueError):
    """Safe configuration refusal for the explicit practical-memory tools."""


def _practical_config():
    """Resolve host configuration without the writable singleton initializer."""
    scoped = _request_scope.get()
    if scoped is not None:
        return scoped.config
    if _config is not None:
        return _config
    from .config import launch_config
    try:
        return launch_config()
    except ValueError:
        raise _PracticalConfigError("Configuration is unavailable") from None


def _strict_practical_arguments(fn):
    """Retain JSON types and reject extra arguments for these two tools only."""
    from mcp.server.fastmcp.utilities.func_metadata import FuncMetadata
    from pydantic import ConfigDict

    tool = mcp._tool_manager.get_tool(fn.__name__)

    class StrictArguments(tool.fn_metadata.arg_model):
        model_config = ConfigDict(arbitrary_types_allowed=True, strict=True, extra="forbid")

    class StrictMetadata(FuncMetadata):
        def pre_parse_json(self, data):
            if type(data) is not dict:
                raise ValueError("Tool arguments must be a JSON object")
            return data

    previous = tool.fn_metadata
    tool.fn_metadata = StrictMetadata(
        arg_model=StrictArguments, output_schema=previous.output_schema,
        output_model=previous.output_model, wrap_output=previous.wrap_output)
    tool.parameters = StrictArguments.model_json_schema(by_alias=True)
    return fn


@_strict_practical_arguments
@mcp.tool()
def practical_memory(action: str, request_json: str) -> str:
    """Explicit experimental prepare/audit/organize/persist/index/ack operation.

    The strict JSON request follows practical-memory-contract-v1. No workflow
    is enabled by calling a read. Persist/index/ack are explicit local writes;
    a receipt does not prove model delivery or use. No provider is invoked.
    """
    from . import practical_memory as memory
    from .practical_memory_host import run_practical_memory
    try:
        request = memory._loads(request_json)
        result = run_practical_memory(_practical_config(), action, request)
        return memory._c(result).decode("utf-8")
    except memory.PracticalMemoryError as exc:
        return memory._c({"error": {"code": exc.code, "message": exc.message}}).decode("utf-8")
    except _PracticalConfigError:
        return memory._c({"error": {"code": "scope_mismatch", "message": "Practical memory scope is unavailable"}}).decode("utf-8")
    except (sqlite3.Error, OSError, RuntimeError):
        return memory._c({"error": {"code": "unavailable", "message": "Practical memory storage is unavailable"}}).decode("utf-8")


@_strict_practical_arguments
@mcp.tool()
def correction_references(operation: str, request_json: str,
                          metadata_encoding: str = "full", incoming_later: bool = False) -> str:
    """Explicit experimental reference/expand/correction_add/correction_retire/dream_import.

    Host config and current session select the scope; JSON supplies no grants.
    Packing and incoming navigation are opt-in. Correction and dream imports
    are explicit local writes, not verification, truth or source replacement.
    """
    from . import correction_references as references
    from .practical_memory_host import run_correction_references
    try:
        request = references._loads(request_json)
        result = run_correction_references(_practical_config(), operation, request,
            metadata_encoding=metadata_encoding, incoming_later=incoming_later, recorded_at=operation_now())
        return references._j(result).decode("utf-8")
    except references.ReferenceError as exc:
        return references._j({"error": {"code": exc.code, "message": "Correction reference operation is unavailable"}}).decode("utf-8")
    except (_PracticalConfigError, sqlite3.Error, OSError, RuntimeError):
        return references._j({"error": {"code": "unavailable", "message": "Correction reference storage or host context is unavailable"}}).decode("utf-8")


@_tool()
def kinbase_sync(repo: str, mode: str = "auto") -> str:
    """Refresh signed Kinbase evidence; raw verifies bytes, reduced retains governance snapshots.

    The source events are never modified. Reduced covers local event keys and
    invokes exact-key explain, never project (which may submit questions).
    The `kinbase` executable is the one on PATH: a tool caller does not name
    what runs. A reduced sync that would outlast KINBASE_SYNC_BUDGET_S is
    refused; the CLI has no such bound.
    """
    from .kinbase import sync_kinbase
    store, _ = _get_store()
    try:
        result = sync_kinbase(store, repo, mode=mode,
                              explain_budget_s=KINBASE_SYNC_BUDGET_S)
    except (ValueError, RuntimeError, OSError, sqlite3.Error) as exc:
        # The CLI twin reports these as errors; here they were raised as
        # untyped tool failures.
        return json.dumps({"ok": False, "error": {
            "code": "kinbase_sync_refused", "message": safe_error(exc)}}, indent=2)
    return json.dumps(result, indent=2)


@_tool()
def kinbase_status(repo: str) -> str:
    """Report a repository's Kinbase certification, trusted facts and Unknowns.

    USE THIS: before relying on company direction in a repository, to see
    whether Company was reachable at all. A withheld snapshot degrades the
    projection to repository evidence without failing, so a repository that
    lost Company and one that never had direction read alike until this is
    asked.

    Not purely a read: Kinbase closes apologies whose deadline has passed
    before it reports, which is a signed write it performs on every `status`.
    Nothing here records the asking, and what it writes is bounded by what is
    already overdue rather than by how often it is called. The `kinbase`
    executable is the one on PATH: a tool caller does not name what runs.

    Args:
        repo: Path to the certified repository to report on.
    """
    from .kinbase import read_status
    try:
        result = read_status(repo)
    except (ValueError, RuntimeError, OSError) as exc:
        return json.dumps({"ok": False, "error": {
            "code": "kinbase_status_refused", "message": safe_error(exc)}}, indent=2)
    # Kinbase refuses with a typed envelope on stdout and no `ok`. Passing that
    # through verbatim gave one tool two shapes: a caller reading `ok` saw a
    # refusal as success, and the health ledger recorded an unreachable Company
    # as a healthy call. Keep Kinbase's code and remedy, add the disposition.
    if isinstance(result, dict) and "ok" not in result and result.get("error") is not None:
        return json.dumps({"ok": False, **result}, indent=2)
    return json.dumps(result, indent=2)


@_tool()
def kinbase_explain(repo: str, logical_key: str, decision: str) -> str:
    """Explain why one Kinbase logical key currently reads as it does.

    USE THIS: when company direction and the repository disagree, to see the
    reducer steps, the rejected events, and the evidence that would change the
    answer. Read-only, exact-key, and it never submits a question; generating a
    whole task brief is `kinbase project`, a planner step, because that one
    writes.

    Args:
        repo: Path to the certified repository asking.
        logical_key: The exact key to explain, e.g. `symbol:class:Db`.
        decision: The decision the answer is being read for.
    """
    from .kinbase import read_explain
    try:
        result = read_explain(repo, logical_key, decision)
    except (ValueError, RuntimeError, OSError) as exc:
        return json.dumps({"ok": False, "error": {
            "code": "kinbase_explain_refused", "message": safe_error(exc)}}, indent=2)
    # Kinbase refuses with a typed envelope on stdout and no `ok`. Passing that
    # through verbatim gave one tool two shapes: a caller reading `ok` saw a
    # refusal as success, and the health ledger recorded an unreachable Company
    # as a healthy call. Keep Kinbase's code and remedy, add the disposition.
    if isinstance(result, dict) and "ok" not in result and result.get("error") is not None:
        return json.dumps({"ok": False, **result}, indent=2)
    return json.dumps(result, indent=2)


@_tool()
def kinbase_submit(repo: str, text: str, node_type: str = "concept") -> str:
    """Submit explicit text as AI-generated repository evidence to native Kinbase.

    This stages one observation through `kinbase ingest kindex`. It does not
    run separate bulk corpus admission, ratify authority, or submit a question
    to a human queue. Native ingestion may derive and admit facts; the native
    receipt reports that outcome. A question node is AI evidence, not a native
    `questions ask`.
    Text is limited to 16 KiB; recognized credentials are refused. Identical
    retries reuse the source artifact. A timeout may have submitted successfully
    and is reported as unknown, not as evidence of no change.
    """
    from .kinbase import submit_observation
    try:
        return json.dumps(submit_observation(repo, text, node_type), indent=2)
    except (ValueError, RuntimeError, OSError, sqlite3.Error) as exc:
        return json.dumps({"ok": False, "stage": "refused", "error": {
            "code": "kinbase_submit_refused", "message": safe_error(exc)}}, indent=2)


@_tool()
def recall_cues_build(node_ids: list[str] | None = None, limit: int = 100) -> str:
    """Explicitly build at most 1000 offline source cue sets; no providers.

    Retrieval remains disabled until recall_cues.enabled is configured.
    Source IDs select the active graph; this does not mutate source nodes.
    """
    from .recall_cues import build_cues

    store, _ = _get_store()
    try:
        return _json(build_cues(store, node_ids=node_ids, limit=limit), indent=2)
    except ValueError as exc:
        return f"Error: {safe_error(exc)}"


@_tool()
def recall_cues_status() -> str:
    """Count stored offline recall sets/cues; validity is checked on retrieval."""
    from .recall_cues import cue_status

    store, _ = _get_store()
    return _json(cue_status(store), indent=2)


@_tool()
def search(query: str, top_k: int = 10, tags: str = "",
           include_archived: bool = False,
           trusted_only: bool = False, graph: str = "auto") -> str:
    """Search the knowledge graph with hybrid FTS5 + graph traversal.

    USE THIS: before starting work on a topic, before adding nodes (to avoid
    duplicates), and whenever you need context about a concept.

    Each result shows only the first 150 characters of the node: `show` the
    relevant IDs before relying on them.

    Each graph supplies its native hybrid ranking. When both project and
    configured global graphs contribute, equal-weight RRF interleaves those
    lists by rank, without comparing their locally normalized scores. The
    merged rank score is not calibrated cross-graph relevance. Results carry
    qualified graph IDs for safe follow-on writes.

    Args:
        query: Search query text.
        top_k: Maximum results to return.
        tags: Comma-separated tags to filter results (nodes with any of them).
            Applied after ranking, so tagged nodes that rank too low are
            missed; to list a tag, use `list_nodes(tags=..., status="active")`.
        include_archived: Include archived nodes (fenced from default search).
        trusted_only: Admit only current, explicitly verified, non-contradicted
            knowledge. False preserves ordinary legacy-compatible recall.
        graph: auto (selected project plus configured outer), project (selected
            store only), or global (configured outer store only).
    """
    from .retrieve import federate_graph_results, hybrid_search

    fence_stats: dict = {}
    grounding: dict = {}
    top_k = _bounded(top_k)
    fetch_k = top_k * 3 if tags else top_k
    evaluation_time = operation_now() if trusted_only else None
    results = []
    home_results = []
    home_grounding: dict = {}
    client = _mcp_client()
    scope_args = {}
    if client:
        from .agent_adapters import adapter_scoped_out
        scope_args["node_filter"] = lambda node: not adapter_scoped_out(node.get("tags"), client)
    try:
        with _selected_read_stores(graph) as (selected, home):
            if selected is not None:
                results = hybrid_search(
                    selected, query, top_k=fetch_k,
                    include_archived=include_archived, fence_stats=fence_stats,
                    trusted_only=trusted_only, evaluation_time=evaluation_time,
                    grounding=grounding,
                    **scope_args,
                    **({"use_vectors": False} if _request_scope.get() is not None else {}))
            if home is not None:
                home_fence: dict = {}
                home_results = hybrid_search(
                    home, query, top_k=fetch_k,
                    include_archived=include_archived, fence_stats=home_fence,
                    trusted_only=trusted_only, evaluation_time=evaluation_time,
                    grounding=home_grounding, **scope_args)
                fence_stats["fenced_nodes"] = (fence_stats.get("fenced_nodes", [])
                                                 + home_fence.get("fenced_nodes", []))
                fence_stats["candidate_count"] = (fence_stats.get("candidate_count", 0)
                                                   + home_fence.get("candidate_count", 0))
                if trusted_only:
                    omissions = fence_stats.setdefault("trusted_omissions", {})
                    for reason, count in home_fence.get("trusted_omissions", {}).items():
                        omissions[reason] = omissions.get(reason, 0) + count

            # The tag filter applies identically to results and fenced candidates
            # so the fence note reflects the same filter set the results use.
            fenced_nodes = fence_stats.get("fenced_nodes", [])
            if tags:
                filter_tags = {t.strip().lower() for t in tags.split(",") if t.strip()}

                def _tag_match(r):
                    return bool(filter_tags
                                & {d.lower() for d in (r.get("domains") or r.get("tags") or [])})

                results = [r for r in results if _tag_match(r)]
                home_results = [r for r in home_results if _tag_match(r)]
                fenced_nodes = [r for r in fenced_nodes if _tag_match(r)]
            # Scoped like context, ask and prime: a node scoped to another client is
            # not this client's hit.
            results = _scope_results(results, _mcp_client())
            home_results = _scope_results(home_results, _mcp_client())
            results = federate_graph_results(results, home_results, top_k=top_k)
            # Whether each hit still holds, and the matches that no longer do,
            # are read while the graphs are open. Trusted-only recall admits
            # neither; its own note counts what it withheld.
            read = {name: store for name, store in
                    (("project", selected), ("global", home)) if store is not None}
            from .retrieve import admission, ended_section
            admits = {name: admission(store, client, tags=tags.split(","),
                                      trusted_at=evaluation_time if trusted_only else None)
                      for name, store in read.items()}
            marks = [_state(read[source := r["_graph_source"]], r, source, admits=admits[source])[1]
                     for r in results]
            ended_text = "" if trusted_only else ended_section(*_ended(
                read, query, results, client, top_k=top_k, tags=tags))
    except ValueError as exc:
        return f"Error: {exc}"

    # The fence note is derived in a single place both surfaces call (R3.1).
    from .retrieve import build_fence_note
    fence_note = build_fence_note(results, fenced_nodes, top_k,
                                  include_archived,
                                  candidate_count=fence_stats.get("candidate_count", 0))
    trust_note = ""
    if trusted_only:
        from .retrieve import build_trust_note
        trust_note = build_trust_note(fence_stats.get("trusted_omissions"))

    ground_notes = []
    for graph, evidence in (("project", grounding), ("global", home_grounding)):
        warning = evidence.get("embedding_warning")
        if warning:
            ground_notes.append(f"{graph}: {warning}" if home is not None else warning)
        if results and not any(result["_graph_source"] == graph for result in results):
            continue
        verdict = evidence.get("verdict")
        if verdict is not None:
            try:
                note = verdict.note()
            except Exception:
                note = ""
            if note:
                ground_notes.append(f"{graph}: {note}" if home is not None else note)

    if not results:
        notes = [note for note in (fence_note, trust_note, *ground_notes) if note]
        found = f"No current notes match '{query}'.\n\n{ended_text}" if ended_text else "No results found."
        return found + (f"\n{' '.join(notes)}" if notes else "")

    from .retrieve import _node_age_str, _staleness_caveat

    lines = []
    lines.extend(ground_notes)
    lines.append(f"Found {len(results)} results for '{query}':\n")
    for i, (r, mark) in enumerate(zip(results, marks), 1):
        merged = "_merge_rank_score" in r
        score = (r["_merge_rank_score"] if merged else
                 r.get("rrf_score", 0) or r.get("confidence", 0))
        score_label = "rank_score" if merged else "score"
        score_text = f"{score:.6f}" if merged else f"{score:.3f}"
        age = _node_age_str(r)
        caveat = _staleness_caveat(r)
        age_tag = f", {age}" if age else ""
        display_id = _display_ref(r["_graph_source"], r["id"])
        source = f", graph={r['_graph_source']}" if display_id != r["id"] else ""
        lines.append(f"{i}. [{r.get('type', 'concept')}] {r.get('title', r['id'])} "
                      f"({score_label}={score_text}, id={display_id}{age_tag}{source}){caveat}{mark}")
        content = (r.get("content") or "")[:150]
        if content:
            lines.append(f"   {content}")
        from .kinbase import evidence_note
        if note := evidence_note(r):
            lines.append(f"   {note}")
    if ended_text:
        lines.append(f"\n{ended_text}")
    if fence_note:
        lines.append(fence_note)
    if trust_note:
        lines.append(trust_note)
    if home is not None and home_results:
        lines.append("Use global-qualified IDs or graph='global' for writes derived from global results.")
    return "\n".join(lines)


@_tool()
def add(
    text: str,
    node_type: str = "concept",
    tags: str = "",
    domains: str = "",
    audience: str = "private",
    referent: str = "",
    referent_digest: str = "",
    referent_scope: str = "",
    asserted_at: str = "",
    true_of: str = "",
    graph: str = "",
    source_refs: str = "",
    expires: str = "",
) -> str:
    """Add a knowledge node to the graph. `search` first: when a matching node
    already exists, change it with `edit` or `supersede` instead of adding a duplicate.

    Choose the right node_type — it determines how the node behaves:
    - concept: facts, patterns, key files, domain terms (default, most common)
    - decision: "we chose X over Y because..." — architectural choices with rationale
    - question: open problems to investigate later — gets surfaced until answered
    - task: actionable work — prefer `task_add` instead (supports priority/due/linking)
    - skill: demonstrated ability with evidence
    - constraint: hard rule that MUST hold — set trigger/action in text (e.g. "never push to main without tests")
    - directive: soft behavioral guideline with scope (e.g. "use snake_case in Python modules")
    - watch: something needing periodic attention — flaky test, unstable API, known tech debt.
      Set owner and expiry in text. Gets surfaced in every session until resolved or expired.
    - checkpoint: pre-flight checklist item — verify before a specific event

    Args:
        text: The knowledge to capture (becomes title + content). Be specific.
        node_type: See types above. Default: concept.
        tags: Comma-separated tags for contextual surfacing (e.g. "kindex,python").
        domains: Alias for tags (deprecated, use tags instead).
        audience: Visibility scope (private, team, org, public). Default: private.
        referent: Path or URL the claim describes (R0 binding). File paths
            are hashed now — use an absolute path (the MCP server's cwd is
            not the project's) or supply referent_digest.
        referent_digest: Explicit content digest (required for url/repo
            scope; sha256 hex, or 7-64 hex commit for repo scope).
        referent_scope: file | url | repo (default: url for URLs, file
            otherwise).
        asserted_at: RFC3339 claim time (default: now when binding).
        true_of: RFC3339 instant the referent was observed in the digested
            state (default: asserted_at).
        graph: project (selected graph) or global (configured outer graph).
        source_refs: Comma-separated graph-qualified result IDs used as evidence.
            A global source routes this new node to the global graph.
        expires: Last day the note holds (YYYY-MM-DD). It stops surfacing after that.
    """
    from .store import _validate_expires
    try:
        if expires:
            _validate_expires(expires)
        store, config, graph = _derived_write_store(graph, source_refs)
        evidence_refs = _durable_source_refs(source_refs)
    except ValueError as exc:
        return f"Error: {exc}"
    from .extract import keyword_extract
    from .schema import ADDABLE_NODE_TYPES

    if node_type not in ADDABLE_NODE_TYPES:
        return (f"Error: node_type must be one of {', '.join(ADDABLE_NODE_TYPES)} "
                f"(tasks, sessions and projects have their own tools)")
    tag_list = [t.strip() for t in tags.split(",") if t.strip()] if tags else []
    domain_list = [d.strip() for d in domains.split(",") if d.strip()] if domains else []

    binding: dict = {}
    if referent:
        from pathlib import Path

        from .referent import ReferentError, hash_file, validate_referent

        scope = referent_scope or ("url" if "://" in referent else "file")
        digest = referent_digest
        if not digest:
            if scope != "file":
                return (f"Error: referent_digest is required for scope "
                        f"'{scope}'")
            try:
                digest = hash_file(Path(referent))
            except OSError as e:
                return (f"Error: cannot hash referent file '{referent}' "
                        f"({e}); pass an absolute path or referent_digest")
        key = "url" if scope == "url" else "path"
        ref = {key: referent, "content_digest": digest, "digest_scope": scope}
        try:
            validate_referent(ref)
        except ReferentError as e:
            return f"Error: {e}"
        binding["referent"] = ref
    if asserted_at:
        binding["asserted_at"] = asserted_at
    if true_of:
        binding["true_of"] = true_of

    # Create the node
    title = text[:60].strip()
    try:
        nid = store.add_node(
            title=title,
            content=text,
            node_type=node_type,
            domains=domain_list,
            tags=tag_list,
            audience=audience,
            prov_activity="mcp-add",
            prov_why=f"Derived from {source_refs}" if source_refs else "",
            extra={**({"source_refs": evidence_refs} if evidence_refs else {}),
                   **({"expires": expires} if expires else {})},
            **binding,
        )
    except ValueError as e:
        return f"Error: {e}"

    # Try auto-linking
    existing_titles = [n["title"] for n in store.all_nodes(limit=200)]
    extraction = keyword_extract(text, existing_titles=existing_titles)
    link_count = 0
    for conn in extraction.get("connections", []):
        target = store.get_node_by_title(conn.get("to_title", ""))
        if target and target["id"] != nid:
            store.add_edge(nid, target["id"], edge_type="relates_to", weight=0.4,
                           provenance="auto-linked via MCP")
            link_count += 1

    display_id = _display_ref(graph, nid)
    return f"Created node: {display_id} ({node_type})" + (
        f" with {link_count} auto-link(s)" if link_count else ""
    ) + (f", holds until {expires}" if expires else "")


@_tool()
def edit(node_id: str, title: str = "", content: str = "", append: str = "",
         add_tags: str = "", remove_tags: str = "", intent: str = "",
         expires: str = "", force: bool = False) -> str:
    """Edit a node in place (policy-aware). Accepts a node ID or exact title.

    Edit classes by node type:
    - editable (concept, document, artifact, skill, person, project, question):
      every field below is allowed
    - additive (decision, constraint, directive, checkpoint, watch): history
      matters — only append and expires; use `supersede` to replace
    - managed (task, session, coordination): refused — use the dedicated
      task/session/coordination tools

    Args:
        node_id: Node ID or exact title.
        title: Replace the title.
        content: Replace the content.
        append: Append a dated addendum block to the content.
        add_tags: Comma-separated tags to add.
        remove_tags: Comma-separated tags to remove.
        intent: Replace the intent.
        expires: Set an expiry date (YYYY-MM-DD) — expired nodes stop surfacing
            and are archived by the daemon.
        force: Override a foreign advisory lock.
    """
    try:
        store, config, raw_id, graph = _routed_ref(node_id, write=True)
    except ValueError as exc:
        return f"Error: {exc}"
    from .store import EditPolicyError, LockHeldError

    node, error = _node_for_write(store, raw_id)
    if error:
        return error
    if not node:
        return f"Node not found: {node_id}"

    fields = {
        "title": title or None,
        "content": content or None,
        "append": append or None,
        "add_tags": [t.strip() for t in add_tags.split(",") if t.strip()] or None,
        "remove_tags": [t.strip() for t in remove_tags.split(",") if t.strip()] or None,
        "intent": intent or None,
        "expires": expires or None,
    }
    provided = {k: v for k, v in fields.items() if v is not None}
    if not provided:
        return ("Error: edit requires at least one field (title, content, "
                "append, add_tags, remove_tags, intent, expires).")

    try:
        updated = store.edit_node(
            node["id"],
            actor=_default_agent(),
            force=force,
            policy_overrides=config.edit_policy or None,
            **provided,
        )
    except (EditPolicyError, LockHeldError, ValueError) as e:
        return f"Error: {e}"

    updated_ref = _display_ref(graph, updated["id"], incoming_ref=node_id)
    return (f"Edited {updated.get('title', '')} ({updated_ref}) — "
            f"fields: {', '.join(sorted(provided))}")


@_tool()
def supersede(node_id: str, new_text: str, expires: str = "", reason: str = "") -> str:
    """Replace a node with a fresh one, preserving history. Accepts ID or title.

    Creates a new node (same type/tags/audience/intent), links it with a
    `supersedes` edge, marks the old node status='superseded', and migrates
    its retrieval pheromone. Use this instead of `edit` for additive types
    (decision, constraint, directive, checkpoint, watch) when the content
    must change rather than grow.

    Args:
        node_id: Node ID or exact title of the node to replace.
        new_text: Full replacement text (becomes title + content).
        expires: Optional expiry date for the new node (YYYY-MM-DD).
        reason: Why the node is being replaced (kept as provenance).
    """
    try:
        store, config, raw_id, graph = _routed_ref(node_id, write=True)
    except ValueError as exc:
        return f"Error: {exc}"
    from .store import LockHeldError

    node, error = _node_for_write(store, raw_id)
    if error:
        return error
    if not node:
        return f"Node not found: {node_id}"

    try:
        new = store.supersede_node(
            node["id"], new_text,
            actor=_default_agent(),
            expires=expires or None,
            reason=reason or None,
            policy_overrides=config.edit_policy or None,
        )
    except (LockHeldError, ValueError) as e:
        return f"Error: {e}"

    old_ref = _display_ref(graph, node["id"], incoming_ref=node_id)
    new_ref = _display_ref(graph, new["id"], incoming_ref=node_id)
    return f"Superseded {node['title']} ({old_ref}) -> new node {new_ref}"


def _context_hits(stores, topic: str, top_k: int, client: str | None,
                  *, trusted_only: bool, evaluation_time: str, exclude_types=()):
    """Retrieve each graph independently before rank federation and rendering.

    Notes of exclude_types are never results. An imported fact keeps its open
    Unknowns (question nodes) even when questions are excluded.
    """
    from .retrieve import federate_graph_results, hybrid_search
    from .store import node_expired, node_retired
    from .trust import in_force

    hits = {}
    warnings = {}
    scope_args = {}
    excluded = frozenset(exclude_types)
    if client or excluded:
        from .agent_adapters import adapter_scoped_out
        scope_args["node_filter"] = lambda node: (
            node.get("type") not in excluded
            and not (client and adapter_scoped_out(node.get("tags"), client)))
    for graph, store in stores.items():
        fence, grounding = {}, {}
        if topic:
            rows = hybrid_search(
                store, topic, top_k=top_k, trusted_only=trusted_only,
                evaluation_time=evaluation_time, fence_stats=fence,
                grounding=grounding,
                **scope_args,
                **({"use_vectors": False} if _request_scope.get() is not None else {}),
            )
        else:
            if not trusted_only:
                rows = store.recent_nodes(
                    n=top_k, keep=lambda node: (not node_retired(node) and in_force(node)
                                                and node.get("type") not in excluded))
            else:
                from .trust import filter_trusted_nodes
                recent = store.recent_nodes(n=top_k)
                expired = [r for r in recent if node_expired(r, today=evaluation_time[:10])]
                inactive = [r for r in recent if r not in expired and node_retired(r)]
                rows = [r for r in recent if r not in expired and r not in inactive]
                rows, omissions = filter_trusted_nodes(store, rows, at=evaluation_time)
                omissions["invalidated"] = omissions.get("invalidated", 0) + len(expired)
                omissions["inactive"] = omissions.get("inactive", 0) + len(inactive)
                fence["trusted_omissions"] = omissions
        hits[graph] = _scope_results(rows, client)
        if "question" in excluded:
            from .kinbase import attach_unknowns
            for row in hits[graph]:
                attach_unknowns(store, row, node_filter=lambda node: not (
                    client and adapter_scoped_out(node.get("tags"), client)))
        warnings[graph] = (grounding, fence.get("trusted_omissions"))
    merged = federate_graph_results(hits.get("project", []), hits.get("global", []),
                                    top_k=top_k)
    return merged, warnings


def _embedding_warning_notes(warnings) -> list[str]:
    """Keep semantic omissions visible even when their graph contributes no hits."""
    return [f"{graph.title()} graph: {grounding['embedding_warning']}"
            for graph, (grounding, _) in warnings.items()
            if grounding.get("embedding_warning")]


def _render_context_sources(stores, results, warnings, *, topic: str, level: str,
                            client: str | None, evaluation_time: str,
                            trusted_only: bool = False, max_tokens: int = 0) -> str:
    """Render graph-local sections; split one total budget across contributors."""
    from .retrieve import (TIER_BUDGETS, _estimate_tokens, build_trust_note,
                           format_context_block)

    by_graph = {graph: [] for graph in stores}
    for row in results:
        by_graph[row["_graph_source"]].append(row)
    contributing = [graph for graph in stores if by_graph[graph]]
    if not contributing:
        return "\n".join(_embedding_warning_notes(warnings))
    aware = _graph_aware_session()
    total_budget = max_tokens if max_tokens > 0 else TIER_BUDGETS.get(level, 1500)
    headings = len(contributing) > 1 or aware or "global" in contributing
    denied = _embedding_warning_notes(warnings)
    if trusted_only:
        for graph in stores:
            if graph not in contributing:
                omissions = warnings[graph][1] or {}
                if any(omissions.values()):
                    denied.append(f"{graph.title()} graph: {build_trust_note(omissions)}")
    preamble = "\n".join(denied)
    if preamble:
        preamble += "\n\n"
    heading_cost = (_estimate_tokens(preamble)
                    + _estimate_tokens("\n\n".join(
                        f"## {graph.title()} graph\n\n" if headings else ""
                        for graph in contributing)))
    per_budget = max(1, (total_budget - heading_cost) // len(contributing))
    sections = []
    for graph in contributing:
        grounding, omissions = warnings[graph]
        kwargs = ({"max_tokens_approx": per_budget}
                  if len(contributing) > 1 or max_tokens > 0 else {})
        if max_tokens <= 0:
            kwargs["level"] = level
        formatter = ((lambda node_id, source=graph: _display_ref(source, node_id))
                     if aware or graph == "global" else None)
        block = format_context_block(
            stores[graph], by_graph[graph], query=topic, adapter=client,
            trusted_only=trusted_only, evaluation_time=evaluation_time,
            grounding=grounding, reference_formatter=formatter,
            trust_omissions=omissions if trusted_only else None, **kwargs,
        )
        sections.append((f"## {graph.title()} graph\n\n" if headings else "") + block)
    return preamble + "\n\n".join(sections)


# `context(level="evidence")` without max_tokens; `ask` uses `kin ask`'s budgets.
MCP_EVIDENCE_TOKENS = 4000
_COMPLETENESS = re.compile(r"\b(how many|how much|how often|list|all|every|each|total|count|order|"
                           r"sequence|first|last|summar\w*)\b", re.I)


def _render_evidence_sources(stores, results, warnings, *, budget: int, client: str | None,
                             evaluation_time: str, trusted_only: bool = False,
                             question: str = "") -> tuple[str, int]:
    """Graph-local sections in `kin ask`'s form: each graph's standing directives,
    then its matching nodes in full, dated and oldest first, each named by its
    title and the ref show and edit accept. One total budget is split across
    the graphs that contribute. Returns the text and how many nodes did not fit."""
    from .answer import assemble, question_profiles, standing_directives
    from .retrieve import (GRAPH_DATA_NOTE, _estimate_tokens, _trusted_context_nodes, admission,
                           build_trust_note, graph_text)

    by_graph = {graph: [] for graph in stores}
    for row in results:
        if (row.get("extra") or {}).get("kind") != "entity-profile":
            by_graph[row["_graph_source"]].append(row)
    contributing = [graph for graph in stores if by_graph[graph]]
    if not contributing:
        return "\n".join(_embedding_warning_notes(warnings)), 0
    aware = _graph_aware_session()
    headings = len(contributing) > 1 or aware or "global" in contributing
    denied = _embedding_warning_notes(warnings)
    if trusted_only:
        for graph in stores:
            omissions = warnings[graph][1] or {}
            if graph not in contributing and any(omissions.values()):
                denied.append(f"{graph.title()} graph: {build_trust_note(omissions)}")
    preamble = "\n".join(denied) + ("\n\n" if denied else "")
    per_budget = max(1, (budget - _estimate_tokens(preamble)) // len(contributing))
    sections, omitted = [], 0
    for graph in contributing:
        grounding, omissions = warnings[graph]
        verdict = (grounding or {}).get("verdict")
        try:
            note = verdict.note() if verdict is not None else ""
        except Exception:
            note = ""
        prefix = (f"## {graph.title()} graph\n\n" if headings else "") + (f"{note}\n\n" if note else "")
        if trusted_only and omissions is not None:
            prefix += build_trust_note(omissions) + "\n\n"
        prefix += GRAPH_DATA_NOTE + "\n\n"

        admits = admission(stores[graph], client, trusted_at=evaluation_time if trusted_only else None)

        def label(node, graph=graph, admits=admits):
            ref = _display_ref(graph, node["id"]) if aware or graph == "global" else node["id"]
            title = graph_text(node.get("title") or node["id"], 120, single_line=True)
            mark = graph_text(_state(stores[graph], node, graph, admits=admits)[1], single_line=True)
            return f"{title} [{graph_text(ref, single_line=True)}]{mark and f' {mark}'}"

        # Directives obey the same client scope and trust admission as hits.
        directives = _trusted_context_nodes(
            stores[graph], _scope_results(standing_directives(
                stores[graph], digest=_get_config().ask.digest_directives), client),
            trusted_only=trusted_only, evaluation_time=evaluation_time)
        for node in directives:
            node["state_note"] = graph_text(_state(stores[graph], node, graph, admits=admits)[1], single_line=True)
        profiles = (question_profiles(stores[graph], question)
                    if question and not trusted_only and _get_config().ask.profiles else None)
        # The requested total is honoured: what the framing leaves is the evidence budget.
        room = per_budget - _estimate_tokens(prefix)
        if room <= 0:
            omitted += len(by_graph[graph])
            sections.append(prefix.rstrip())
            continue
        assembly = assemble(by_graph[graph], directives, room, label=label, profiles=profiles)
        omitted += assembly.omitted
        sections.append(prefix + assembly.text)
    return preamble + "\n\n".join(sections), omitted


@_tool()
def context(
    topic: str = "",
    level: str = "abridged",
    max_tokens: int = 0,
    trusted_only: bool = False,
    graph: str = "auto",
) -> str:
    """Get a formatted context block for injection into conversation.

    Args:
        topic: Topic to search for (auto-detects from cwd if empty).
        level: Context tier (full, abridged, summarized, executive, index), or
            evidence: the matching nodes in full, dated and oldest first, with
            the standing directives (what `ask` returns; default 4,000 tokens).
        max_tokens: Token budget (overrides level with auto-selection if set;
            with level=evidence, the evidence budget). Matches that no longer
            hold take only what the current ones leave; "[N ended]" always shows.
        trusted_only: Admit only current, explicitly verified,
            non-contradicted knowledge. False preserves ordinary recall.
        graph: Read scope: auto, project, or global.
    """
    from .retrieve import TIER_BUDGETS, build_trust_note, with_ended
    try:
        with _selected_read_stores(graph) as (selected, outer):
            stores = {name: source for name, source in
                      (("project", selected), ("global", outer)) if source is not None}
            now = operation_now()
            client = _mcp_client()
            evidence = level == "evidence"
            results, warnings = _context_hits(
                stores, topic, _get_config().ask.top_k if evidence else 15, client,
                trusted_only=trusted_only, evaluation_time=now)
            budget = max_tokens if max_tokens > 0 else (
                MCP_EVIDENCE_TOKENS if evidence else TIER_BUDGETS.get(level, 1500))
            lines, ended = _ended(stores, topic, results, client) if (
                topic and not trusted_only) else ([], 0)
            if not results:
                notes = _embedding_warning_notes(warnings)
                if trusted_only:
                    notes.extend(f"{name}: {build_trust_note(warnings[name][1])}"
                                 for name in stores)
                found = (with_ended("No current notes match.", lines, ended, budget).rstrip()
                         if ended else "No relevant knowledge found.")
                return found + ("\n" + "\n".join(notes) if notes else "")
            if evidence:
                text, _ = _render_evidence_sources(
                    stores, results, warnings, budget=budget,
                    client=client, evaluation_time=now, trusted_only=trusted_only)
            else:
                text = _render_context_sources(
                    stores, results, warnings, topic=topic, level=level,
                    client=client, evaluation_time=now, trusted_only=trusted_only,
                    max_tokens=max_tokens)
            return with_ended(text, lines, ended, budget)
    except ValueError as exc:
        return f"Error: {exc}"


@_tool()
def candidate_create(
    title: str,
    content: str,
    source_digest: str,
    node_type: str = "concept",
    domains: list[str] | None = None,
    connections: list[dict] | None = None,
    ttl_days: int | None = None,
) -> Any:
    """Stage one bounded automatic capture for review without promoting knowledge.

    Args:
        title: Candidate title (at most 500 characters).
        content: Candidate content (at most 4,000 characters).
        source_digest: SHA-256 digest of the source material.
        node_type: Allowed Kindex node type; defaults to concept.
        domains: Optional domain labels.
        connections: Optional proposed edges.
        ttl_days: Optional positive candidate lifetime in days.
    """
    store, _ = _get_store()
    try:
        candidate_id = store.add_capture_candidate(
            title=title,
            content=content,
            source_digest=source_digest,
            node_type=node_type,
            domains=domains,
            connections=connections,
            ttl_days=ttl_days,
            now=operation_now(),
        )
        candidate = store.get_capture_candidate(candidate_id)
        assert candidate is not None
        return {
            key: candidate[key]
            for key in ("id", "status", "created_at", "expires_at", "payload_digest")
        }
    except ValueError as exc:
        return _state_error(exc)


@_tool()
def candidate_list(status: str = "", limit: int = 20) -> Any:
    """List quarantined automatic-capture receipts without payload fields.

    Args:
        status: Optional pending/conflicted/accepted/rejected/expired filter.
        limit: Maximum receipts to return.
    """
    store, _ = _get_store()
    try:
        return store.list_capture_candidates(status=status, limit=limit)
    except ValueError as exc:
        return _state_error(exc)


@_tool()
def candidate_show(candidate_id: str) -> Any:
    """Show the exact untrusted candidate payload plus its freshness token.

    Read this before `candidate_accept`, which needs the returned
    `review_token`. The token proves snapshot freshness only: it goes stale
    when the candidate or the graph state it was checked against changes. It is
    not caller authentication, authorization, or proof of reviewer identity.

    Args:
        candidate_id: Exact capture-candidate ID (from `candidate_list`).
    """
    store, _ = _get_store()
    candidate = store.get_capture_candidate(candidate_id)
    if candidate is None:
        from .store import CandidateNotFoundError
        return _state_error(CandidateNotFoundError(f"Candidate not found: {candidate_id}"))
    candidate["review_token"] = store.candidate_review_token(candidate_id)
    return candidate


@_tool()
def candidate_accept(
    candidate_id: str,
    review_token: str,
    reviewed_by: str,
    prov_method: str,
    valid_at: str = "",
    invalid_at: str = "",
) -> Any:
    """Accept a fresh candidate with asserted reviewer and verification method.

    Promotes the candidate to a durable node. Refused when the token is stale,
    the candidate is expired or already accepted/rejected, its payload carries
    credentials, a durable node already has its title, or a proposed
    `contradicts` edge conflicts with verified knowledge. Use this only after
    reviewing the payload from `candidate_show`.

    Args:
        candidate_id: Exact capture-candidate ID.
        review_token: The `review_token` from a current `candidate_show`.
        reviewed_by: Asserted reviewer identifier (audit text, not
            authenticated; at most 128 characters).
        prov_method: How the content was verified, as short audit text
            (at most 128 characters).
        valid_at: Optional RFC 3339 start of the half-open valid interval.
        invalid_at: Optional RFC 3339 exclusive end; must be later than
            valid_at.
    """
    store, _ = _get_store()
    operation_instant = operation_now()
    try:
        return store.accept_capture_candidate(
            candidate_id,
            review_token=review_token,
            reviewed_by=reviewed_by,
            prov_method=prov_method,
            valid_at=valid_at or None,
            invalid_at=invalid_at or None,
            now=operation_instant,
        )
    except ValueError as exc:
        return _state_error(exc)


@_tool()
def candidate_reject(
    candidate_id: str,
    reviewed_by: str,
    disposition_code: str,
) -> Any:
    """Reject and minimize a live capture candidate.

    Args:
        candidate_id: Exact capture-candidate ID.
        reviewed_by: Asserted reviewer identifier.
        disposition_code: Bounded machine disposition code.
    """
    store, _ = _get_store()
    operation_instant = operation_now()
    try:
        return store.reject_capture_candidate(
            candidate_id,
            reviewed_by=reviewed_by,
            disposition_code=disposition_code,
            now=operation_instant,
        )
    except ValueError as exc:
        return _state_error(exc)


@_tool()
def candidate_prune() -> Any:
    """Expire due pending/conflicted candidates; never promotes knowledge."""
    store, _ = _get_store()
    operation_instant = operation_now()
    try:
        return {"pruned": store.prune_capture_candidates(now=operation_instant)}
    except ValueError as exc:
        return _state_error(exc)


@_tool()
def candidate_erase(candidate_id: str) -> Any:
    """Erase a candidate or minimized review receipt by exact ID.

    Deletes the row outright, whatever its status; the activity log keeps only
    the ID and prior status. A promoted node is not affected. Returns
    `erased: false` when no such ID exists.

    Args:
        candidate_id: Exact capture-candidate ID.
    """
    store, _ = _get_store()
    return {"id": candidate_id, "erased": store.erase_capture_candidate(candidate_id)}


@_tool()
def verify(
    node_id: str,
    verified_by: str,
    prov_method: str,
    verified_at: str = "",
    valid_at: str = "",
    invalid_at: str = "",
) -> Any:
    """Assert node verification and an optional half-open valid interval.

    Verified, current, non-contradicted nodes are what `trusted_only=True`
    search and context admit. Reviewer identity is asserted audit text within
    the local trust boundary; this tool does not authenticate it.

    Args:
        node_id: Node ID, graph-qualified reference, or exact title.
        verified_by: Asserted verifier identifier (at most 128 characters).
        prov_method: How the node was verified, as short audit text
            (at most 128 characters).
        verified_at: Optional RFC 3339 verification time (default: now).
        valid_at: Optional RFC 3339 start of the half-open valid interval.
        invalid_at: Optional RFC 3339 exclusive end; must be later than
            valid_at.
    """
    try:
        store, _, raw_id, graph = _routed_ref(node_id, write=True)
    except ValueError as exc:
        return f"Error: {exc}"
    operation_instant = operation_now()
    node, error = _node_for_write(store, raw_id)
    if error:
        return error
    if node is None:
        return "Error: invalid_input: Node not found: " + node_id
    try:
        result = store.verify_node(
            node["id"],
            verified_by=verified_by,
            prov_method=prov_method,
            verified_at=verified_at or operation_instant,
            valid_at=valid_at or None,
            invalid_at=invalid_at or None,
        )
        result = {**result, "id": _display_ref(graph, node["id"], incoming_ref=node_id)}
        if graph == "global":
            result["graph"] = graph
        return result
    except ValueError as exc:
        return _state_error(exc)


@_tool()
def invalidate(
    node_id: str,
    invalidated_by: str,
    disposition_code: str,
    invalid_at: str = "",
    force: bool = False,
) -> Any:
    """Set a node's exclusive valid-time end without deleting it.

    A foreign advisory lock on the node refuses the change unless force=True.
    The activity log names this server's agent identity as the actor; the
    caller's `invalidated_by` is kept beside it as an assertion.

    Args:
        node_id: Durable node ID or exact title.
        invalidated_by: Asserted invalidating actor.
        disposition_code: Why it no longer holds, in a few words or a code.
            Every later read of the node shows it.
        invalid_at: Optional timezone-aware RFC 3339 exclusive end time.
        force: Override a foreign advisory lock.
    """
    from .store import LockHeldError

    try:
        store, _, raw_id, graph = _routed_ref(node_id, write=True)
    except ValueError as exc:
        return f"Error: {exc}"
    operation_instant = operation_now()
    node, error = _node_for_write(store, raw_id)
    if error:
        return error
    if node is None:
        return "Error: invalid_input: Node not found: " + node_id
    actor = _default_agent()
    try:
        store._check_lock(node, actor, force)
    except LockHeldError as exc:
        return f"Error: {exc}"
    try:
        result = store.invalidate_node(
            node["id"],
            invalidated_by=actor,
            asserted_by=invalidated_by,
            disposition_code=disposition_code,
            invalid_at=invalid_at or operation_instant,
        )
        result = {**result, "id": _display_ref(graph, node["id"], incoming_ref=node_id)}
        if graph == "global":
            result["graph"] = graph
        return result
    except ValueError as exc:
        return _state_error(exc)


@_tool()
def show(node_id: str, resolve_sources: bool = False) -> str:
    """Show full details of a node including edges and provenance.

    Args:
        node_id: Node ID or title to look up.
        resolve_sources: Inspect durable evidence with read-only SQLite opens.
            Saved references never authorize writes or bypass session scopes.
    """
    try:
        store, _, raw_id, graph = _routed_ref(node_id)
    except ValueError as exc:
        return f"Error: {exc}"
    try:
        node = store.get_node(raw_id) or store.get_node_by_title(raw_id)
        detail = _node_detail(store, node, graph=graph,
                              incoming_ref=node_id) if node else None
    finally:
        if graph == "global":
            store.close()
    if not node:
        return f"Node not found: {node_id}"
    if resolve_sources:
        sources = (node.get("extra") or {}).get("source_refs")
        resolution = (_resolve_source_refs(sources) if sources is not None else
                      [{"status": "unresolved", "reason": "no_durable_source_refs"}])
        detail += f"\nSource resolution: {_json(resolution)}"
    display_id = _display_ref(graph, node["id"], incoming_ref=node_id)
    return (f"[graph: {graph}, id: {display_id}]\n{detail}"
            if display_id != node["id"] else detail)


@_tool()
def link(
    node_a: str,
    node_b: str,
    relationship: str = "relates_to",
    weight: float = 0.5,
    reason: str = "",
) -> str:
    """Create an edge between two nodes. Links are the graph's primary value.

    Choose the right relationship type:
    - relates_to: general connection (default)
    - depends_on: A requires B to function
    - implements: A is a concrete realization of B
    - contradicts: A and B are in tension
    - blocks: A prevents progress on B
    - answers: A resolves question B
    - supersedes: A replaces B
    - context_of: A provides background for B
    - spawned_from: A was derived from B
    - exemplifies: A is an example of B

    Args:
        node_a: Source node ID or title.
        node_b: Target node ID or title.
        relationship: Edge type (see above). Default: relates_to.
        weight: Edge strength 0.0-1.0. Use 0.7+ for strong connections, 0.3-0.5 for weak ones.
        reason: Why this connection exists (stored as provenance — always provide this).
    """
    try:
        store, _, raw_a, graph_a = _routed_ref(node_a, write=True)
        other, _, raw_b, graph_b = _routed_ref(node_b, write=True)
    except ValueError as exc:
        return f"Error: {exc}"
    if graph_a != graph_b:
        return "Error: cross-graph links are not supported; both nodes must belong to one graph"
    a, error_a = _node_for_write(store, raw_a)
    b, error_b = _node_for_write(other, raw_b)
    if error_a or error_b:
        return error_a or error_b
    if not a:
        return f"Source node not found: {node_a}"
    if not b:
        return f"Target node not found: {node_b}"

    store.add_edge(a["id"], b["id"], edge_type=relationship, weight=weight,
                   provenance=reason or "linked via MCP")
    return f"Linked: {a['title']} -> {b['title']} ({relationship}, w={weight})"


@_tool()
def list_nodes(
    node_type: str = "",
    status: str = "",
    audience: str = "",
    tags: str = "",
    limit: int = 100,
    graph: str = "auto",
) -> str:
    """List nodes in the knowledge graph with optional filters.

    Args:
        node_type: Filter by type (concept, decision, skill, person, project, etc.).
        status: Filter by status (active, archived, superseded, deprecated).
            Empty returns every status, without marking which is which.
            "active" can still include nodes past their expiry date.
        audience: Filter by audience (private, team, org, public).
        tags: Filter by tags (comma-separated, AND logic — node must have all).
        limit: Maximum number of nodes to return, up to 200. A full page may
            mean there are more; narrow it with another filter.
        graph: auto (both allowed stores), project, or global.
    """
    from .retrieve import admission

    tag_list = [t.strip() for t in tags.split(",") if t.strip()] if tags else None
    try:
        with _selected_read_stores(graph) as (selected, outer):
            sources = _read_sources(selected, outer)
            nodes = _read_rows(sources, lambda _, store, n: store.all_nodes(
                node_type=node_type or None, status=status or None,
                audience=audience or None, tags=tag_list, limit=n), _bounded(limit))
            admits = {source: admission(store, tags=tag_list or (), every_tag=True)
                      for source, store in sources.items()}
            lines = [_node_summary(n, graph=(source := n["_graph_source"]), mark=_state(
                sources[source], n, source, admits=admits[source])[1]) for n in nodes]
    except ValueError as exc:
        return f"Error: {exc}"
    if not lines:
        return "No nodes found matching filters."

    return "\n".join([f"{len(lines)} node(s):\n", *lines])


def _status_one(store, source: str) -> str:
    """Get knowledge graph health and statistics.

    Returns node/edge counts, type distribution, orphan count,
    and active operational nodes (constraints, watches, directives).
    """
    stats = store.stats()
    op = store.operational_summary()
    from .store import SCHEMA_RECOVERY_PATH_META, SCHEMA_RECOVERY_REASON_META
    recovery_path = store.get_meta(SCHEMA_RECOVERY_PATH_META)
    recovery_reason = store.get_meta(SCHEMA_RECOVERY_REASON_META)
    from .archive import ARCHIVE_DUPLICATE_COUNT_META
    try:
        archive_duplicate_count = int(
            store.get_meta(ARCHIVE_DUPLICATE_COUNT_META) or 0
        )
    except (TypeError, ValueError):
        archive_duplicate_count = 0
    from .archive import archive_failures
    archive_failed_count, archive_failed = archive_failures(store)

    # The version check runs when the store opens; a database another
    # process migrated since then is only visible here.
    from .schema import SCHEMA_VERSION
    stored_version = store.get_meta("schema_version")
    lines = [
        "# Kindex Status\n",
        f"Nodes: {stats['semantic_nodes']} semantic",
        f"Edges: {stats['edges']} semantic",
        f"Orphans: {stats['orphans']} semantic",
        f"Metrics schema: {stats['metrics_schema']}",
    ]
    if stored_version and stored_version != str(SCHEMA_VERSION):
        lines.append(
            f"Schema drift: the database is v{stored_version}; this server "
            f"expects v{SCHEMA_VERSION}. Restart kin-mcp.")
    if recovery_path:
        display_path = "".join(
            char if char.isprintable() else "?" for char in recovery_path
        )[:1000]
        lines.append(
            f"Schema recovery: {display_path} "
            f"({recovery_reason or 'schema migration'})"
        )
    if archive_duplicate_count:
        lines.append(
            "Archive warning: "
            f"{archive_duplicate_count} duplicate ID(s) need review"
        )
    if archive_failed_count:
        sample = ", ".join(_display_ref(source, failure.id)
                           for failure in archive_failed[:5])
        lines.append(
            "Archive warning: "
            f"{archive_failed_count} node(s) could not be archived last cycle ({sample})"
        )
    stored_nodes = stats["stored_nodes"]
    stored_edges = stats["stored_edges"]
    excluded_nodes = stored_nodes - stats["semantic_nodes"]
    excluded_edges = stored_edges - stats["edges"]
    if excluded_nodes or excluded_edges:
        lines.extend([
            f"Stored nodes: {stored_nodes} ({excluded_nodes} lifecycle)",
            f"Stored edges: {stored_edges} ({excluded_edges} excluded)",
            f"  Domain-derived: {stats.get('ignored_domain_edges', 0)}",
            f"  Session-linked: {stats.get('ignored_session_edges', 0)}",
        ])
        if stats.get("ignored_other_edges", 0):
            lines.append(f"  Unresolved: {stats['ignored_other_edges']}")

    type_counts = stats.get("types", {})
    if type_counts:
        lines.append("\n## Node Types")
        for t, c in sorted(type_counts.items(), key=lambda x: -x[1]):
            lines.append(f"  {t}: {c}")

    constraints = op.get("constraints", [])
    if constraints:
        lines.append(f"\n## Active Constraints ({len(constraints)})")
        for c in constraints[:10]:
            lines.append(f"  - {c.get('title', c['id'])} "
                         f"(id={_display_ref(source, c['id'])})"
                         if _display_ref(source, c["id"]) != c["id"]
                         else f"  - {c.get('title', c['id'])}")

    watches = op.get("watches", [])
    if watches:
        lines.append(f"\n## Active Watches ({len(watches)})")
        for w in watches[:10]:
            lines.append(f"  - {w.get('title', w['id'])} "
                         f"(id={_display_ref(source, w['id'])})"
                         if _display_ref(source, w["id"]) != w["id"]
                         else f"  - {w.get('title', w['id'])}")

    return "\n".join(lines)


@_tool()
def status(graph: str = "auto") -> str:
    """Get per-graph health and statistics for the selected read scope."""
    try:
        with _selected_read_stores(graph) as (selected, outer):
            sources = _read_sources(selected, outer)
            if len(sources) == 1 and "project" in sources:
                return _status_one(selected, "project")
            return "\n\n".join(
                f"## {source.title()} graph\n\n{_status_one(store, source)}"
                for source, store in sources.items())
    except ValueError as exc:
        return f"Error: {exc}"


@_tool()
def ask(question: str, graph: str = "auto", answer: bool = False, max_tokens: int = 0) -> str:
    """Ask a question of the knowledge graph.

    Returns the evidence `kin ask` answers from: the matching nodes in full,
    dated and oldest first, with today's date and the standing directives, in
    graph-local sections whose refs show and edit accept, within about 4,000
    tokens (8,000 for counts, lists and summaries). Counting, listing and
    ordering questions search deeper and say when the evidence may be incomplete. With answer=True and an LLM configured, it also drafts the
    answer the way `kin ask` does (planned searches, answering rules), within
    the LLM budget; otherwise it makes no model call.

    Args:
        question: Natural language question.
        graph: Read scope: auto, project, or global.
        answer: Also draft an answer with the configured LLM (spends budget).
        max_tokens: Token budget for the evidence (default: about 4,000 tokens,
            8,000 for counts, lists and summaries; with answer=True, `kin ask`'s budget).
    """
    from .answer import (_INPUT_LIMIT, _USAGE, COMPLETE_TOP_K, COMPLETENESS_INTENTS, _input_left, _prompt_cost,
                         answer_client, answer_prompt, answer_question, answer_system, context_budget,
                         coverage_note, date_window, draft_answer, favour, fuse, input_cap,
                         memory_scale, named_dialogue, needs_breadth, plan_question, shape_options,
                         undigested)
    from .retrieve import ended_section, with_ended

    q_lower = question.lower()
    if any(p in q_lower for p in ["how do i", "how to", "steps to", "guide to"]):
        qtype = "procedural"
    elif any(p in q_lower for p in ["should i", "which is better", " vs ", "pros and cons"]):
        qtype = "decision"
    elif any(p in q_lower for p in ["what is", "who is", "when did", "define"]):
        qtype = "factual"
    else:
        qtype = "exploratory"

    try:
        with _selected_read_stores(graph) as (selected, outer):
            stores = {name: source for name, source in
                      (("project", selected), ("global", outer)) if source is not None}
            config = _get_config()
            now = operation_now()
            client = _mcp_client()
            from .answer import classify_question
            intent, complete = classify_question(question)
            searches = [question]
            complete = complete or bool(_COMPLETENESS.search(question))
            llm = ledger = None
            verify_note = ""
            if answer:
                from .budget import BudgetLedger
                ledger = BudgetLedger(config.ledger_path, config.budget)
                llm = answer_client(config, ledger)
                if llm is not None and config.ask.verify:
                    if len(stores) == 1:
                        # Verification is `kin ask`'s own answer mode: the same
                        # pipeline, cap and source audit, on the one graph read.
                        keep = None
                        if client:
                            from .agent_adapters import adapter_scoped_out
                            # The client's scope holds through the whole pipeline,
                            # verification sources and directives included.
                            keep = lambda node: not adapter_scoped_out(node.get("tags"), client)  # noqa: E731
                        result = answer_question(next(iter(stores.values())), question, config, ledger,
                                                 as_of=now[:10], node_filter=keep)
                        header = f"[{qtype} question] Today's date: {now[:10]}"
                        if result is None:
                            return f"{header}\n(No answer drafted: the budget ran out.)"
                        ended_text = ended_section(*_ended(stores, question, [], client))
                        return (f"{result.answer}\n\n---\n{header}\n\n{result.context}"
                                + (f"\n\n{ended_text}" if ended_text else ""))
                    verify_note = ("\n(Not verified: verification reads one graph; ask with graph=project "
                                   "or graph=global.)")
            # Every model call of one answer shares `kin ask`'s input cap.
            usage: list[int] = []
            usage_token = _USAGE.set(usage)
            limit_token = _INPUT_LIMIT.set(input_cap(config.ask))
            try:
                if llm is not None:
                    intent, queries, needs_all = plan_question(question, config, llm, ledger, now[:10])
                    searches += [q for q in queries if q.lower() != question.lower()]
                    complete = complete or needs_all or intent in COMPLETENESS_INTENTS
                depth = max(config.ask.top_k, COMPLETE_TOP_K) if complete else config.ask.top_k
                rankings, warnings, saturated = [], None, False
                for search in searches:
                    rows, found_warnings = _context_hits(stores, search, depth, client, trusted_only=False,
                                                         evaluation_time=now)
                    warnings = warnings or found_warnings  # the question's own verdicts
                    saturated = saturated or len(rows) >= depth
                    rankings.append(rows)
                results = favour(fuse(rankings, key=lambda row: (row["_graph_source"], row["id"])),
                                 date_window(question, now[:10]), facts_first=complete,
                                 summaries_first=intent == "summary")
                lines, ended = _ended(stores, question, results, client)
                if not results:
                    notes = _embedding_warning_notes(warnings)
                    return ((with_ended(f"[{qtype}] No current notes match: {question}", lines, ended,
                                        max_tokens if max_tokens > 0 else MCP_EVIDENCE_TOKENS).rstrip() if ended else
                             f"[{qtype}] No relevant knowledge found for: {question}")
                            + ("\n" + "\n".join(notes) if notes else ""))
                breadth = needs_breadth(question, intent, complete)
                if max_tokens > 0:
                    budget = max_tokens
                elif llm is None:
                    # Evidence for the calling agent's own context: what context(level=evidence)
                    # returns, twice that for a count, list or summary.
                    budget = MCP_EVIDENCE_TOKENS * (2 if breadth or intent == "summary" else 1)
                else:
                    budget = context_budget(
                        config.ask, breadth, not undigested(results), summary=intent == "summary",
                        scale=max(memory_scale(store) for store in stores.values()))
                # The reading rules that fit this question and evidence, as `kin ask` applies them.
                ask_options = shape_options(config.ask, question, intent, None, named_dialogue(results))
                answer_config = (config if ask_options is config.ask
                                 else config.model_copy(update={"ask": ask_options}))
                if llm is not None and _INPUT_LIMIT.get():
                    # The evidence is sized so the draft fits what the planner left of the cap.
                    system = answer_system(intent if config.ask.rules == "intent" else None, complete,
                                           options=ask_options)
                    empty = answer_prompt(question, "", intent, as_of=now[:10], readings=ask_options.readings,
                                          details=ask_options.details, count_readings=ask_options.count_readings,
                                          options=ask_options)
                    budget = max(500, min(budget, _input_left() - _prompt_cost(system, empty) - 300))
                evidence, omitted = _render_evidence_sources(
                    stores, results, warnings, budget=budget, client=client, evaluation_time=now, question=question)
                evidence = with_ended(evidence, lines, ended, budget)
                header = f"[{qtype} question] Today's date: {now[:10]}"
                coverage = coverage_note(complete, omitted, saturated)
                if llm is None:
                    skipped = ("\n(No answer drafted: no LLM is configured or the budget is spent.)"
                               if answer else "")
                    return f"{header}{skipped}\n\n{evidence}{coverage}"
                drafted = draft_answer(llm, answer_config, answer_prompt(
                    question, evidence, intent, as_of=now[:10], readings=ask_options.readings,
                    coverage=coverage, details=ask_options.details,
                    count_readings=ask_options.count_readings, options=ask_options), ledger, intent, complete)
                if drafted is None:
                    return f"{header}\n(No answer drafted: the budget ran out.)\n\n{evidence}{coverage}"
                return f"{drafted}{verify_note}\n\n---\n{header}\n\n{evidence}"
            finally:
                _INPUT_LIMIT.reset(limit_token)
                _USAGE.reset(usage_token)
    except ValueError as exc:
        return f"Error: {exc}"


@_tool()
def suggest(limit: int = 10, graph: str = "auto") -> str:
    """Show pending bridge opportunity suggestions.

    These are potential connections between concepts that Kindex detected
    but hasn't confirmed yet.

    Args:
        limit: Maximum suggestions to show.
        graph: auto (both allowed stores), project, or global.
    """
    try:
        with _selected_read_stores(graph) as (selected, outer):
            sources = _read_sources(selected, outer)
            # Suggestion receipts are integers local to each store, not node IDs.
            lists = {name: store.pending_suggestions(limit=_bounded(limit))
                     for name, store in sources.items()}
            suggestions = []
            for rank in range(_bounded(limit)):
                for name in ("global", "project"):
                    if name in lists and rank < len(lists[name]):
                        suggestions.append((name, lists[name][rank]))
                        if len(suggestions) >= _bounded(limit):
                            break
                if len(suggestions) >= _bounded(limit):
                    break
    except ValueError as exc:
        return f"Error: {exc}"
    if not suggestions:
        return "No pending suggestions."

    lines = [f"{len(suggestions)} pending suggestion(s):\n"]
    for source, s in suggestions:
        endpoint = lambda key: (_display_ref(source, s[key])
                                if s.get("identity_kind") == "node_id" else s[key])
        label = f"{source} #" if len(sources) > 1 or source == "global" else "#"
        lines.append(f"  {label}{s['id']}: {endpoint('concept_a')} <-> {endpoint('concept_b')}")
        if s.get("reason"):
            lines.append(f"      Reason: {s['reason']}")
    return "\n".join(lines)


def _is_substantive_concept(concept: dict) -> bool:
    """Reject empty or title-only extraction results.

    The keyword-extraction fallback emits bare capitalized phrases / quoted
    terms with no content and no domains. Historically these were created as
    title-only concept nodes that linked to nothing and steadily inflated the
    orphan count (the mcp-learn orphan bug). A concept is only worth a node if
    it carries some information beyond a short title.
    """
    title = (concept.get("title") or "").strip()
    if len(title) < 3:
        return False
    content = (concept.get("content") or "").strip()
    domains = concept.get("domains") or []
    return bool(content) or bool(domains)


@_tool()
def learn(text: str, graph: str = "", source_refs: str = "") -> str:
    """Extract knowledge from text and add it to the graph.

    USE THIS: after reading long files, articles, command outputs, or completing
    complex multi-step tasks. Summarize what happened and pass the text here
    for automatic concept extraction and linking.

    Extracts with the configured LLM when one is available (it reads the first
    4,000 characters) and with keyword matching otherwise. Creates up to 10
    concept nodes: low-information ones are rejected, and a concept whose title
    already exists reuses that node. When it creates any, it grounds them to a
    new source node holding the first 500 characters of the text. It links
    extracted connections between nodes whose titles match and stores bridge
    suggestions. Decisions and questions found in the text are counted in the
    result but not created; capture those with `add`.

    Args:
        text: Text to extract knowledge from (session notes, documentation, etc.).
        graph: project (selected graph) or global (configured outer graph).
        source_refs: Comma-separated graph-qualified evidence IDs. A global
            source routes extracted knowledge to the global graph.
    """
    try:
        store, config, graph = _derived_write_store(graph, source_refs)
        evidence_refs = _durable_source_refs(source_refs)
    except ValueError as exc:
        return f"Error: {exc}"
    from .budget import BudgetLedger
    from .extract import extract
    from .schema import ADDABLE_NODE_TYPES

    ledger = BudgetLedger(config.ledger_path, config.budget)
    existing = [n["title"] for n in store.all_nodes(limit=200)]

    extraction = extract(text, existing, config, ledger)

    linked = 0

    # Reject low-information / empty extraction results before creating nodes.
    concepts = [c for c in extraction.get("concepts", [])[:10]
                if _is_substantive_concept(c)]
    rejected = len(extraction.get("concepts", [])[:10]) - len(concepts)

    created_ids: list[str] = []
    grounded_ids: list[str] = []  # created + matched-existing, all linked to source

    for concept in concepts:
        existing_node = store.get_node_by_title(concept["title"])
        if existing_node:
            grounded_ids.append(existing_node["id"])
            continue
        # Extraction proposes a type; one outside the addable set is a concept.
        proposed = concept.get("type", "concept")
        nid = store.add_node(
            title=concept["title"],
            content=concept.get("content", ""),
            node_type=proposed if proposed in ADDABLE_NODE_TYPES else "concept",
            domains=concept.get("domains", []),
            prov_activity="mcp-learn",
            prov_why=f"Derived from {source_refs}" if source_refs else "",
            extra={"source_refs": evidence_refs} if evidence_refs else {},
        )
        created_ids.append(nid)
        grounded_ids.append(nid)

    created = len(created_ids)

    for conn in extraction.get("connections", []):
        a = store.get_node_by_title(conn.get("from_title", ""))
        b = store.get_node_by_title(conn.get("to_title", ""))
        if a and b and a["id"] != b["id"]:
            store.add_edge(a["id"], b["id"],
                           edge_type=conn.get("type", "relates_to"),
                           weight=0.4,
                           provenance=conn.get("why", "extracted via MCP"))
            linked += 1
            if evidence_refs:
                grounded_ids.extend((a["id"], b["id"]))

    # Keep each learning event's evidence on the existing source-document
    # path, including relationship-only updates and replayed learning. Do not
    # overwrite existing concepts' provenance or invent concepts for capture.
    if created_ids or (evidence_refs and grounded_ids):
        first_line = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
        source_id = store.add_node(
            title=f"Learned: {first_line[:72]}" if first_line else "Learned note",
            content=text.strip()[:500],
            node_type="document",
            prov_activity="mcp-learn-source",
            prov_why="source text passed to learn()",
            extra={"source_refs": evidence_refs} if evidence_refs else {},
        )
        for cid in dict.fromkeys(grounded_ids):
            store.add_edge(source_id, cid,
                           edge_type="context_of",
                           weight=0.4,
                           provenance="extracted via learn()")

    decisions = extraction.get("decisions", [])
    questions = extraction.get("questions", [])
    bridges = extraction.get("bridge_opportunities", [])

    # Store bridge suggestions
    for bridge in bridges[:5]:
        store.add_suggestion(
            concept_a=bridge.get("concept_a", ""),
            concept_b=bridge.get("concept_b", ""),
            reason=bridge.get("potential_link", ""),
            source="mcp-learn",
        )

    parts = [f"Extracted: {created} concept(s), {linked} link(s)"]
    if rejected:
        parts.append(f"{rejected} low-info concept(s) rejected")
    if decisions:
        parts.append(f"{len(decisions)} decision(s)")
    if questions:
        parts.append(f"{len(questions)} question(s)")
    if bridges:
        parts.append(f"{len(bridges)} bridge suggestion(s)")
    return ", ".join(parts)


def _graph_stats_one(store, source: str) -> str:
    """Compute analytics within one store; never combine graph topology."""
    from .graph import store_bridges, store_centrality, store_communities, store_stats

    stats = store_stats(store)
    centrality = store_centrality(store, method="betweenness", top_k=5)
    communities = store_communities(store)

    lines = [
        "# Graph Analytics\n",
        f"Nodes: {stats['semantic_nodes']} semantic",
        f"Edges: {stats['edges']} semantic",
        f"Density: {stats.get('density', 0):.4f}",
        f"Components: {stats.get('components', 0)}",
        f"Avg Degree: {stats.get('avg_degree', 0):.1f}",
    ]
    stored_nodes = stats["stored_nodes"]
    stored_edges = stats["stored_edges"]
    excluded_nodes = stored_nodes - stats["semantic_nodes"]
    excluded_edges = stored_edges - stats["edges"]
    if excluded_nodes or excluded_edges:
        lines.extend([
            f"Stored nodes: {stored_nodes} ({excluded_nodes} lifecycle)",
            f"Stored edges: {stored_edges} ({excluded_edges} excluded)",
            f"  Domain-derived: {stats.get('ignored_domain_edges', 0)}",
            f"  Session-linked: {stats.get('ignored_session_edges', 0)}",
        ])
        if stats.get("ignored_other_edges", 0):
            lines.append(f"  Unresolved: {stats['ignored_other_edges']}")
    if stats.get("truncated"):
        lines.append(f"\n*Note: graph analysis used a subset of nodes. "
                     f"Density/centrality/community stats are approximate.*")

    if centrality:
        lines.append("\n## Top Nodes (Betweenness Centrality)")
        for nid, title, score in centrality:
            ref = _display_ref(source, nid)
            lines.append(f"  {title}" + (f" (id={ref})" if ref != nid else "")
                         + f": {score:.4f}")

    if communities:
        lines.append(f"\n## Communities ({len(communities)})")
        for i, comm in enumerate(communities[:5], 1):
            members = ", ".join(
                n.get("title", n["id"]) +
                (f" (id={_display_ref(source, n['id'])})"
                 if _display_ref(source, n["id"]) != n["id"] else "")
                for n in comm[:5])
            lines.append(f"  Cluster {i} ({len(comm)} nodes): {members}")

    return "\n".join(lines)


@_tool()
def graph_stats(graph: str = "auto") -> str:
    """Get source-separated graph analytics for auto, project, or global."""
    try:
        with _selected_read_stores(graph) as (selected, outer):
            sources = _read_sources(selected, outer)
            if len(sources) == 1 and "project" in sources:
                return _graph_stats_one(selected, "project")
            return "\n\n".join(
                f"## {source.title()} graph\n\n{_graph_stats_one(store, source)}"
                for source, store in sources.items())
    except ValueError as exc:
        return f"Error: {exc}"


def _graph_heal_one(store, source: str) -> str:
    """Diagnose and report graph health issues with actionable recommendations.

    Reports:
    - Orphan nodes (no connections) — candidates for linking or archival
    - Disconnected components — candidates for cross-component links
    - Low-weight nodes approaching archive threshold
    - Bridge edges (single points of failure in the graph)

    Use this to understand what needs attention, then use `link`, `add`,
    or other tools to fix issues.
    """
    # Read-only by design: graph_heal performs no merges today. If a merge
    # is ever added here, it must call snapshots.snapshot_db first
    # (PRD lineage item 2 — pre-merge snapshot stopgap).
    from .graph import store_bridges, store_stats

    lines = ["# Graph Health Report\n"]

    # Stats overview
    stats = store_stats(store)
    lines.append(f"Semantic nodes: {stats['semantic_nodes']}, "
                 f"semantic edges: {stats['edges']}, "
                 f"Components: {stats.get('components', 0)}, "
                 f"Density: {stats.get('density', 0):.4f}\n")

    # Orphans
    orphans = store.orphans()
    if orphans:
        lines.append(f"## Orphans ({len(orphans)} — need links or archival)")
        for o in orphans[:10]:
            weight = o.get('weight', 0)
            lines.append(f"  - [{o.get('type', '?')}] {o['title']} "
                         f"(id={_display_ref(source, o['id'])}, w={weight:.2f})")
            if weight < 0.15:
                lines.append(f"    -> Low weight, candidate for archival")
            else:
                lines.append(f"    -> Use `link` to connect to related nodes")
        if len(orphans) > 10:
            lines.append(f"  ... and {len(orphans) - 10} more")
    else:
        lines.append("## Orphans: None (healthy)")

    # Bridges (single points of failure)
    bridges = store_bridges(store, top_k=5)
    if bridges:
        lines.append(f"\n## Bridge Edges (critical connections)")
        for b in bridges:
            lines.append(f"  - {b['from_title']} "
                         f"(id={_display_ref(source, b['from_id'])}) <-> "
                         f"{b['to_title']} (id={_display_ref(source, b['to_id'])}) "
                         f"(betweenness: {b['betweenness']:.4f})")
        lines.append("  -> Consider adding parallel links to reduce fragility")

    # Low-weight nodes approaching archive
    try:
        low = store.conn.execute(
            """SELECT id, title, type, weight FROM nodes
               WHERE status = 'active' AND weight < 0.1
               ORDER BY weight ASC LIMIT 10"""
        ).fetchall()
        if low:
            lines.append(f"\n## Fading Nodes ({len(low)} below 0.1 weight)")
            for r in low:
                lines.append(f"  - [{r['type']}] {r['title']} "
                             f"(id={_display_ref(source, r['id'])}, w={r['weight']:.3f})")
            lines.append("  -> Access these nodes to refresh weight, or let them fade to archive")
    except Exception:
        pass

    # Component info
    if stats.get('components', 0) > 1:
        lines.append(f"\n## Disconnected Components: {stats['components']}")
        lines.append("  -> Use `suggest` to find cross-component link candidates")

    return "\n".join(lines)


@_tool()
def graph_heal(graph: str = "auto") -> str:
    """Diagnose each allowed graph independently without modifying it."""
    try:
        with _selected_read_stores(graph) as (selected, outer):
            sources = _read_sources(selected, outer)
            if len(sources) == 1 and "project" in sources:
                return _graph_heal_one(selected, "project")
            return "\n\n".join(
                f"## {source.title()} graph\n\n{_graph_heal_one(store, source)}"
                for source, store in sources.items())
    except ValueError as exc:
        return f"Error: {exc}"


@_tool()
def stale_check(base_dir: str = "", rebind: str = "") -> str:
    """Re-hash referent-bound nodes; demote stale ones from trusted recall.

    R0 staleness sweep: every active node carrying a file-scope referent is
    re-hashed against its recorded content digest. A mismatch (or missing
    file) records a demotion marker — the node drops out of trusted_only
    recall, says its file has changed wherever it is read, and becomes
    a re-verification candidate. Content is never deleted or rewritten.
    A fresh re-hash clears a previously recorded marker.

    Args:
        base_dir: Resolve relative referent paths against this directory
            (default: the server's cwd — prefer absolute referent paths).
        rebind: Node ID to deliberately re-verify instead of sweeping:
            re-hash its referent and rebind to the current state (moves
            true_of to now, keeps asserted_at, clears the stale marker).
    """
    if rebind:
        try:
            store, _, raw_rebind, graph = _routed_ref(rebind, write=True)
        except ValueError as exc:
            return f"Error: {exc}"
    else:
        store, _ = _get_store()
    from .referent import rebind as rebind_fn
    from .referent import stale_sweep

    base = base_dir or None
    if rebind:
        try:
            node = rebind_fn(store, raw_rebind, base)
        except Exception as e:
            return f"Error: {e}"
        ref = node.get("referent") or {}
        display_id = _display_ref(graph, node["id"], incoming_ref=rebind)
        return (f"Rebound {display_id} to "
                f"{(ref.get('content_digest') or '')[:12]} "
                f"(true_of {node.get('true_of')}); stale marker cleared.")

    report = stale_sweep(store, base)
    lines = [
        f"Checked {report['checked']} referent-bound node(s): "
        f"{report['fresh']} fresh, {len(report['stale'])} stale, "
        f"{len(report['missing'])} missing, "
        f"{report['unhashable']} unhashable"
    ]
    for kind in ("stale", "missing"):
        for e in report[kind]:
            lines.append(f"  [{kind}] {e['id']}  {e['title'][:60]}")
    for e in report["cleared"]:
        lines.append(f"  [cleared] {e['id']}  {e['title'][:60]}")
    if report["stale"] or report["missing"]:
        lines.append(
            "Demoted from trusted recall (re-verification candidates). "
            "After confirming a claim still holds, use "
            "stale_check(rebind=<id>).")
    return "\n".join(lines)


@_tool()
def mask_scan(apply: bool = False) -> str:
    """Find (or mask) known secret values already stored in the graph.

    Requires ``secret_mask`` in the user's ~/.config/kindex/kin.yaml (env
    files such as ~/.profile whose values are secrets). New writes are masked
    as ``$NAME`` automatically; this reports rows written before, by key name
    and location, never values.

    Args:
        apply: Rewrite the matches as ``$NAME`` after a recovery snapshot
            (the snapshot keeps the old values; the report names it).
    """
    from .secret_mask import active
    from .secret_scan import format_report, scan

    store, _ = _get_store()
    mask = active()
    if mask is None:
        return ("Secret masking is off: add a secret_mask section (files: "
                "[~/.profile]) to ~/.config/kindex/kin.yaml.")
    return format_report(scan(store, mask, apply=apply))


@_tool()
def graph_merge(source_id: str, target_id: str, keep: str = "target",
                force: bool = False) -> str:
    """Merge two nodes that represent the same concept.

    Moves all edges from the source node to the target node, then archives
    the source. Use when you find duplicate or near-duplicate nodes.

    Policy-aware like `edit`: managed types (task, session, coordination)
    are always refused — their tooling owns them. Additive types (decision,
    constraint, directive, checkpoint, watch) are refused unless force=True
    — prefer `supersede` so history survives. A foreign advisory lock on
    either node blocks the merge unless force=True.

    Args:
        source_id: Node to merge FROM (will be archived).
        target_id: Node to merge INTO (will receive edges).
        keep: Which node to keep: 'target' (default) or 'source'.
        force: Merge additive types / override a foreign lock.
    """
    try:
        store, config, source_ref, source_graph = _routed_ref(source_id, write=True)
        other, _, target_ref, target_graph = _routed_ref(target_id, write=True)
    except ValueError as exc:
        return f"Error: {exc}"
    if source_graph != target_graph:
        return "Error: cross-graph merges are not supported"
    from .schema import edit_class_for
    from .store import LockHeldError

    if keep == "source":
        source_ref, target_ref = target_ref, source_ref
    source_id, target_id = source_ref, target_ref

    source = store.get_node(source_ref)
    target = other.get_node(target_ref)
    if not source:
        return f"Source node not found: {source_id}"
    if not target:
        return f"Target node not found: {target_id}"
    if source["id"] == target["id"]:
        # Merging a node into itself rewrote its own edges' provenance and
        # archived it, and reported success.
        return f"Error: {source['id']} cannot be merged into itself"

    # Edit-policy chokepoint: graph_merge rewrites target content and
    # archives the source, so it honors the same class policy as edit.
    for node in (source, target):
        ntype = node.get("type", "concept")
        cls = edit_class_for(ntype, config.edit_policy or None)
        if cls == "managed":
            return (f"Error: node {node['id']} is type '{ntype}' (managed) — "
                    f"merge is not allowed; use the dedicated "
                    f"task/session/coordination tools")
        if cls == "additive" and not force:
            return (f"Error: node {node['id']} is type '{ntype}' (additive — "
                    f"history matters); use supersede to replace it, or pass "
                    f"force=True to merge anyway")

    # Advisory locks on either node block the merge (force overrides).
    actor = _default_agent()
    try:
        store._check_lock(source, actor, force)
        store._check_lock(target, actor, force)
    except LockHeldError as e:
        return f"Error: {e}"

    # Reviewed stopgap (PRD lineage item 2): snapshot the DB before any
    # automated destructive merge so a false merge is recoverable.
    # Fail-closed: no snapshot, no merge.
    from .snapshots import snapshot_db
    try:
        snapshot_path = snapshot_db(store, "graph-merge")
    except Exception as exc:
        return (f"Error: pre-merge DB snapshot failed ({exc}); merge refused "
                f"(fail-closed). Free the snapshot directory and retry.")

    # Move edges from source to target
    moved = 0
    for edge in store.edges_from(source_id, semantic_only=True):
        if edge["to_id"] != target_id:
            store.add_edge(target_id, edge["to_id"],
                           edge_type=edge.get("type", "relates_to"),
                           weight=edge.get("weight", 0.3),
                           provenance=f"merged from {source['title']}")
            moved += 1
    for edge in store.edges_to(source_id, semantic_only=True):
        if edge["from_id"] != target_id:
            store.add_edge(edge["from_id"], target_id,
                           edge_type=edge.get("type", "relates_to"),
                           weight=edge.get("weight", 0.3),
                           provenance=f"merged from {source['title']}")
            moved += 1

    # Merge content if source has content the target lacks
    source_content = source.get("content", "")
    target_content = target.get("content", "")
    if source_content and source_content not in (target_content or ""):
        merged_content = f"{target_content}\n\n[Merged from: {source['title']}]\n{source_content}"
        store.update_node(target_id, content=merged_content)

    # Boost target weight
    source_weight = source.get("weight", 0.5)
    target_weight = target.get("weight", 0.5)
    store.update_node(target_id, weight=min(1.0, max(target_weight, source_weight)))

    # Archive source — preserve its extra (lock, claim, expiry, ...) and
    # only annotate the merge, mirroring supersede_node.
    source_extra = dict(source.get("extra") or {})
    source_extra["merged_into"] = target_id
    store.update_node(source_id, status="archived", weight=0.01,
                      extra=source_extra)

    # Migrate retrieval pheromone so learned trails follow the merge
    # (same statement as supersede_node).
    store.conn.execute(
        "UPDATE OR REPLACE injection_pheromone SET node_id = ? "
        "WHERE node_id = ?",
        (target_id, source_id),
    )
    store.conn.commit()

    return (f"Merged '{source['title']}' into '{target['title']}': "
            f"{moved} edges moved, source archived. "
            f"Pre-merge snapshot: {snapshot_path}")


@_tool()
def dream(
    mode: str = "lightweight",
    dry_run: bool = False,
) -> str:
    """Run knowledge consolidation (dream cycle).

    Performs memory consolidation: fuzzy deduplication, suggestion
    auto-application, and bounded domain-link proposals for review. Like sleep
    consolidating memory — replay, strengthen, prune.

    Args:
        mode: 'lightweight' (fast, <5s) or 'full' (non-LLM). The LLM 'deep'
            mode spends on model calls and runs only from a shell
            (`kin dream --deep`), not from a tool call.
        dry_run: If True, report what would happen without making changes.
    """
    if mode == "deep" and not dry_run:
        return ("Error: deep dream spends on model calls; run `kin dream --deep` "
                "from a shell (or pass dry_run=True)")
    store, config = _get_store()

    from .dream import dream_cycle

    results = dream_cycle(config, store, mode=mode, dry_run=dry_run)

    if results.get("skipped"):
        return f"Dream skipped: {results['skipped']}"

    lines = [f"Dream ({results.get('mode', mode)}) complete:"]
    lines.append(f"  Merged: {results.get('merged', 0)}")
    lines.append(f"  Suggested: {results.get('suggested', 0)}")
    lines.append(f"  Suggestions applied: {results.get('suggestions_applied', 0)}")
    if results.get("suggestions_retired"):
        lines.append(f"  Suggestions retired: {results['suggestions_retired']} "
                     "(an endpoint left the graph)")
    proposals = results.get("domain_link_proposals", [])
    if "domain_link_proposals" in results:
        capped = " (capped)" if results.get("domain_link_proposals_capped") else ""
        lines.append(f"  Domain proposals: {len(proposals)}{capped}")
        if dry_run:
            for proposal in proposals:
                lines.append(
                    f"    [{proposal['domain']}] {proposal['from_title']} "
                    f"<-> {proposal['to_title']}"
                )
    created = results.get("domain_link_suggestions_created", 0)
    if created:
        lines.append(f"  Domain suggestions: {created} queued for review")
    if "domain_link_suggestions_pending" in results:
        lines.append(
            "  Domain review queue: "
            f"{results['domain_link_suggestions_pending']}/"
            f"{results.get('domain_link_proposal_limit', 0)}"
        )
    if "cluster_summaries" in results:
        lines.append(f"  Cluster summaries: {results['cluster_summaries']}")
    return "\n".join(lines)


@_tool()
def changelog(since: str = "", days: int = 7, graph: str = "auto") -> str:
    """Show recent changes to the knowledge graph.

    Args:
        since: ISO date/timestamp to look back from (e.g. '2026-02-20').
        days: Look back N days from now (default 7, ignored if 'since' is set).
        graph: auto (both allowed stores), project, or global.
    """
    import datetime

    if since:
        since_iso = since
    else:
        dt = datetime.datetime.now(tz=None) - datetime.timedelta(days=days)
        since_iso = dt.isoformat(timespec="seconds")

    try:
        with _selected_read_stores(graph) as (selected, outer):
            sources = _read_sources(selected, outer)
            entries = [(source, entry) for source, store in sources.items()
                       for entry in store.activity_since(since_iso, limit=51)]
            entries.sort(key=lambda item: (item[1].get("timestamp", ""),
                                           item[0] == "global"), reverse=True)
            truncated = len(entries) > 50
            entries = entries[:50]
            node_targets = {
                (source, entry.get("target_id"))
                for source, entry in entries
                if entry.get("target_id") and
                sources[source].peek_node(entry["target_id"]) is not None
            }
    except ValueError as exc:
        return f"Error: {exc}"
    if not entries:
        return f"No changes since {since_iso}."

    def _compact(value, limit=60):
        if value is None or value == "":
            return "(none)"
        s = value if isinstance(value, str) else _json(value)
        s = " ".join(s.split())
        return s if len(s) <= limit else s[:limit - 1] + "…"

    count_label = (f"Latest {len(entries)} change(s) since {since_iso} (more may exist)"
                   if truncated else f"{len(entries)} change(s) since {since_iso}")
    lines = [f"{count_label}:\n"]
    for source, e in entries:
        ts = e.get("timestamp", "?")[:19]
        action = e.get("action", "?")
        target = e.get("target_title") or e.get("target_id") or "?"
        target_id = e.get("target_id")
        if (source, target_id) in node_targets:
            display = _display_ref(source, target_id)
            if display != target_id:
                target += f" (id={display})"
        actor = e.get("actor", "")
        details = e.get("details") or {}
        actor_str = f" by {actor}" if actor else ""
        label = f"[{source}] " if len(sources) > 1 or source == "global" else ""
        lines.append(f"  {label}{ts} {action} {target}{actor_str}")
        # Compact per-field diff lines for edits
        diffs = details.get("diffs") if isinstance(details, dict) else None
        if isinstance(diffs, dict):
            for field, change in diffs.items():
                if not isinstance(change, dict):
                    continue
                lines.append(f"    {field}: {_compact(change.get('old'))} "
                             f"-> {_compact(change.get('new'))}")
    return "\n".join(lines)


@_tool()
def ingest(source: str, limit: int = 0, repo: str = "", since: str = "") -> str:
    """Ingest knowledge from external sources.

    Args:
        source: Adapter name (github, linear, files, commits, projects, sessions) or 'all'.
        limit: Maximum items to ingest per adapter (0 = each adapter's own default;
            code is unlimited, network/LLM adapters cap at 50).
        repo: GitHub owner/repo for github adapter (e.g. 'jmcentire/kindex').
        since: ISO date — only ingest items after this date.
    """
    from .adapters.pipeline import IngestConfig, run_adapter, run_all
    from .adapters.registry import discover, get

    store, cfg = _get_store()
    config = IngestConfig(since=since or None,
                          limit=limit if limit > 0 else None,
                          verbose=False)
    extra: dict = {"_config": cfg}
    if repo:
        extra["repo"] = repo

    if source == "all":
        results = run_all(store, config, **extra)
        lines = []
        for name, result in sorted(results.items()):
            lines.append(f"  {name}: {result}")
        total = sum(r.created + r.updated for r in results.values())
        lines.append(f"\nTotal: {total} node(s) across {len(results)} adapter(s)")
        return "\n".join(lines)

    adapter = get(source)
    if not adapter:
        names = ", ".join(sorted(discover().keys()))
        return f"Unknown adapter '{source}'. Available: {names}, all"

    result = run_adapter(adapter, store, config, **extra)
    if result.errors:
        return f"Errors: {'; '.join(result.errors)}"
    return f"{adapter.meta.name}: {result}"


# ── Resources ─────────────────────────────────────────────────────────


@mcp.resource("kindex://status")
@_safe_output
def resource_status() -> str:
    """Current knowledge graph statistics."""
    with _selected_read_stores() as (selected, outer):
        sources = _read_sources(selected, outer)
        if len(sources) == 1 and "project" in sources:
            return _json(selected.stats(), indent=2)
        return _json({source: store.stats() for source, store in sources.items()}, indent=2)


@mcp.resource("kindex://node/{node_id}")
@_safe_output
def resource_node(node_id: str) -> str:
    """Full details of a specific knowledge node."""
    try:
        store, _, raw_id, graph = _routed_ref(node_id)
    except ValueError as exc:
        return f"Error: {exc}"
    try:
        node = store.get_node(raw_id) or store.get_node_by_title(raw_id)
        detail = _node_detail(store, node, graph=graph,
                              incoming_ref=node_id) if node else None
    finally:
        if graph == "global":
            store.close()
    if not node:
        return f"Node not found: {node_id}"
    display_id = _display_ref(graph, node["id"], incoming_ref=node_id)
    return (f"[graph: {graph}, id: {display_id}]\n{detail}"
            if display_id != node["id"] else detail)


@mcp.resource("kindex://recent")
@_safe_output
def resource_recent() -> str:
    """Recently active nodes in the knowledge graph."""
    with _selected_read_stores() as (selected, outer):
        sources = _read_sources(selected, outer)
        nodes = [(source, node) for source, store in sources.items()
                 for node in store.recent_nodes(n=20)]
        nodes.sort(key=lambda pair: (pair[1].get("updated_at", ""),
                                     pair[0] == "global"), reverse=True)
        lines = [_node_summary(node, graph=source, mark=_state(sources[source], node, source)[1])
                 for source, node in nodes[:20]]
    return "\n".join(lines) if lines else "No recent nodes."


@mcp.resource("kindex://orphans")
@_safe_output
def resource_orphans() -> str:
    """Nodes with no connections (candidates for linking or removal)."""
    with _selected_read_stores() as (selected, outer):
        sources = _read_sources(selected, outer)
        lists = {source: store.orphans() for source, store in sources.items()}
        orphans = _read_rows(sources, lambda source, _, limit: lists[source][:limit],
                             MAX_TOOL_ROWS)
        total = sum(len(rows) for rows in lists.values())
        lines = [_node_summary(n, graph=(source := n["_graph_source"]),
                               mark=_state(sources[source], n, source)[1]) for n in orphans]
    if not orphans:
        return "No orphan nodes."
    if total > MAX_TOOL_ROWS:
        lines.append(f"... {total - MAX_TOOL_ROWS} more (use graph_heal or list_nodes)")
    return f"{total} orphan(s):\n" + "\n".join(lines)


# ── Prompts ───────────────────────────────────────────────────────────


@mcp.prompt()
@_safe_output
def prime(topic: str = "", graph: str = "auto") -> str:
    """Generate a full context priming block for the current session.

    Args:
        topic: Optional topic to focus on.
        graph: Read scope: auto, project, or global.
    """
    try:
        with _selected_read_stores(graph) as (selected, outer):
            stores = {name: source for name, source in
                      (("project", selected), ("global", outer)) if source is not None}
            now = operation_now()
            client = _mcp_client()
            results, warnings = _context_hits(
                stores, topic, 15, client, trusted_only=False, evaluation_time=now,
                exclude_types=_get_config().prime.exclude_types)
            if not results:
                return "No knowledge available for priming."
            if len(stores) == 1 and not _graph_aware_session() and "project" in stores:
                stats = selected.stats()
                header = (f"# Kindex Context\n\n"
                          f"Graph: {stats['nodes']} nodes, {stats['edges']} edges\n\n")
            else:
                counts = [f"{name.title()} graph: {stats['nodes']} nodes, "
                          f"{stats['edges']} edges" for name, source in stores.items()
                          for stats in [source.stats()]]
                header = "# Kindex Context\n\n" + "\n".join(counts) + "\n\n"
            block = _render_context_sources(
                stores, results, warnings, topic=topic, level="full",
                client=client, evaluation_time=now)
            return header + block
    except ValueError as exc:
        return f"Error: {exc}"


def _orient_one(store, source: str) -> str:
    """One store's orientation, with source-bound node references."""
    from .graph import store_stats

    from .hooks import STANDING_RULES_SHOWN
    from .store import node_retired
    from .trust import in_force

    stats = store_stats(store)
    recent = store.recent_nodes(n=10, keep=lambda n: not node_retired(n) and in_force(n))
    op = store.operational_summary()

    lines = [
        "# Kindex Orientation\n",
        f"Graph: {stats['semantic_nodes']} semantic nodes, "
        f"{stats['edges']} semantic edges, "
        f"{stats.get('components', 0)} component(s)\n",
    ]

    if recent:
        lines.append("## Recently Active")
        for n in recent[:10]:
            lines.append(f"  - {_node_summary(n, graph=source, mark=_state(store, n, source)[1])}")

    constraints = op.get("constraints", [])
    if constraints:
        lines.append(f"\n## Active Constraints ({len(constraints)})")
        for c in constraints[:STANDING_RULES_SHOWN]:
            ref = _display_ref(source, c["id"])
            lines.append(f"  - {c.get('title', c['id'])}" +
                         (f" (id={ref})" if ref != c["id"] else "") + _state(store, c, source)[1])
        if len(constraints) > STANDING_RULES_SHOWN:
            lines.append(f"  - and {len(constraints) - STANDING_RULES_SHOWN} more (list_nodes node_type=constraint)")

    watches = op.get("watches", [])
    if watches:
        lines.append(f"\n## Active Watches ({len(watches)})")
        for w in watches[:5]:
            ref = _display_ref(source, w["id"])
            lines.append(f"  - {w.get('title', w['id'])}" +
                         (f" (id={ref})" if ref != w["id"] else ""))
        if len(watches) > 5:
            lines.append(f"  - and {len(watches) - 5} more (watch_list)")

    return "\n".join(lines)


@mcp.prompt()
@_safe_output
def orient(graph: str = "auto") -> str:
    """Quick source-separated orientation for auto, project, or global."""
    try:
        with _selected_read_stores(graph) as (selected, outer):
            sources = _read_sources(selected, outer)
            if len(sources) == 1 and "project" in sources:
                return _orient_one(selected, "project")
            return "\n\n".join(
                f"## {source.title()} graph\n\n{_orient_one(store, source)}"
                for source, store in sources.items())
    except ValueError as exc:
        return f"Error: {exc}"


# ── Sim controls (selected store only) ────────────────────────────────


def _sim_scope(conversation_id, store_scope):
    from .adaptive_sim import _scope
    _scope(conversation_id)
    if type(store_scope) is not bool or (conversation_id is not None) == store_scope:
        raise ValueError("explicit_store_or_conversation_required")


@_tool()
def sim_control_status(conversation_id: str | None = None) -> dict:
    """Read safe adaptive controls and advice receipts in the selected store."""
    from .adaptive_sim import control_status, _scope
    _scope(conversation_id)
    store, config = _get_store()
    return control_status(store, config, conversation_id=conversation_id)


def _sim_override(mode, duration_seconds, conversation_id, store_scope):
    from .adaptive_sim import set_override
    _sim_scope(conversation_id, store_scope)
    if type(duration_seconds) is not int or duration_seconds < 1:
        raise ValueError("invalid_duration_seconds")
    store, config = _get_store()
    return set_override(store, config, mode=mode, duration_seconds=duration_seconds,
                        conversation_id=conversation_id)


@_tool()
def sim_attention(duration_seconds: int, conversation_id: str | None = None, store_scope: bool = False) -> dict:
    """Temporarily shorten cadence within the existing safety and spend gates."""
    return _sim_override("attention", duration_seconds, conversation_id, store_scope)


@_tool()
def sim_backoff(duration_seconds: int, conversation_id: str | None = None, store_scope: bool = False) -> dict:
    """Pause new provider reviews in an explicitly selected scope."""
    return _sim_override("backoff", duration_seconds, conversation_id, store_scope)


@_tool()
def sim_clear_control(conversation_id: str | None = None, store_scope: bool = False) -> dict:
    """Clear a finite override in an explicitly selected scope."""
    from .adaptive_sim import clear_override
    _sim_scope(conversation_id, store_scope)
    store, _ = _get_store()
    return clear_override(store, conversation_id=conversation_id)


@_tool()
def sim_ack(conversation_id: str, review_id: str) -> dict:
    """Confirm receipt of one exact unexpired emitted advice item."""
    from .adaptive_sim import acknowledge_advice, _scope
    _scope(conversation_id)
    if conversation_id is None or not isinstance(review_id, str) or not review_id.strip():
        raise ValueError("invalid_advice_identity")
    store, _ = _get_store()
    return acknowledge_advice(store, conversation_id=conversation_id, review_id=review_id)


# ── Session tags ──────────────────────────────────────────────────────


@_tool()
def tag_start(name: str, description: str = "", focus: str = "",
              remaining: str = "") -> str:
    """Start a new session tag for tracking work context.

    Args:
        name: Human-readable tag name (e.g. 'auth-refactor').
        description: What this session is about.
        focus: Current focus area.
        remaining: Comma-separated list of remaining items.
    """
    store, _ = _get_store()
    from .sessions import start_tag
    remaining_list = [r.strip() for r in remaining.split(",") if r.strip()] if remaining else []
    try:
        nid = start_tag(store, name, description=description, focus=focus,
                        remaining=remaining_list, project_path=_mcp_project_path())
        return f"Started session tag: {name} ({nid})"
    except ValueError as e:
        return f"Error: {e}"


def _reinforce_on_end(
    store,
    config,
    tag_name: str,
    summary: str,
    *,
    project_path: str | None = None,
) -> str:
    """Private helper (NOT an MCP tool — it takes store/config directly).

    Silently queue this session for later reinforcement grading (no LLM, no
    output here — the grading runs off the critical path in cron). Uses the
    summary + segment history as the trace; a Stop hook's full transcript, if
    present, supersedes it. Returns '' always — kin stays transparent. Never raises.
    """
    try:
        if not config.attention.reinforce_enabled:
            return ""
        from .attention import resolve_conversation_id
        from .sessions import get_tag
        from .reinforce import enqueue_reinforce

        conversation_id = resolve_conversation_id(fallback_to_cwd=False)
        if not conversation_id:
            return ""

        parts = [summary] if summary else []
        tag = get_tag(store, tag_name, project_path=project_path)
        if tag:
            parts.append(tag.get("content", "") or "")
            for seg in (tag.get("extra") or {}).get("segments", []) or []:
                if seg.get("focus"):
                    parts.append(f"focus: {seg['focus']}")
                if seg.get("summary"):
                    parts.append(seg["summary"])
        trace = "\n".join(p for p in parts if p).strip()
        if trace:
            enqueue_reinforce(store, conversation_id, trace=trace)
    except Exception:
        pass
    return ""


@_tool()
def tag_update(name: str = "", focus: str = "", description: str = "",
               remaining: str = "", add_remaining: str = "",
               done: str = "", summary: str = "",
               action: str = "update") -> str:
    """Update, segment, pause, or end a session tag.

    Args:
        name: Required tag name from tag_start or tag_resume. Concurrent agents
            can have active tags in the same project, so omission is unsafe.
        focus: New focus area (used for update and segment actions).
        description: Updated description.
        remaining: Replace remaining items (comma-separated).
        add_remaining: Add items to remaining (comma-separated).
        done: Remove items from remaining (comma-separated).
        summary: Summary for segment/pause/end actions.
        action: One of: update, segment, pause, end.
    """
    if not name.strip():
        return "Error: tag_update requires a tag name from tag_start or tag_resume."

    store, config = _get_store()
    from .sessions import (update_tag, add_segment, pause_tag,
                           complete_tag)
    project_path = _mcp_project_path()

    try:
        if action == "update":
            update_tag(
                store, name,
                focus=focus or None,
                description=description or None,
                remaining=[r.strip() for r in remaining.split(",") if r.strip()] if remaining else None,
                append_remaining=[r.strip() for r in add_remaining.split(",") if r.strip()] if add_remaining else None,
                remove_remaining=[r.strip() for r in done.split(",") if r.strip()] if done else None,
                project_path=project_path,
            )
            return f"Updated tag: {name}"
        elif action == "segment":
            add_segment(
                store,
                name,
                new_focus=focus or "New segment",
                summary=summary,
                project_path=project_path,
            )
            return f"New segment on {name}: {focus}"
        elif action == "pause":
            pause_tag(store, name, summary=summary, project_path=project_path)
            return f"Paused: {name}"
        elif action == "end":
            complete_tag(store, name, summary=summary, project_path=project_path)
            note = _reinforce_on_end(
                store,
                config,
                name,
                summary,
                project_path=project_path,
            )
            return f"Completed: {name}{note}"
        return f"Unknown action: {action}"
    except ValueError as e:
        return f"Error: {e}"


def _readonly_query_tool(fn=None, *, refusal=None):
    """Register one strict tool without legacy health/degraded write effects.

    FastMCP's normal argument model ignores extras and preparses list strings.
    Replace only this tool's metadata through the installed ToolManager/Tool
    interface; all legacy registrations retain the framework's defaults.
    """
    from mcp.server.fastmcp.utilities.func_metadata import FuncMetadata
    from mcp.types import ToolAnnotations
    from pydantic import ConfigDict

    if fn is None:
        return functools.partial(_readonly_query_tool, refusal=refusal)

    wrapped = _safe_output(fn)
    tool = mcp._tool_manager.add_tool(
        wrapped, structured_output=False, annotations=ToolAnnotations(readOnlyHint=True))

    class StrictArguments(tool.fn_metadata.arg_model):
        model_config = ConfigDict(arbitrary_types_allowed=True, strict=True, extra="forbid")

    class StrictMetadata(FuncMetadata):
        def pre_parse_json(self, data):
            # Preserve original JSON types before Pydantic. In particular a
            # JSON-stringified list/bool is not the corresponding typed value.
            if not isinstance(data, dict):
                raise ValueError("Tool arguments must be a JSON object")
            return data

        if refusal is not None:
            async def call_fn_with_arg_validation(self, *args, **kwargs):
                # Framework validation precedes the handler and normally echoes
                # rejected inputs, including unknown argument names and values.
                try:
                    return await super().call_fn_with_arg_validation(*args, **kwargs)
                except ValueError:
                    raise ValueError(refusal) from None

    previous = tool.fn_metadata
    tool.fn_metadata = StrictMetadata(
        arg_model=StrictArguments, output_schema=previous.output_schema,
        output_model=previous.output_model, wrap_output=previous.wrap_output)
    tool.parameters = StrictArguments.model_json_schema(by_alias=True)
    return wrapped


def _query_host():
    """Resolve the trusted read host without initializing a writable singleton."""
    config = _practical_config()
    scoped = _request_scope.get()
    project = scoped.repo if scoped is not None else (config._project_path or _mcp_project_path())
    return config, str(project)


def _query_binding():
    from .query_context import resolve_client_scope
    from .sessions import normalize_project_path

    config, project = _query_host()
    descriptor = resolve_client_scope(configured=(
        os.environ.get("KIN_CLIENT"), os.environ.get("KINDEX_CLIENT")))
    return config, normalize_project_path(project), descriptor


# The Field constraints are reflected in this tool's advertised schema as well
# as the shared strict semantic request model. This does not alter old tools.
@_readonly_query_tool
def query_context(
    query: Annotated[str, _QueryField(min_length=1)],
    retrieval_max_bytes: Annotated[int, _QueryField(ge=0, le=16384)] = 8192,
    top_k: Annotated[int, _QueryField(ge=1, le=10)] = 6,
    evaluation_time: str | None = None,
    include_handoff: bool = False,
    evidence_session_id: Annotated[str | None, _QueryField(min_length=1)] = None,
    handoff_selection: Literal["query_candidates", "explicit_selected"] = "query_candidates",
    evidence_ids: Annotated[list[str] | None, _QueryField(max_length=12)] = None,
    handoff_max_bytes: Annotated[int, _QueryField(ge=0, le=16384)] = 0,
    action: str = "",
) -> str:
    """Prepare current stored-source context, optionally adding retained handoff.

    Source and handoff byte caps are independent additional UTF-8 envelope
    budgets. Server configuration binds project/client; tool arguments cannot
    override either. Prepared context is not delivery, use or action permission.
    """
    from .query_context import QueryContextRequest, open_query_store, prepare_query_context
    store = None
    try:
        config, project, descriptor = _query_binding()
        request = QueryContextRequest(query=query, project_path=project, client_scope=descriptor,
            retrieval_max_bytes=retrieval_max_bytes, top_k=top_k, evaluation_time=evaluation_time,
            include_handoff=include_handoff, evidence_session_id=evidence_session_id,
            handoff_selection=handoff_selection, evidence_ids=evidence_ids,
            handoff_max_bytes=handoff_max_bytes, action=action)
        store = open_query_store(config)
        arguments = {key: getattr(request, key) for key in QueryContextRequest.model_fields}
        return _json(prepare_query_context(store, **arguments))
    except (ValueError, sqlite3.Error):
        raise ValueError("Query context is unavailable") from None
    finally:
        if store is not None:
            store.close()


@_readonly_query_tool(refusal="Candidate replay is unavailable")
def candidate_replay(
    candidate_id: str,
    target_node_id: str,
    evidence_node_ids: Annotated[list[str], _QueryField(min_length=1, max_length=12)],
    evaluation_time: str,
    replay_id: str,
    expected_receipt_sha256: str | None = None,
    evidence_session_id: str | None = None,
    evidence_ids: Annotated[list[str] | None, _QueryField(min_length=1, max_length=12)] = None,
) -> str:
    """Compare one pending capture against exact IDs at an explicit RFC 3339 time.

    The shadow receipt has no authority and cannot be used for candidate_accept.
    """
    from .proposal_replay import replay_selected, replay_wire

    try:
        config, project = _query_host()
        return replay_wire(replay_selected(
            config, project_path=project,
            candidate_id=candidate_id, target_node_id=target_node_id,
            evidence_node_ids=evidence_node_ids, evaluation_time=evaluation_time,
            replay_id=replay_id, expected_receipt_sha256=expected_receipt_sha256,
            evidence_session_id=evidence_session_id, evidence_ids=evidence_ids,
        ))
    except evidence_manifest._HOST_ERRORS:
        raise ValueError("Candidate replay is unavailable") from None


@_readonly_query_tool(refusal="Evidence manifest is unavailable")
def context_evidence_manifest(
    evidence_session_id: evidence_manifest.EvidenceSessionID,
    evidence_ids: evidence_manifest.EvidenceIDs,
    manifest_max_bytes: evidence_manifest.ManifestBytes = 4096,
) -> str:
    """Check selected lowercase evidence UUIDs for one original session.

    Only complete covers the requested set. The server binds the project and
    client. The local commitments convey no permission, authority or content.
    """
    try:
        config, project, descriptor = _query_binding()
        return evidence_manifest._configured_manifest(
            config, project_path=project, client_scope=descriptor,
            evidence_session_id=evidence_session_id, evidence_ids=evidence_ids,
            manifest_max_bytes=manifest_max_bytes)
    except evidence_manifest._HOST_ERRORS:
        raise ValueError("Evidence manifest is unavailable") from None


@_tool()
def evidence_snapshot(node_id: str) -> str:
    """Read selected-graph source bytes and metadata digests for explicit capture."""
    from .evidence import source_snapshot
    store, _ = _get_store()
    try:
        return _json(source_snapshot(store, node_id, project_path=_mcp_project_path()))
    except (ValueError, KeyError, UnicodeError) as error:
        return _json({"error": str(error)})


@_tool()
def evidence_retain(session_id: str, node_id: str, expected_source_sha256: str,
                    expected_metadata_sha256: str, start_byte: int, end_byte: int,
                    operation_id: str, cue: str = "", kind: str = "evidence",
                    action: str = "") -> str:
    """Persist an exact UTF-8 span; stored receipt does not attest delivery or use."""
    from .evidence import retain_evidence, _selected_ref
    from .sessions import normalize_project_path
    store, _ = _get_store()
    project = normalize_project_path(_mcp_project_path())
    try:
        return _json(retain_evidence(
            store, session_id=session_id, project_path=project,
            source_ref=_selected_ref(store, node_id, project),
            expected_source_sha256=expected_source_sha256,
            expected_metadata_sha256=expected_metadata_sha256,
            start_byte=start_byte, end_byte=end_byte, operation_id=operation_id,
            cue=cue, kind=kind, action=action,
        ))
    except (ValueError, KeyError, UnicodeError) as error:
        return _json({"error": str(error)})


@_tool()
def evidence_inspect(session_id: str) -> str:
    """Read historical captures and recompute current source admission."""
    from .evidence import inspect_evidence
    store, _ = _get_store()
    try:
        return _json(inspect_evidence(store, session_id=session_id,
                                      project_path=_mcp_project_path()))
    except (ValueError, KeyError, UnicodeError) as error:
        return _json({"error": str(error)})


@_tool()
def evidence_project(session_id: str, action: str = "", max_aux_bytes: int = 4096) -> str:
    """Prepare escaped current context under an additional exact byte ceiling."""
    from .evidence import project_evidence
    store, _ = _get_store()
    try:
        return _json(project_evidence(store, session_id=session_id,
                                      project_path=_mcp_project_path(),
                                      action=action, max_aux_bytes=max_aux_bytes))
    except (ValueError, KeyError, UnicodeError) as error:
        return _json({"error": str(error)})


@_tool()
def tag_resume(name: str = "", tokens: int = 1500, include_evidence: bool = False,
               evidence_session_id: str | None = None, evidence_max_bytes: int = 4096,
               evidence_action: str = "") -> str:
    """Resume a session tag — get full context for continuing work.

    Args:
        name: Tag name to resume (shows active/paused tags if empty).
        tokens: Exact UTF-8 byte budget for the resume block. The argument name
            is retained for compatibility; provider-token guarantees require a
            direct library caller to supply that provider's exact counter.
        include_evidence: Append explicit source-bound evidence (default false).
        evidence_session_id: Stable session ID matching this tag and project.
        evidence_max_bytes: Additional evidence UTF-8 ceiling, separate from tokens.
        evidence_action: Exact advisory prerequisite action key.
    """
    store, _ = _get_store()
    from .sessions import format_resume_context, list_tags, resume_tag

    project_path = _mcp_project_path()

    if not name:
        tags = list_tags(
            store, status="active", project_path=project_path, limit=5
        )
        tags += list_tags(
            store, status="paused", project_path=project_path, limit=5
        )
        if not tags:
            return "No active or paused session tags."
        lines = ["Available session tags:\n"]
        for t in tags:
            extra = t.get("extra") or {}
            lines.append(f"  [{extra.get('session_status', '?')}] "
                         f"{extra.get('tag', t['title'])}: "
                         f"{extra.get('current_focus', '')[:60]}")
        return "\n".join(lines)

    try:
        if include_evidence:
            format_resume_context(
                store, name, max_tokens=0, project_path=project_path,
                include_evidence=True, evidence_session_id=evidence_session_id,
                evidence_max_bytes=evidence_max_bytes, evidence_action=evidence_action,
            )
        resume_tag(store, name, project_path=project_path)
        return format_resume_context(
            store,
            name,
            max_tokens=tokens,
            evaluation_time=operation_now(),
            project_path=project_path,
            include_evidence=include_evidence,
            evidence_session_id=evidence_session_id,
            evidence_max_bytes=evidence_max_bytes, evidence_action=evidence_action,
        )
    except ValueError as e:
        return f"Error: {e}"


# ── Tasks ─────────────────────────────────────────────────────────────


@_tool()
def task_add(text: str, priority: int = 3, due: str = "",
             scope: str = "contextual", link_to: str = "",
             effort: str = "", project_path: str = "", session_id: str = "",
             graph: str = "", source_refs: str = "") -> str:
    """Add a task to the knowledge graph.

    Tasks are graph-connected -- link them to concepts, projects, or other
    nodes so they surface contextually when you're working in related areas.
    Use link_to to connect tasks to existing graph nodes by ID or title.

    Args:
        text: Task title/description.
        priority: 1=urgent 2=high 3=normal 4=low 5=someday.
        due: Optional due date ('tomorrow', '2026-03-15', 'in 3 days').
        scope: 'global' (always visible) or 'contextual' (surfaces by proximity).
        link_to: Comma-separated node IDs or titles to link this task to.
        effort: Optional effort estimate (small, medium, large).
        project_path: Explicit repository path overrides the inferred association.
            When omitted, a contextual task routed to the global graph from
            an implicitly selected project is bound to that selected project
            (not the MCP process cwd). Other creation keeps legacy behavior.
        session_id: Optional host conversation ID for contextual reminders.
        graph: project (selected graph) or global (configured outer graph).
        source_refs: Comma-separated graph-qualified evidence IDs. A global
            source routes this task to the global graph.
    """
    try:
        store, _, graph = _derived_write_store(
            graph, source_refs, link_to)
        evidence_refs = _durable_source_refs(source_refs)
        refs = [ref.strip() for ref in link_to.split(",") if ref.strip()]
        links = _validated_link_targets(store, graph, refs)
    except ValueError as exc:
        return f"Could not create task: {exc}"
    from .tasks import create_task
    task_project_path = project_path or None
    if (task_project_path is None and scope == "contextual" and graph == "global"
            and _graph_aware_session()):
        _, selected_config = _get_store()
        task_project_path = str(selected_config._project_path)
    try:
        task_id = create_task(
            store, text, priority=priority, due=due or None, scope=scope,
            effort=effort or None, link_to=links or None,
            project_path=task_project_path, session_id=session_id or None,
            source_refs=evidence_refs or None,
        )
    except ValueError as exc:
        return f"Could not create task: {exc}"
    node = store.get_node(task_id)
    extra = node.get("extra", {}) if node else {}
    p_label = {1: "urgent", 2: "high", 3: "normal", 4: "low", 5: "someday"}.get(
        extra.get("priority", 3), "normal")
    due_info = f", due: {extra.get('due', '')}" if extra.get("due") else ""
    display_id = _display_ref(graph, task_id)
    return f"Created task: {display_id} [{p_label}]{due_info} — {text}"


@_tool()
def task_list(status: str = "open", scope: str = "",
              priority: str = "", project_path: str = "", limit: int = 20,
              graph: str = "auto") -> str:
    """List tasks, optionally filtered.

    With an implicitly selected project graph, also includes relevant tasks
    from the configured global graph and returns qualified IDs.

    Args:
        status: Filter: open, in_progress, done, all. Default: open.
        scope: Filter: global, contextual, or empty for both.
        priority: Max priority level to show (1-5). Empty for all.
        project_path: Optional explicit project filter.
        limit: Maximum number of matching tasks to return.
        graph: auto (selected project plus relevant outer tasks), project
            (selected store only), or global (configured outer store only).
            This is independent of task scope.
    """
    store, config = _get_store()
    from .tasks import format_task_list, list_tasks, task_sort_key
    max_pri = None
    if priority:
        try:
            max_pri = int(priority)
        except ValueError:
            pass
    from .project_store import is_project_store
    local_project = str(config._project_path) if config._project_path else ""
    default_project = (graph == "auto" and not project_path and scope != "global"
                       and not config.active_profile and bool(local_project)
                       and is_project_store(store, local_project))
    max_rows = max(1, min(limit, 500))
    tasks = []
    try:
        with _selected_read_stores(graph) as (selected, home):
            if selected is not None:
                tasks = list_tasks(
                    selected, status=status, scope=scope or None,
                    project_path=project_path or (local_project if default_project else None),
                    max_priority=max_pri, limit=None if default_project else max_rows)
                if default_project:
                    tasks = [task for task in tasks
                             if not (task.get("extra") or {}).get("project_path")
                             or Path(task["extra"]["project_path"]).resolve()
                             == Path(local_project).resolve()]
                tasks = [_task_with_graph_ref(selected, task, "project") for task in tasks]
            if home is not None:
                home_tasks = list_tasks(
                    home, status=status, scope=scope or None,
                    project_path=(project_path or None) if graph == "global" else None,
                    max_priority=max_pri, limit=None if graph == "auto" else max_rows)
                if graph == "auto":
                    target = Path(project_path or local_project).resolve()
                    for task in home_tasks:
                        extra = task.get("extra") or {}
                        task_project = extra.get("project_path")
                        task_root = Path(task_project).resolve() if task_project else None
                        if (extra.get("scope") == "global" or task_root
                                and (task_root == target or task_root in target.parents)):
                            tasks.append(_task_with_graph_ref(home, task, "global"))
                    tasks.sort(key=task_sort_key)
                else:
                    tasks = [_task_with_graph_ref(home, task, "global") for task in home_tasks]
    except ValueError as exc:
        return f"Error: {exc}"
    tasks = tasks[:max_rows]
    if not tasks:
        return "No tasks found."
    return format_task_list(tasks)


@_tool()
def task_done(id: str, agent: str = "", force: bool = False) -> str:
    """Mark a task as completed.

    Args:
        id: Task node ID.
        agent: Agent completing it (default: resolved agent id). Another
            agent's live claim refuses the change unless force is true.
        force: Complete even though another agent holds a live claim.
    """
    try:
        store, _, task_id, graph = _routed_ref(id, write=True)
    except ValueError as exc:
        return f"Error: {exc}"
    from .tasks import TaskClaimedError, complete_task
    try:
        result = complete_task(store, task_id, actor=_default_agent(agent), force=force)
    except TaskClaimedError as exc:
        return f"Error: {exc.code}: {exc}"
    if result:
        return (f"Completed: {result['title']} "
                f"({_display_ref(graph, result['id'], incoming_ref=id)})")
    return f"Task not found: {id}"


@_tool()
def task_claim(id: str, agent: str = "", ttl_minutes: int = 120,
               note: str = "", force: bool = False) -> str:
    """Claim a task for an agent with an expiry.

    Args:
        id: Task node ID.
        agent: Agent/sub-agent name claiming the task (default: resolved agent id).
        ttl_minutes: Claim TTL. Expired claims can be taken over.
        note: Optional claim note.
        force: Override an existing unexpired claim.
    """
    try:
        store, _, task_id, graph = _routed_ref(id, write=True)
    except ValueError as exc:
        return f"Error: {exc}"
    from .tasks import claim_task
    try:
        result = claim_task(
            store, task_id, _default_agent(agent),
            ttl_minutes=ttl_minutes,
            note=note,
            force=force,
        )
    except ValueError as e:
        return f"Could not claim task: {e}"
    if not result:
        return f"Task not found: {id}"
    claim = (result.get("extra") or {}).get("claim") or {}
    return (
        f"Claimed task: {result['title']} "
        f"({_display_ref(graph, result['id'], incoming_ref=id)}) by {claim.get('agent')} "
        f"until {claim.get('expires_at')}"
    )


@_tool()
def task_release(id: str, agent: str = "", force: bool = False) -> str:
    """Release a task claim.

    Args:
        id: Task node ID.
        agent: Agent name. Required to match the claim unless force is true.
        force: Release even if the agent does not match.
    """
    try:
        store, _, task_id, graph = _routed_ref(id, write=True)
    except ValueError as exc:
        return f"Error: {exc}"
    from .tasks import release_task_claim
    try:
        result = release_task_claim(store, task_id, agent=_default_agent(agent), force=force)
    except ValueError as e:
        return f"Could not release task claim: {e}"
    if not result:
        return f"Task not found: {id}"
    return (f"Released task claim: {result['title']} "
            f"({_display_ref(graph, result['id'], incoming_ref=id)})")


@_tool()
def task_copy(messages: list[dict], project_path: str = "") -> dict:
    """Keep labelled copies of tasks that another tool plans, to read only.

    The planner alone claims, changes and finishes these tasks, so Kindex refuses
    to do so on a copy. The highest version wins and a repeat changes nothing.

    Args:
        messages: planned-task/1 messages, as the planner wrote them.
        project_path: Repository the copies belong to. Defaults to the selected project.
    """
    from .privacy import safe_error
    from .task_service import task_record
    from .tasks import keep_copy
    store, config = _get_store()
    project = project_path or str(config._project_path or "") or None
    try:
        kept = [keep_copy(store, message, project_path=project) for message in messages]
    except ValueError as exc:
        return {"ok": False, "error": {"code": "invalid_argument", "message": safe_error(exc)}}
    return {"ok": True, "tasks": [task_record(node) for node in kept]}


@_tool()
def task_get(id: str) -> dict:
    """Get a complete structured durable task by its exact graph ID."""
    from .tasks import get_task
    from .task_service import task_record
    try:
        store, _, task_id, graph = _routed_ref(id)
    except ValueError as exc:
        return {"ok": False, "error": {"code": "graph_unavailable", "message": str(exc)}}
    try:
        node = get_task(store, task_id)
        state = _state(store, node, graph, id)[0] if node else ""
    finally:
        if graph == "global":
            store.close()
    record = task_record(node) if node else None
    record = _display_task_record(record, graph, incoming_ref=id)
    return {"ok": True, "task": record, "state": state} if node else {
        "ok": False, "error": {"code": "not_found", "message": "Task not found"}}


@_tool()
def task_update(id: str, title: str | None = None, content: str | None = None,
                status: str | None = None, priority: int | None = None,
                due: str | None = None, owner: str | None = None,
                dependencies: list[str] | None = None,
                expected_version: int | None = None,
                agent: str = "", force: bool = False) -> dict:
    """Update task fields; omitted fields stay unchanged. Empty due clears it.

    expected_version provides compare-and-swap protection against concurrent edits.
    A status change that ends another agent's live claim is refused unless
    force is true; agent defaults to the resolved agent id.
    Use task_execute for explicit host scope and durable operation replay.
    """
    from .tasks import update_task
    from .task_service import task_record
    from .privacy import safe_error
    try:
        store, _, task_id, graph = _routed_ref(id, write=True)
    except ValueError as exc:
        return {"ok": False, "error": {"code": "graph_unavailable", "message": str(exc)}}
    try:
        qualified_deps = [_split_graph_ref(dep) for dep in dependencies] if dependencies else []
    except ValueError as exc:
        return {"ok": False, "error": {"code": "graph_unavailable", "message": str(exc)}}
    if any(source and source[0] != graph for source in qualified_deps):
        return {"ok": False, "error": {"code": "cross_graph_dependency",
                                      "message": "Task dependencies must be in one graph"}}
    if dependencies:
        try:
            dependencies = _validated_link_targets(store, graph, dependencies)
        except ValueError as exc:
            return {"ok": False, "error": {"code": "invalid_argument",
                                          "message": safe_error(exc)}}
    fields = {key: value for key, value in {
        "title": title, "content": content, "task_status": status,
        "priority": priority, "due": due, "owner": owner,
        "dependencies": dependencies, "expected_version": expected_version,
    }.items() if value is not None}
    try:
        node = update_task(store, task_id, actor=_default_agent(agent), force=force, **fields)
    except ValueError as exc:
        return {"ok": False, "error": {"code": getattr(exc, "code", "invalid_argument"),
                                       "message": safe_error(exc)}}
    record = task_record(node) if node else None
    record = _display_task_record(record, graph, incoming_ref=id)
    return {"ok": True, "task": record} if node else {
        "ok": False, "error": {"code": "not_found", "message": "Task not found"}}


@_tool()
def task_cancel(id: str, expected_version: int | None = None,
                agent: str = "", force: bool = False) -> dict:
    """Cancel a task without deleting its durable record or history."""
    return task_update(id, status="cancelled", expected_version=expected_version,
                       agent=agent, force=force)


@_tool()
def task_execute(operation: str, arguments: dict, project_path: str,
                 session_id: str, profile: str = "", agent: str = "",
                 include_global: bool = False) -> dict:
    """Scoped typed task operation for host adapters, including durable retries.

    Mutations require arguments.operation_id; update accepts expected_version.
    Operations: create/get/list/update/complete/cancel/claim/release/reconcile.
    Explicit project/session scope comes from the caller, never the MCP cwd.
    """
    import subprocess

    from .integrations import open_project_store, execute_task, project_scope
    from .privacy import safe_error
    from .store import ProfileMismatchError, SchemaMigrationError, UnsupportedSchemaVersionError

    # Every refusal is a result in the documented {ok, error} shape; one that
    # escaped became an MCP isError text the adapter could not parse.
    def refused(error: BaseException, default_code: str) -> dict:
        return {"ok": False, "error": {"code": getattr(error, "code", default_code),
                                       "message": safe_error(error)}}

    if include_global:
        return {"ok": False, "error": {"code": "invalid_scope", "message": "Modern task_execute is repo-local; use explicit legacy task tools for global tasks"}}
    store_errors = (ProfileMismatchError, UnsupportedSchemaVersionError,
                    SchemaMigrationError, OSError, sqlite3.Error,
                    subprocess.CalledProcessError, subprocess.TimeoutExpired)
    # The repo-local lane never needs the legacy store; resolving the agent
    # through it made one unreadable home scope fail every task call.
    requested = {
        "project_path": project_path, "session_id": session_id, "profile": profile,
        "include_global": include_global,
    }
    try:
        resolved_agent = _agent_without_legacy_store(agent)
        if resolved_agent:
            requested["agent"] = resolved_agent
        scope = project_scope(requested)
        store = open_project_store(scope)
    except ValueError as error:
        return refused(error, "invalid_scope")
    except store_errors as error:
        return refused(error, "store_unavailable")
    try:
        return execute_task(store, operation, arguments, scope, source_tool="kindex.task_execute")
    except ValueError as error:
        return refused(error, "invalid_request")
    except store_errors as error:
        return refused(error, "store_unavailable")
    finally:
        store.close()


# ── Coordination ─────────────────────────────────────────────────────


@_tool()
def coord_start(name: str, task_id: str = "", agent: str = "",
                ttl_minutes: int = 240) -> str:
    """Start a short-lived coordination conversation.

    Args:
        name: Conversation name.
        task_id: Optional related task ID.
        agent: Agent creating the conversation (default: resolved agent id).
        ttl_minutes: Conversation TTL. Expired conversations are cleaned up.
    """
    store, _ = _get_store()
    from .coordination import create_conversation
    try:
        related_task = None
        if task_id:
            related_task = _validated_link_targets(store, "project", [task_id])[0]
            if store.peek_node(related_task)["type"] != "task":
                raise ValueError(f"Related node {task_id} is not a task")
        conv_id = create_conversation(
            store,
            name,
            task_id=related_task,
            ttl_minutes=ttl_minutes,
            created_by=_default_agent(agent),
        )
    except ValueError as e:
        return f"Could not start coordination conversation: {e}"
    return f"Started coordination conversation: {conv_id} ({name})"


@_tool()
def coord_join(name: str, agent: str = "") -> str:
    """Join a coordination conversation as a member.

    Members get read cursors (unread tracking) and receive standing inject
    messages in their session context. Idempotent.

    Args:
        name: Conversation ID or name.
        agent: Joining agent name (default: resolved agent id).
    """
    store, _ = _get_store()
    from .coordination import join_conversation
    try:
        member = join_conversation(store, name, _default_agent(agent))
    except ValueError as e:
        return f"Could not join conversation: {e}"
    return f"Joined {name} as {member['agent']}"


@_tool()
def coord_post(conversation: str, agent: str = "", message: str = "",
               to: str = "") -> str:
    """Post a message to a coordination conversation.

    Args:
        conversation: Conversation ID or name.
        agent: Posting agent name (default: resolved agent id).
        message: Message body.
        to: Optional target agent — message is delivered (unread counts,
            injection) only to them; broadcast when empty.
    """
    store, _ = _get_store()
    from .coordination import post_message
    try:
        msg = post_message(store, conversation, _default_agent(agent), message,
                           to=to or None)
    except ValueError as e:
        return f"Could not post coordination message: {e}"
    return f"Posted coordination message #{msg['id']} to {conversation}"


@_tool()
def coord_read(conversation: str, since_id: int | None = None, limit: int = 50,
               agent: str = "") -> str:
    """Read messages from a coordination conversation.

    Without since_id, reads from the agent's member cursor and advances it
    (unread tracking).

    Args:
        conversation: Conversation ID or name.
        since_id: Only return messages with a higher id (0 for all); leaves
            the read cursor unchanged.
        limit: Maximum messages to return.
        agent: Reading agent name (default: resolved agent id).
    """
    store, _ = _get_store()
    from .coordination import format_messages, read_messages
    try:
        payload = read_messages(store, conversation, since_id=since_id,
                                limit=limit, agent=_default_agent(agent))
    except ValueError as e:
        return f"Could not read coordination conversation: {e}"
    return format_messages(payload)


@_tool()
def coord_attach(name: str, node_id: str) -> str:
    """Attach a graph node to a conversation as a shared resource.

    Attached resources surface in members' contexts when locked, so agents
    see who holds what.

    Args:
        name: Conversation ID or name.
        node_id: Node ID or title to attach.
    """
    try:
        store, _, raw_id, graph = _routed_ref(node_id, write=True)
    except ValueError as exc:
        return f"Error: {exc}"
    if graph == "global":
        return "Error: cross-graph coordination attachments are not supported"
    from .coordination import attach_resource
    node, error = _node_for_write(store, raw_id)
    if error:
        return error
    try:
        resources = attach_resource(store, name,
                                    node["id"] if node else raw_id)
    except ValueError as e:
        return f"Could not attach resource: {e}"
    return f"Attached. Resources on {name}: {', '.join(resources)}"


@_tool()
def coord_inject(name: str, action: str = "list", text: str = "",
                 to: str = "", message_id: int = 0, agent: str = "") -> str:
    """Manage standing inject messages on a coordination conversation.

    Inject messages are pushed into member agents' session context by the
    prime/prompt hooks until cleared or expired. Only the conversation's
    creator or members may set or clear them, and only the creator may clear
    another agent's message.

    Args:
        name: Conversation ID or name.
        action: set, clear, or list.
        text: Message text (for set).
        to: Optional target agent (for set); broadcast when empty.
        message_id: Specific inject message id to clear (0 = clear all you may).
        agent: Acting agent name (default: resolved agent id).
    """
    store, _ = _get_store()
    from .coordination import (
        clear_inject_messages,
        list_inject_messages,
        set_inject_message,
    )
    try:
        if action == "set":
            entry = set_inject_message(store, name, text, _default_agent(agent),
                                       to=to or None, authorize=True)
            target = f" -> {entry['to']}" if entry.get("to") else ""
            return f"Set inject message #{entry['id']}{target} on {name}"
        if action == "clear":
            count = clear_inject_messages(
                store, name, message_id=message_id or None,
                actor=_default_agent(agent))
            return f"Cleared {count} inject message(s) on {name}"
        if action == "list":
            msgs = list_inject_messages(store, name)
            if not msgs:
                return f"No inject messages on {name}."
            lines = [f"Inject messages on {name}:"]
            for m in msgs:
                target = f" -> {m['to']}" if m.get("to") else ""
                lines.append(f"  #{m.get('id')} {m.get('created_at')} "
                             f"{m.get('set_by')}{target}: {m.get('text')}")
            return "\n".join(lines)
    except ValueError as e:
        return f"Could not manage inject messages: {e}"
    return f"Unknown inject action: {action} (use set, clear, or list)"


@_tool()
def coord_list(status: str = "active", task_id: str = "") -> str:
    """List coordination conversations.

    Args:
        status: active, ended, or all.
        task_id: Optional related task ID filter.
    """
    store, _ = _get_store()
    from .coordination import format_conversations, list_conversations
    conversations = list_conversations(
        store,
        status=status,
        task_id=task_id or None,
    )
    return format_conversations(conversations)


@_tool()
def coord_end(conversation: str, summary: str = "", agent: str = "") -> str:
    """End a coordination conversation and clear transient messages.

    Only the conversation's creator or members may end it while it is live.

    Args:
        conversation: Conversation ID or name.
        summary: Optional retained summary.
        agent: Ending agent name (default: resolved agent id).
    """
    store, _ = _get_store()
    from .coordination import end_conversation
    try:
        result = end_conversation(store, conversation, summary=summary,
                                  actor=_default_agent(agent))
    except ValueError as e:
        return f"Could not end coordination conversation: {e}"
    if not result:
        return f"Conversation not found: {conversation}"
    return f"Ended coordination conversation: {conversation}"


# ── Locks ────────────────────────────────────────────────────────────


@_tool()
def lock_acquire(node_id: str, ttl_minutes: int = 60, note: str = "",
                 force: bool = False) -> str:
    """Acquire an advisory lock on a node for the current agent.

    Locks are advisory: they signal "I am working on this" to other agents
    (edit refusal, collab context). Expired locks never block anyone.

    Args:
        node_id: Node ID or title to lock.
        ttl_minutes: Lock TTL. Re-acquiring refreshes it.
        note: Why the node is locked.
        force: Take over a foreign unexpired lock.
    """
    try:
        store, _, raw_id, graph = _routed_ref(node_id, write=True)
    except ValueError as exc:
        return f"Error: {exc}"
    from .locks import lock_node
    from .store import LockHeldError
    node, error = _node_for_write(store, raw_id)
    if error:
        return error
    if not node:
        return f"Node not found: {node_id}"
    try:
        lock = lock_node(store, node["id"], _default_agent(),
                         ttl_minutes=ttl_minutes, note=note, force=force)
    except (LockHeldError, ValueError) as e:
        return f"Could not lock node: {e}"
    display_id = _display_ref(graph, node["id"], incoming_ref=node_id)
    return (f"Locked {node['title']} ({display_id}) for {lock['agent']} "
            f"until {lock['expires_at']}")


@_tool()
def lock_release(node_id: str, force: bool = False) -> str:
    """Release an advisory lock held on a node.

    Args:
        node_id: Node ID or title to unlock.
        force: Clear a lock held by another agent.
    """
    try:
        store, _, raw_id, graph = _routed_ref(node_id, write=True)
    except ValueError as exc:
        return f"Error: {exc}"
    from .locks import unlock_node
    from .store import LockHeldError
    node, error = _node_for_write(store, raw_id)
    if error:
        return error
    if not node:
        return f"Node not found: {node_id}"
    try:
        cleared = unlock_node(store, node["id"], _default_agent(), force=force)
    except LockHeldError as e:
        return f"Could not unlock node: {e}"
    display_id = _display_ref(graph, node["id"], incoming_ref=node_id)
    if cleared:
        return f"Unlocked {node['title']} ({display_id})"
    return f"No lock on {node['title']} ({display_id})"


# ── Watches ──────────────────────────────────────────────────────────


@_tool()
def watch_add(text: str, owner: str = "", expires: str = "",
              link_to: str = "", graph: str = "",
              source_refs: str = "") -> str:
    """Create a watch node for something needing periodic attention.

    Watches surface in every session's context. Use for:
    - Flaky tests, unstable APIs, known tech debt
    - Pending decisions, things to revisit
    - Anything Claude should keep an eye on

    Args:
        text: What to watch (becomes the node title).
        owner: Who owns this watch (person or team).
        expires: When this watch expires (YYYY-MM-DD). Auto-archived after expiry.
        link_to: Comma-separated node IDs/titles to link this watch to.
        graph: project (selected graph) or global (configured outer graph).
        source_refs: Comma-separated graph-qualified evidence IDs. A global
            source routes this watch to the global graph.
    """
    refs = [ref.strip() for ref in link_to.split(",") if ref.strip()]
    try:
        store, _, graph = _derived_write_store(graph, source_refs, link_to)
        evidence_refs = _durable_source_refs(source_refs)
        targets = _validated_link_targets(store, graph, refs)
    except ValueError as exc:
        return f"Error: {exc}"

    extra = {"watch_status": "active"}
    if evidence_refs:
        extra["source_refs"] = evidence_refs
    if owner:
        extra["owner"] = owner
    if expires:
        extra["expires"] = expires

    domains = []
    project_path = _mcp_project_path()
    if project_path:
        extra["project_path"] = project_path

    nid = store.add_node(
        title=text,
        content="",
        node_type="watch",
        domains=domains,
        prov_activity="mcp-watch-add",
        extra=extra,
    )

    for target_id in targets:
        store.add_edge(nid, target_id, edge_type="relates_to",
                       weight=0.5, provenance="watch context")

    exp = f", expires {expires}" if expires else ""
    own = f", owner: {owner}" if owner else ""
    display_id = _display_ref(graph, nid)
    return f"Watch created: {text} (id={display_id}{exp}{own})"


@_tool()
def watch_list(status: str = "active", graph: str = "auto") -> str:
    """List watch nodes.

    Args:
        status: Filter by status: active (default), archived, all.
        graph: auto (both allowed stores), project, or global.
    """
    try:
        with _selected_read_stores(graph) as (selected, outer):
            sources = _read_sources(selected, outer)

            def fetch(_, store, limit):
                if status == "all":
                    return store.all_nodes(node_type="watch", limit=limit)
                if status == "archived":
                    return store.all_nodes(node_type="watch", status="archived", limit=limit)
                return store.active_watches()[:limit]

            watches = _read_rows(sources, fetch, 50)
            # A watch line prints its own end date.
            marks = [_state(sources[w["_graph_source"]], w, w["_graph_source"], end_date=False)[1]
                     for w in watches]
    except ValueError as exc:
        return f"Error: {exc}"

    if not watches:
        return "No watches found."

    lines = [f"Watches ({len(watches)}):"]
    for w, mark in zip(watches, marks):
        extra = w.get("extra") or {}
        parts = [f"- {w['title']} (id={_display_ref(w['_graph_source'], w['id'])})"]
        if extra.get("owner"):
            parts.append(f"@{extra['owner']}")
        if extra.get("expires"):
            parts.append(f"expires {extra['expires']}")
        lines.append(" ".join(parts) + mark)
    return "\n".join(lines)


@_tool()
def watch_resolve(id: str, reason: str = "") -> str:
    """Resolve/archive a watch node.

    Args:
        id: Watch node ID.
        reason: Why this watch is being resolved.
    """
    try:
        store, _, raw_id, graph = _routed_ref(id, write=True)
    except ValueError as exc:
        return f"Error: {exc}"
    node = store.get_node(raw_id)
    if not node or node.get("type") != "watch":
        return f"Watch not found: {id}"

    def _mutate(extra: dict) -> None:
        extra["resolved_reason"] = reason
        extra["watch_status"] = "resolved"

    # Atomic extra mutation first, then the status/weight flip without
    # passing extra — a concurrent extra writer is never clobbered.
    store.atomic_extra_update(raw_id, _mutate)
    store.update_node(raw_id, status="archived", weight=0.01)
    return (f"Resolved watch: {node['title']} "
            f"({_display_ref(graph, node['id'], incoming_ref=id)})")


# ── Reminders ─────────────────────────────────────────────────────────


@_tool()
def remind_create(text: str, when: str, priority: str = "normal",
                  channels: str = "", action: str = "",
                  instructions: str = "", conversation_id: str = "",
                  scope: str = "chat", wake: str = "",
                  wake_session: str = "", wake_cwd: str = "",
                  wake_model: str = "", wake_agent: str = "",
                  destination: str = "") -> str:
    """Create a reminder with natural language time parsing.

    Args:
        text: What to be reminded about.
        when: When to fire: 'in 30 minutes', 'tomorrow at 3pm', 'every weekday at 9am'.
        priority: Priority level (low, normal, high, urgent).
        channels: Comma-separated notification channels (output, system, slack, email, claude, telegram, terminal).
        action: Shell command to execute when the reminder fires (optional).
        instructions: Natural language instructions for Claude to follow when due (optional).
        conversation_id: Optional chat/session id for scoped hook injection.
        scope: Reminder visibility for hook injection: chat or global.
        destination: Notification output: /dev/null, absolute file/device path, fd:N, or HTTP(S) URL.
        wake: Headless agent: codex, claude, antigravity, cursor, opencode, muse, or grok.
            Resume is not active-session injection; only Codex has an active-writer queue fallback.
        wake_session: Optional host session id to resume; 'last' is resolved to the
            current (or newest Codex) session now, not when the reminder fires.
        wake_cwd: Working directory for the wake run (default: this project).
        wake_model: Optional model override for the wake run.
        wake_agent: Optional OpenCode agent override for the wake run.
    """
    store, config = _get_store()
    from .reminders import create_reminder
    channel_list = [c.strip() for c in channels.split(",") if c.strip()] if channels else None
    if scope == "chat" and not conversation_id:
        try:
            from .attention import resolve_conversation_id
            conversation_id = resolve_conversation_id(fallback_to_cwd=False)
        except Exception:
            conversation_id = ""
    effective_scope = "global" if scope == "global" else ("chat" if conversation_id else "")
    try:
        rid = create_reminder(
            store, text, when,
            priority=priority, channels=channel_list,
            action_command=action,
            action_instructions=instructions,
            wake_client=wake,
            notification_destination=destination,
            wake_session_id=wake_session,
            # The server's own directory is not necessarily the project's.
            wake_cwd=wake_cwd or (_mcp_project_path() if wake else ""),
            wake_model=wake_model,
            wake_agent=wake_agent,
            conversation_id=conversation_id,
            scope=effective_scope,
        )
        r = store.get_reminder(rid)
        action_info = ""
        if wake:
            action_info = f", action: wake:{wake}"
        elif action or instructions:
            action_info = f", action: {'shell' if action and not instructions else 'claude'}"
        return f"Created reminder: {rid} (next due: {r['next_due']}{action_info})"
    except ValueError as e:
        return f"Error: {e}"


@_tool()
def remind_list(status: str = "active", priority: str = "") -> str:
    """List reminders with optional filters.

    Args:
        status: Filter by status (active, snoozed, fired, all).
        priority: Filter by priority (low, normal, high, urgent).
    """
    store, _ = _get_store()
    from .reminders import format_reminder_list
    s = None if status == "all" else status
    p = priority or None
    reminders = store.list_reminders(status=s, priority=p)
    if not reminders:
        return "No reminders found."
    return format_reminder_list(reminders)


@_tool()
def remind_snooze(id: str, duration: str = "") -> str:
    """Snooze a reminder.

    Args:
        id: Reminder ID.
        duration: Snooze duration (e.g. '15m', '1h'). Uses config default if empty.
    """
    store, config = _get_store()
    from .reminders import parse_duration, snooze_reminder
    dur = parse_duration(duration) if duration else None
    try:
        new_time = snooze_reminder(store, id, dur, config)
        return f"Snoozed until: {new_time}"
    except ValueError as e:
        return f"Error: {e}"


@_tool()
def remind_done(id: str) -> str:
    """Mark a reminder as completed.

    Args:
        id: Reminder ID.
    """
    store, _ = _get_store()
    from .reminders import complete_reminder
    try:
        complete_reminder(store, id)
        return f"Completed reminder: {id}"
    except ValueError as e:
        return f"Error: {e}"


@_tool()
def remind_check() -> str:
    """Check for due reminders and fire notifications.

    Runs the reminder check cycle: finds due reminders, sends notifications,
    handles auto-snooze for stale fired reminders.
    """
    store, config = _get_store()
    from .reminders import auto_snooze_stale, check_and_fire
    fired = check_and_fire(store, config)
    snoozed = auto_snooze_stale(store, config)
    if not fired and snoozed == 0:
        return "No due reminders."
    parts = []
    if fired:
        parts.append(f"{len(fired)} reminder(s) fired")
        for r in fired:
            parts.append(f"  - {r['title']} [{r.get('priority', 'normal')}]")
    if snoozed:
        parts.append(f"{snoozed} auto-snoozed")
    return "\n".join(parts)


@_tool()
def remind_exec(id: str) -> str:
    """Manually trigger a reminder's action.

    Args:
        id: Reminder ID.
    """
    store, config = _get_store()
    from .actions import execute_action, has_action
    r = store.get_reminder(id)
    if not r:
        return f"Error: Reminder not found: {id}"
    if not has_action(r):
        return f"Error: Reminder {id} has no action defined."
    from .reminders import settle_after_manual_action
    # Not a person's invocation: a paused (stale) or exhausted action stays
    # parked; only `kin remind exec` from a shell resumes it.
    result = execute_action(store, r, config, manual=False)
    settle_after_manual_action(store, r, result)
    if result.get("status") == "skipped":
        return (f"Action skipped: {result.get('output') or result.get('reason', '')} "
                f"(resume a parked action from a shell: kin remind exec --reminder-id {id})")
    return f"Action {result['status']}: {result.get('output', '')[:500]}"


# ── Modes ─────────────────────────────────────────────────────────────


@_tool()
def mode_activate(name: str, session_context: str = "") -> str:
    """Activate a conversation mode. Returns the priming artifact to inject.

    Modes are state inductions, not instructions. They shift how you think,
    not what you think about. Based on research showing induced understanding
    outperforms direct instruction by 5.4x.

    Built-in modes: collaborate, code, create, research, chat.
    Custom modes can be created with mode_create.

    Args:
        name: Mode name (e.g. 'collaborate', 'code', 'create').
        session_context: Optional prior session context to resume from.
    """
    store, _ = _get_store()
    from .modes import activate_mode
    return activate_mode(store, name, session_context=session_context or None)


@_tool()
def mode_list() -> str:
    """List available conversation modes (built-in and custom)."""
    store, _ = _get_store()
    from .modes import list_modes, format_mode_list, DEFAULT_MODES
    modes = list_modes(store)
    return format_mode_list(modes, defaults=DEFAULT_MODES)


@_tool()
def mode_show(name: str) -> str:
    """Show details of a conversation mode including its primer, boundary, and permissions.

    Args:
        name: Mode name.
    """
    store, _ = _get_store()
    from .modes import get_mode, format_mode_detail, DEFAULT_MODES
    from .trust import with_state
    mode = get_mode(store, name)
    [mode] = with_state(store, [mode]) if mode else [None]
    default = DEFAULT_MODES.get(name) if not mode else None
    return format_mode_detail(name, mode=mode, default=default)


@_tool()
def mode_create(name: str, primer: str, boundary: str, permissions: str,
                description: str = "", link_to: str = "") -> str:
    """Create a custom conversation mode from a primer, boundary, and permissions.

    A primer is a state induction (~80 words) that establishes how to think.
    A boundary defines what quality means for this mode.
    Permissions state what's explicitly allowed (tangents, pushback, etc).

    Args:
        name: Mode name (short, lowercase, no spaces).
        primer: The mode-setting passage. Under 80 words. Not instructions.
        boundary: 2-3 sentences defining output quality for this mode.
        permissions: What's explicitly permitted to keep the conversation alive.
        description: Optional one-line description.
        link_to: Comma-separated node IDs/titles to link this mode to.
    """
    store, _ = _get_store()
    from .modes import create_mode
    refs = [ref.strip() for ref in link_to.split(",") if ref.strip()]
    try:
        links = _validated_link_targets(store, "project", refs)
        mode_id = create_mode(
            store, name,
            primer=primer,
            boundary=boundary,
            permissions=permissions,
            description=description,
            link_to=links or None,
        )
    except ValueError as exc:
        return f"Could not create mode: {exc}"
    return f"Created mode: {name} ({mode_id})"


@_tool()
def mode_export(name: str) -> str:
    """Export a mode as a portable, PII-free artifact (JSON).

    Args:
        name: Mode name to export.
    """
    store, _ = _get_store()
    from .modes import export_mode
    import json
    artifact = export_mode(store, name)
    if not artifact:
        return f"Mode not found: {name}"
    return json.dumps(artifact, indent=2)


@_tool()
def mode_import(artifact_json: str) -> str:
    """Import a mode from a portable artifact (JSON string).

    Args:
        artifact_json: JSON string of the mode artifact.
    """
    store, _ = _get_store()
    from .modes import import_mode
    import json
    try:
        artifact = json.loads(artifact_json)
    except json.JSONDecodeError as e:
        return f"Invalid JSON: {e}"
    try:
        mode_id = import_mode(store, artifact)
        return f"Imported mode: {artifact.get('name', '?')} ({mode_id})"
    except ValueError as e:
        return f"Error: {e}"


@_tool()
def mode_seed() -> str:
    """Seed the default conversation modes into the graph. Idempotent."""
    store, _ = _get_store()
    from .modes import seed_defaults
    created = seed_defaults(store)
    if created:
        return f"Seeded {len(created)} modes: {', '.join(created)}"
    return "All default modes already exist."


# ── Entry point ───────────────────────────────────────────────────────


for _name in NOTE_WRITE_TOOLS:
    refuse_unknown_fields(mcp, _name)


def main():
    """Run the Kindex MCP server (stdio transport)."""
    mcp.run()


if __name__ == "__main__":
    main()
