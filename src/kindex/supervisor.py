"""Shared advisory lookback for coding hosts; execution is owned by sim.py."""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

from .privacy import redact, redact_text, safe_error


def record_health(scope, kind: str, **details) -> bool:
    """Health telemetry is evidence only and may never break host execution.

    Returns whether the event is settled (recorded, or recording is off). A
    failure is left in the degraded ledger: it used to vanish, and a broken
    health store silently zeroed every hook, use and review record."""
    if not isinstance(scope, dict):
        return True
    try:
        from .supervisor_health import record_automatic
        record_automatic(scope, kind, details)
        return True
    except Exception as error:
        try:
            from .config import record_degraded
            record_degraded("health", error)
        except Exception:
            pass
        return False


def session_key(scope: dict) -> str:
    sid = scope.get("session_id")
    if not isinstance(sid, str) or not sid.strip() or len(sid) > 200:
        raise ValueError("Supervisor requires an explicit session_id; no shared fallback")
    project = scope.get("project_path")
    if not isinstance(project, str) or not Path(project).is_absolute():
        raise ValueError("Supervisor requires an explicit absolute project_path")
    return "supervisor:" + hashlib.sha256(json.dumps(
        [str(Path(project).resolve()), scope.get("agent", ""), sid]).encode()).hexdigest()


class SupervisorLockBusy(BlockingIOError):
    """A hook exhausted its shared advisory-lock acquisition allowance."""


_hook_lock_state = threading.local()


@contextmanager
def store_lock(store, name: str, *, blocking: bool = True, timeout: float | None = None):
    """Workers keep single-owner locks; hooks may bound acquisition time.

    Hook-only reentrancy is tied to the actual canonical file, thread and PID.
    It permits enqueue's nested queue lock without bypassing another process.
    """
    store.config.data_path.mkdir(parents=True, exist_ok=True)
    path = store.config.data_path / (".supervisor-" + name + ".lock")
    key = (os.getpid(), str(path.resolve()))
    held = getattr(_hook_lock_state, "held", None)
    if held is not None and key in held:
        yield
        return
    fd = os.open(path, os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0), 0o600)
    try:
        if timeout is None or not blocking:
            fcntl.flock(fd, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        else:
            deadline = time.monotonic() + max(0, timeout)
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError as error:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise SupervisorLockBusy("supervisor lock busy") from error
                    time.sleep(min(0.001, remaining))
        if held is not None:
            held.add(key)
        try:
            yield
        finally:
            if held is not None:
                held.discard(key)
    finally:
        os.close(fd)


@contextmanager
def _hook_state_locks(store, conversation: str, timeout: float = 0.05):
    # Both locks are acquired before any queue pop, state write or worker spawn.
    # A single deadline prevents two contended locks doubling the hook delay.
    previous = getattr(_hook_lock_state, "held", None)
    _hook_lock_state.held = set() if previous is None else previous
    deadline = time.monotonic() + min(0.05, max(0, timeout))
    try:
        with store_lock(store, "session-" + conversation.split(":")[-1],
                        timeout=max(0, deadline - time.monotonic())):
            with store_lock(store, "queue", timeout=max(0, deadline - time.monotonic())):
                yield
    finally:
        _hook_lock_state.held = previous


def _lock_busy_result(config, diagnostics: dict) -> dict:
    # Health's SQLite writer can itself wait ten seconds. The existing degraded
    # ledger uses an append and nonblocking cap lock, preserving the hook bound.
    try:
        from .config import record_degraded
        record_degraded("supervisor_lock_busy", SupervisorLockBusy("supervisor lock busy"), config=config)
    except Exception:
        pass
    return {"ok": True, "context": "", "supervisor": {
        **diagnostics, "state": "skipped", "reason": "lock_busy"}}


def config_snapshot(config) -> dict:
    return {"data_dir": str(config.data_path), "sim": config.sim.model_dump(),
            "llm": config.llm.model_dump(), "budget": config.budget.model_dump(),
            "active_profile": config.active_profile, "profile_source": config.profile_source,
            "project_path": str(config._project_path) if config._project_path else None,
            # An explicit --data-dir for another graph must not be stamped
            # with the active profile by the background worker either.
            "stamp_on_open": bool(getattr(config, "_stamp_on_open", True))}


def restore_config(snapshot: dict):
    from .config import Config
    fields = dict(snapshot)
    project = fields.pop("project_path", None)
    stamp = fields.pop("stamp_on_open", True)
    config = Config(**fields)
    if project:
        config._project_path = Path(project)
    config._stamp_on_open = bool(stamp)
    return config


def read_state(store, conversation_id: str) -> dict:
    raw = store.get_meta("supervisor.state." + conversation_id)
    return json.loads(raw) if raw else {}


def write_state(store, conversation_id: str, state: str | None, **fields):
    from .sim import _now
    value = json.dumps(redact({**({"state": state} if state is not None else {}), "updated_at": _now(), **fields}))
    store.conn.execute("INSERT INTO meta(key,value) VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value=json_patch(meta.value,excluded.value)",
                       ("supervisor.state." + conversation_id, value))
    store.conn.commit()


def _transcript(path: str, limit: int) -> tuple[str, str]:
    """Bounded head goal plus recent transcript, supporting Claude/Codex/Grok JSONL."""
    import re
    target = Path(path).expanduser()
    if not target.is_file():
        raise ValueError("Supervisor transcript is unavailable")
    with target.open("rb") as stream:
        head = stream.read(min(65536, max(limit, 8192))).decode(errors="replace")
        stream.seek(max(0, target.stat().st_size - limit))
        tail = stream.read(limit).decode(errors="replace")
    goal = ""
    fallback = ""
    native_agy = '"USER_INPUT"' in head or '"PLANNER_RESPONSE"' in head
    if native_agy:
        recent = []
        for line in tail.splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            content = row.get("content", "")
            if not isinstance(content, str) or row.get("type") in ("EPHEMERAL_MESSAGE", "SYSTEM_MESSAGE"):
                continue
            if row.get("type") == "USER_INPUT":
                match = re.search(r"<USER_REQUEST>(.*?)</USER_REQUEST>", content, re.S)
                content = match.group(1).strip() if match else content
            recent.append(str(row.get("type", "work")) + ": " + content)
        tail = "\n".join(recent)[-limit:]
    for line in head.splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        # Claude and Cursor put the words in "message", and Codex in "payload".
        native_grok = (target.name == "chat_history.jsonl" and row.get("type") == "user"
                       and not {"message", "payload"} & row.keys())
        msg = row.get("message") or row.get("payload") or row
        if not isinstance(msg, dict):
            continue
        if row.get("type") == "USER_INPUT" and row.get("source") == "USER_EXPLICIT":
            content = row.get("content", "")
            if isinstance(content, str):
                match = re.search(r"<USER_REQUEST>(.*?)</USER_REQUEST>", content, re.S)
                goal = (match.group(1).strip() if match else content)[:2000]
                break
        if msg.get("role") == "user" or row.get("role") == "user" or row.get("type") == "user" or msg.get("type") == "user_message":
            content = msg.get("content") or msg.get("message") or msg.get("text") or ""
            if isinstance(content, list):
                content = "\n".join(str(p.get("text", "")) for p in content if isinstance(p, dict))
            if isinstance(content, str) and content.strip():
                if native_grok:
                    query = re.search(r"<user_query>(.*)</user_query>", content, re.S)
                    if query:  # Grok Build wraps what the person typed
                        goal = query.group(1).strip()[:2000]
                        break
                    if "<user_info>" in content:
                        continue
                if row.get("type") == "event_msg" and msg.get("type") == "user_message":
                    goal = content[:2000]
                    break
                if not fallback and not any(marker in content for marker in
                        ("# AGENTS.md instructions", "<environment_context>", "<INSTRUCTIONS>")):
                    fallback = content[:2000]
    return redact_text(tail), redact_text(goal or fallback)


def preflight(config, conversation: str) -> tuple[str, str] | None:
    """Cheap known-unavailable checks; the worker repeats all spend gates."""
    if config.sim.backend == "ollama":
        from .ollama_review import preflight as ollama_preflight
        return ollama_preflight(config, conversation)
    if config.sim.backend != "api":
        from .subscription_review import preflight as subscription_preflight
        return subscription_preflight(config, conversation)
    from .budget import BudgetLedger
    from .sim import SIM_PURPOSE
    budget = BudgetLedger(config.ledger_path, config.budget)
    if (not budget.can_spend() or config.sim.max_review_cost <= 0 or
            budget.conversation_spend(conversation, purpose=SIM_PURPOSE) >= config.sim.max_conversation_cost):
        return "budget_exhausted", "budget_unavailable"
    if config.sim.command:
        import shlex
        import shutil
        try:
            command = os.path.expanduser(shlex.split(config.sim.command)[0])
        except (ValueError, IndexError):
            return "unavailable", "command_unavailable"
        if not shutil.which(command):
            return "unavailable", "command_unavailable"
        if "simulacrum" in command and not any(os.environ.get(name) for name in
                config.sim.api_key_env):
            return "unavailable", "credential_unavailable"
        allowance = config.sim.max_review_cost
        if (budget.today_spend + allowance > budget.limits.daily or
                budget.week_spend + allowance > budget.limits.weekly or
                budget.month_spend + allowance > budget.limits.monthly or
                budget.conversation_spend(conversation, purpose=SIM_PURPOSE) + allowance > config.sim.max_conversation_cost):
            return "budget_exhausted", "review_allowance"
    else:
        from .llm import is_configured
        if not is_configured(config):
            return "unavailable", "llm_unavailable"
    return None


def _allowance_notice(store, config, conversation, *, deliver=True):
    """Warn once per threshold crossing, rearming after a changed allowance."""
    from .budget import BudgetLedger
    from .sim import SIM_PURPOSE
    try:
        if config.sim.backend != "api":
            from .subscription_review import allowance_status
            status = allowance_status(config, conversation)
            parts = {name: status[name] for name in ("conversation", "day")}
        else:
            budget = BudgetLedger(config.ledger_path, config.budget)
            parts = {
                "conversation": {"used": budget.conversation_spend(conversation, purpose=SIM_PURPOSE),
                                 "limit": config.sim.max_conversation_cost},
                "day": {"used": budget.today_spend, "limit": budget.limits.daily},
            }
            from .budget import _today
            status = {**parts, "day_id": _today()}
            for part in parts.values():
                part["remaining"] = max(0, part["limit"] - part["used"])
        low = {name: part for name, part in parts.items()
               if part["limit"] > 0 and part["used"] >= part["limit"] * config.sim.budget_warning_fraction}
        status["low"] = bool(low)
        key = "supervisor.allowance-notice." + conversation
        previous = json.loads(store.get_meta(key) or "{}")
        current = {name: [part["limit"], config.sim.budget_warning_fraction,
                          status["day_id"] if name == "day" else "", config.sim.backend == "api"]
                   for name, part in low.items()}
        crossed = [name for name in current if previous.get(name) != current[name]]
        if deliver:
            store.set_meta(key, json.dumps(current))
        if not deliver or not crossed:
            return "", status
        units = "USD" if config.sim.backend == "api" else "reviews"
        detail = "; ".join(f"{name} {parts[name]['used']:g}/{parts[name]['limit']:g} {units}" for name in crossed)
        return f"Kindex supervisor: review budget low ({detail}); adjust the conversation or project allowance to continue reviewing.", status
    except TimeoutError:
        return "", {"state": "unavailable", "reason": "ollama_timeout"}
    except (OSError, ValueError, TypeError):
        return "", {"state": "unavailable", "reason": "review_accounting_unavailable"}


def record_hook_receipt(scope: dict, launch_paths=(), **details) -> None:
    """The hook ran: a receipt under the repository scope, and under each
    directory the session was launched from (as the host reported it) when
    that differs.

    Native activity is observed under the transcript's own cwd, while hook
    scopes are normalized to the Git toplevel; a session started in a
    subdirectory otherwise looked like one whose hooks never fired.
    """
    record_health(scope, "hook", source="hook", **details)
    recorded = {scope.get("project_path")}
    for launch_path in launch_paths or ():
        if not launch_path:
            continue
        try:
            launched = str(Path(launch_path).resolve())
        except (OSError, TypeError, ValueError):
            continue
        if launched not in recorded:
            recorded.add(launched)
            record_health({**scope, "project_path": launched}, "hook", source="hook", **details)


def supervisor_tick(store, config, scope: dict, *, text: str, goal=None, initial_goal=None,
                    event_id=None, transcript_path=None, deliver: bool = True,
                    text_is_goal: bool = True, launch_paths=(), event: str = "activity") -> dict:
    if os.environ.get("KINDEX_REVIEW_WORKER") == "1":
        return {"ok": True, "context": "", "supervisor": {"state": "skipped", "reason": "review_worker"}}
    from .sim import (enqueue_sim_review, pop_pending_sim_injection, format_sim_injection,
                      sim_effective_enabled, spawn_background_drain)
    conversation = session_key(scope)
    diagnostics = {"data_dir": str(config.data_path), "db_path": str(store.db_path),
                   "session_id": scope["session_id"], "agent": scope.get("agent", "")}
    if not sim_effective_enabled(store, config):
        record_hook_receipt(scope, launch_paths)
        return {"ok": True, "context": "", "supervisor": {**diagnostics, "state": "disabled"}}
    trace, original = "", ""
    if transcript_path:
        try:
            trace, original = _transcript(str(transcript_path), config.sim.window_chars)
        except (OSError, ValueError) as exc:
            write_state(store, conversation, "failed", reason="transcript_unavailable")
            record_health(scope, "review", state="failed", reason="transcript_unavailable", source="hook",
                          event_id=hashlib.sha256(str(transcript_path).encode()).hexdigest() + ":transcript_unavailable")
            return {"ok": True, "context": "Kindex supervisor could not read the session transcript; no fresh lookback was completed.",
                    "supervisor": {**diagnostics, "state": "failed", "reason": "transcript_unavailable", "error": safe_error(exc)}}
    clean = redact_text(text or "")[-config.sim.window_chars:]
    incoming = (trace + "\n" + clean).strip()[-config.sim.window_chars:]
    digest = hashlib.sha256(json.dumps([event_id, incoming], sort_keys=True).encode()).hexdigest()
    queued = False
    try:
        with _hook_state_locks(store, conversation):
            record_hook_receipt(scope, launch_paths)
            state = read_state(store, conversation)
            previous = state.get("window", "")
            window = incoming if trace or (previous and previous in incoming) else (previous + "\n" + incoming).strip()
            window = window[-config.sim.window_chars:]
            intent = redact_text(str(goal or state.get("goal") or initial_goal or original or
                                     (clean if text_is_goal else "")))[:2000]
            observed = bool(incoming.strip())
            duplicate = state.get("event_digest") == digest or not observed
            review_event = "goal_changed" if goal and str(goal).strip() != str(state.get("goal") or "").strip() else event
            tick = int(state.get("tick", 0)) + (0 if duplicate else 1)
            with store_lock(store, "queue"):
                injection = pop_pending_sim_injection(store, config, conversation, window, tick=tick, intent=intent) if deliver else None
            lines = format_sim_injection(injection, display=config.sim.display)
            warning, allowance = _allowance_notice(store, config, conversation, deliver=deliver)
            diagnostics["allowance"] = allowance
            if warning:
                lines.append(warning)
            # Status diagnostics contain no transcript, goal, provider key, or command.
            if not duplicate:
                write_state(store, conversation, None, tick=tick,
                            event_digest=digest, window=window, goal=intent)
                unavailable = preflight(config, conversation)
                if unavailable:
                    write_state(store, conversation, unavailable[0], reason=unavailable[1])
                    record_health(scope, "review", state=unavailable[0], source="hook",
                                  reason="budget_exhausted" if unavailable[0] == "budget_exhausted" else "llm_unavailable",
                                  event_id=digest + ":preflight:" + unavailable[0])
                else:
                    queued = enqueue_sim_review(store, config, conversation, window, tick=tick, intent=intent, scope=scope, event=review_event)
            if injection:
                write_state(store, conversation, "delivered", reason="advisory", delivered_tick=tick)
            latest = read_state(store, conversation)
            if (latest.get("state") == "skipped" and latest.get("reason") in {"cadence", "banter"}
                    and latest.get("delivery_drop_tick") == tick):
                write_state(store, conversation, "skipped", reason=latest["delivery_drop_reason"])
                latest = read_state(store, conversation)
    except SupervisorLockBusy:
        return _lock_busy_result(config, diagnostics)
    if queued and config.sim.drain_on_tick:
        if not spawn_background_drain(config):
            write_state(store, conversation, "failed", reason="worker_unavailable")
            record_health(scope, "review", state="failed", reason="worker_unavailable", source="hook",
                          event_id=digest + ":worker_unavailable")
            latest = read_state(store, conversation)
    public = {k: v for k, v in latest.items() if k in
              {"state", "reason", "tick", "updated_at", "reviewed_at", "review_tick", "delivered_tick", "accounting_status", "advocate_state", "advocate_reason", "delivery_drop_reason", "delivery_drop_tick"}}
    public.setdefault("state", "skipped")
    context = "\n".join(lines)
    failing = public["state"] in {"failed", "unavailable", "budget_exhausted"}
    if deliver and not injection and failing:
        notice = public["state"] + ":" + public.get("reason", "unknown")
        if latest.get("notice") != notice:
            context = (context + "\n" if context else "") + f"Kindex supervisor: {public['state']} ({public.get('reason', 'unknown')}); no fresh lookback completed."
            write_state(store, conversation, None, notice=notice)
    elif not failing and latest.get("notice"):
        # A state that is no longer a failure re-arms the notice: the same
        # failure after a good review is news again (json_patch drops null).
        write_state(store, conversation, None, notice=None)
    return {"ok": True, "context": context, "supervisor": {**diagnostics, **public}}


def hook_request(payload: dict, adapter: str, *, config=None, project_path=None) -> dict:
    if os.environ.get("KINDEX_REVIEW_WORKER") == "1":
        return {"ok": True, "context": "", "supervisor": {"state": "skipped", "reason": "review_worker"}}
    from .attention import extract_conversation_text, resolve_conversation_id
    from .integrations import NoWorktree, open_project_store, project_scope
    from .agent_settings import apply_agent_overrides, resolve_agent_instance_key
    from .store import Store
    # Explicitly disabled callers do not need a Git worktree or a session.
    # Read an existing override only; the disabled check must not create a DB.
    from .config import trusted_supervisor_config, resolve_project_root
    from .project_store import project_data_path
    import sqlite3
    from .agent_adapters import hook_project_path
    cursor_event = str(payload.get("hook_event_name") or "") if adapter == "cursor" else ""
    # Where the host says the session runs, before any workspace choice
    # below: native activity is recorded there.
    workspaces = payload.get("workspacePaths") or payload.get("workspace_paths")
    launch_paths = [value for value in (project_path, payload.get("cwd"), payload.get("project_path"),
                                        workspaces[0] if isinstance(workspaces, list) and workspaces else None)
                    if isinstance(value, str) and value and os.path.isabs(value)]
    deliver = True
    grok_event = str(payload.get("hook_event_name") or "") if adapter == "grok" else ""
    if adapter == "grok":
        # Advice given on any other event is thrown away by the host.
        from .agent_adapters import GROK_CONTEXT_EVENTS
        deliver = grok_event in GROK_CONTEXT_EVENTS
    if adapter == "cursor":
        # A tool's cwd may differ from the native workspace. User hook processes
        # themselves run in ~/.cursor, which is never a project fallback.
        native_scope = {"workspace_roots": payload.get("workspace_roots")}
        project_path = hook_project_path(native_scope, project_path)
        if payload.get("conversation_id") and payload.get("session_id") and payload["conversation_id"] != payload["session_id"]:
            raise ValueError("Cursor supplied conflicting conversation and session IDs")
        deliver = cursor_event in {"sessionStart", "postToolUse"} or (
            cursor_event == "stop" and payload.get("status") == "completed" and
            isinstance(payload.get("loop_count", 0), int) and payload.get("loop_count", 0) == 0)
    if adapter == "antigravity" and not (project_path or payload.get("cwd") or payload.get("project_path")
                                         or payload.get("workspacePaths") or payload.get("workspace_paths")):
        raise ValueError("Antigravity supplied no workspace; launch agy --add-dir <project> or select a project")
    if adapter == "antigravity" or payload.get("workspacePaths"):
        project_path = hook_project_path(payload, project_path)
    root = resolve_project_root(project_path or payload.get("cwd") or payload.get("project_path"))
    identity_payload = {key: value for key, value in payload.items()
                        if key not in ("transcript_path", "transcriptPath")}
    sid = ((payload.get("conversation_id") or payload.get("session_id") or "") if adapter == "cursor" else
           resolve_conversation_id(None, identity_payload, fallback_to_cwd=False))
    if adapter == "cursor" and cursor_event in {"postToolUse", "afterMCPExecution"}:
        receipt_scope = project_scope({"project_path": str(root), "agent": "cursor", "session_id": sid})
        _record_cursor_use(receipt_scope, payload)
        if cursor_event == "afterMCPExecution":
            # The generic postToolUse event owns cadence and context injection;
            # this event supplies the MCP server provenance that it omits.
            record_health(receipt_scope, "hook", source="hook")
            return {"ok": True, "context": "", "supervisor": {"state": "skipped", "reason": "use_receipt"}}
    launch_path = str(Path(project_path or payload.get("cwd") or
                           payload.get("project_path") or os.getcwd()).resolve())
    launch_paths.append(launch_path)
    preliminary = config or trusted_supervisor_config(root, str(project_data_path(root)))
    if not preliminary.sim.enabled:
        enabled = False
        for name in ("kindex.db", "conv.db"):
            database = preliminary.data_path / name
            if database.is_file():
                conn = sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)
                try:
                    row = conn.execute("SELECT value FROM meta WHERE key='sim.enabled'").fetchone()
                    enabled = bool(row and str(row[0]).lower() in ("true", "1", "yes", "on"))
                finally:
                    conn.close()
                break
        if not enabled:
            if sid:
                disabled_scope = {"project_path": str(root), "agent": adapter, "session_id": sid}
                record_hook_receipt(disabled_scope, launch_paths, state="disabled")
                record_health(disabled_scope, "review", source="hook", state="disabled", reason="disabled", event_id="disabled")
            return {"ok": True, "context": "", "supervisor": {"state": "disabled"}}
    try:
        scope = project_scope({"session_id": sid, "agent": adapter, "project_path": launch_path})
    except NoWorktree:
        # There is nothing to review against and nothing an agent could do about
        # it, so the fact goes in the receipt and not to the model on every turn.
        if sid:
            record_hook_receipt({"project_path": str(root), "agent": adapter, "session_id": sid},
                                launch_paths, state="skipped", reason="no_worktree")
        return {"ok": True, "context": "", "supervisor": {"state": "skipped", "reason": "no_worktree"}}
    # A hook never migrates (see Store(migrate=False)); the host's timeout
    # would kill the snapshot copy.
    store = (Store(config, migrate=False) if config is not None
             else open_project_store(scope, migrate=False))
    try:
        instance_key = resolve_agent_instance_key(adapter, explicit=sid)
        cfg = apply_agent_overrides(config or store.config, client=adapter, instance_key=instance_key)
        text = extract_conversation_text(None, payload)
        event_id = payload.get("event_id")
        if adapter == "cursor":
            event_id = json.dumps([payload.get("generation_id"), cursor_event,
                                   payload.get("tool_use_id"), payload.get("loop_count")])
            if cursor_event == "postToolUse":
                text += "\ntool_output: " + str(payload.get("tool_output") or "")
        return supervisor_tick(store, cfg, scope, text=text,
                               goal=payload.get("goal") or payload.get("focus"), initial_goal=payload.get("initial_goal"),
                               event_id=event_id, deliver=deliver,
                               event="tool_error" if payload.get("isError") is True or payload.get("tool_error") is True else str(payload.get("event") or "activity"),
                               text_is_goal=(grok_event == "UserPromptSubmit" if adapter == "grok" else
                                             adapter != "cursor" or cursor_event == "beforeSubmitPrompt"),
                               transcript_path=payload.get("transcript_path") or payload.get("transcriptPath"),
                               launch_paths=launch_paths)
    finally:
        store.close()


def _record_cursor_use(scope: dict, payload: dict):
    """Record only native MCP provenance; never search command/code strings."""
    from .supervisor_health import TOOLS
    name = payload.get("tool_name")
    if not isinstance(name, str):
        return
    tool = None
    if payload.get("hook_event_name") == "afterMCPExecution":
        if payload.get("mcp_server_name") == "kindex" and name in TOOLS:
            tool = name
    else:
        # Generic Cursor MCP hooks may expose just MCP:search. Without the
        # server identity that is ambiguous and must not count as Kindex use.
        raw = name.removeprefix("MCP:")
        for prefix in ("mcp__kindex__", "kindex.", "kindex_"):
            if raw.startswith(prefix) and raw[len(prefix):] in TOOLS:
                tool = raw[len(prefix):]
                break
    if not tool:
        return
    raw_result = payload.get("result_json") if payload.get("hook_event_name") == "afterMCPExecution" else payload.get("tool_output")
    outcome = "observed"
    try:
        result = json.loads(raw_result) if isinstance(raw_result, str) else raw_result
        if isinstance(result, dict):
            if any(result.get(flag) for flag in ("isError", "error", "rejected", "permissionDenied")):
                outcome = "failed"
            elif isinstance(result.get("content"), list) and result.get("isError") is False:
                outcome = "success"
    except (ValueError, TypeError):
        pass
    event = hashlib.sha256(json.dumps([payload.get("generation_id"), payload.get("hook_event_name"),
        payload.get("tool_use_id"), tool, payload.get("tool_input"), raw_result,
        payload.get("duration")], sort_keys=True).encode()).hexdigest()
    record_health(scope, "use", source="hook", initiator="agent", tool=tool, outcome=outcome, event_id=event)


def worker_main():
    from .store import Store
    from .sim import drain_sim_queue
    snapshot = json.loads(sys.stdin.read(1024 * 1024))
    config = restore_config(snapshot)
    store = Store(config)
    try:
        drain_sim_queue(store, config, background=True)
    finally:
        store.close()


if __name__ == "__main__":
    worker_main()
