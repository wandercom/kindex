"""Action execution for actionable reminders.

Reminders can optionally carry a shell command and/or natural-language
instructions.  When due, the daemon (or manual ``kin remind exec``) runs:

* **shell** — ``subprocess.run(command, shell=True)``
* **claude** — ``claude -p <prompt>`` with assembled context
* **codex** — ``codex exec`` (optionally ``resume``), queued on active-writer
  conflicts, with assembled context
* **opencode** — ``opencode run`` (optionally resuming a session) with context
* **auto** (default) — shell if only command, claude if instructions present

Action metadata lives in the reminder's ``extra`` JSON field (no schema
migration required).
"""

from __future__ import annotations

import datetime
import json
import os
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING

from . import platform_io
from .privacy import redact_text, safe_error
from .trust import state_of

if TYPE_CHECKING:
    from .config import Config
    from .store import Store


# ── Field helpers ──────────────────────────────────────────────────


def get_action_fields(reminder: dict) -> dict:
    """Extract action fields from a reminder's extra dict.

    Returns a dict with normalised keys; missing keys get safe defaults.
    """
    extra = reminder.get("extra") or {}
    return {
        "action_command": extra.get("action_command", ""),
        "action_instructions": extra.get("action_instructions", ""),
        "action_mode": extra.get("action_mode", "auto"),
        "action_status": extra.get("action_status", "pending"),
        "action_result": extra.get("action_result", ""),
        "wake_client": extra.get("wake_client", ""),
        "wake_session_id": extra.get("wake_session_id", ""),
        "wake_cwd": extra.get("wake_cwd", ""),
        "wake_model": extra.get("wake_model", ""),
        "wake_agent": extra.get("wake_agent", ""),
    }


def has_action(reminder: dict) -> bool:
    """True if the reminder has any action defined (command or instructions)."""
    fields = get_action_fields(reminder)
    return bool(
        fields["action_command"]
        or fields["action_instructions"]
        or fields["wake_client"]
    )


def resolve_mode(fields: dict) -> str:
    """Resolve ``auto`` mode into ``shell`` or ``claude``.

    auto = shell when only a command is present, claude when instructions exist.
    """
    mode = fields.get("action_mode", "auto")
    if mode != "auto":
        return mode
    if fields.get("wake_client"):
        return fields["wake_client"]
    if fields.get("action_instructions"):
        return "claude"
    return "shell"


# ── Execution ──────────────────────────────────────────────────────


# A failing action is retried on later sweeps, but not forever: each
# occurrence gets this many attempts before it is set aside as exhausted.
MAX_ACTION_ATTEMPTS = 3


def execute_action(
    store: Store,
    reminder: dict,
    config: Config,
    *,
    timeout: int = 300,
    manual: bool = False,
) -> dict:
    """Execute a reminder's action.  Returns ``{"status": ..., "output": ...}``.

    Updates the reminder's ``extra`` with ``action_status`` and ``action_result``.
    ``manual=True`` marks a deliberate user invocation (``kin remind exec``;
    the MCP tool is not one): it may resume a ``paused`` or ``exhausted`` action,
    which automated sweeps must skip.

    The action is claimed from the stored row, not from ``reminder``: a sweep
    passes a snapshot that can be minutes old, and a run finished meanwhile
    (a manual exec, another sweep) must not run again.
    """
    if not has_action(reminder):
        return {"status": "skipped", "reason": "no action defined"}
    claimed = _claim_action(store, reminder["id"], manual=manual, timeout=timeout,
                            expected_occurrence=reminder.get("next_due"))
    if "skipped" in claimed:
        return {"status": "skipped", "reason": claimed["skipped"]}
    reminder = claimed["reminder"]
    fields = get_action_fields(reminder)
    mode = resolve_mode(fields)
    rid = reminder["id"]

    try:
        if mode == "shell":
            result = _run_shell(fields["action_command"], timeout=timeout)
        elif mode == "claude":
            result = _run_claude(reminder, fields, config, store, timeout=timeout)
        elif mode == "codex":
            result = _run_codex(reminder, fields, store, timeout=timeout)
        elif mode in ("antigravity", "cursor", "muse", "grok"):
            result = _run_targeted_agent(mode, reminder, fields, store, timeout=timeout)
        elif mode == "opencode":
            result = _run_opencode(reminder, fields, store, timeout=timeout)
        else:
            result = {"ok": False, "output": f"Unknown mode: {mode}", "terminal": True}
    except Exception as e:
        result = {"ok": False, "output": safe_error(e)}
        if fields.get("wake_client") and not isinstance(e, _NotLaunched):
            result["delivery"] = "submission_unknown"

    if result.get("delivery") in ("queued", "submission_unknown"):
        status = result["delivery"]
    elif result["ok"]:
        status = "completed"
    elif result.get("terminal") or claimed["attempts"] >= MAX_ACTION_ATTEMPTS:
        # Retrying cannot help (a spend or turn limit, an unknown mode) or
        # has not: stop until this occurrence ends or someone runs it by hand.
        status = "exhausted"
    else:
        status = "failed"
    try:
        if not _update_action_status(store, rid, reminder, status, result["output"]):
            return {"status": "skipped", "reason": "action claim superseded"}
    except Exception as e:
        return {"status": "failed", "output": safe_error(e)}
    return {"status": status, "output": result["output"]}


def _claim_action(store: Store, reminder_id: str, *, manual: bool, timeout: int,
                  expected_occurrence: str | None = None) -> dict:
    """Mark the stored action running if it may run now, in one write.

    Returns ``{"reminder": fresh_row, "attempts": n}`` when claimed, or
    ``{"skipped": reason}``. Attempts count per occurrence (``next_due``).
    """
    conn = store.conn
    conn.execute("BEGIN IMMEDIATE")
    try:
        row = conn.execute("SELECT * FROM reminders WHERE id = ?", (reminder_id,)).fetchone()
        if row is None:
            conn.rollback()
            return {"skipped": "reminder no longer exists"}
        fresh = store._reminder_to_dict(row)
        if expected_occurrence is not None and fresh.get("next_due") != expected_occurrence:
            conn.rollback()
            return {"skipped": "reminder occurrence changed"}
        if fresh.get("status") in ("cancelled", "completed"):
            conn.rollback()
            return {"skipped": f"reminder is {fresh['status']}"}
        if (not manual and fresh.get("status") == "snoozed"
                and (fresh.get("snooze_until") or "") > datetime.datetime.now().isoformat(timespec="seconds")):
            conn.rollback()
            return {"skipped": "snoozed"}
        status = get_action_fields(fresh)["action_status"]
        if status in ("completed", "queued", "submission_unknown"):
            conn.rollback()
            return {"skipped": f"already {status}; reconcile before sending again"}
        if status in ("paused", "exhausted") and not manual:
            conn.rollback()
            if status == "paused":
                return {"skipped": "paused (stale); run kin remind exec to resume"}
            return {"skipped": "attempts exhausted for this occurrence; run kin remind exec to retry"}
        if status == "running" and not _running_is_stale(fresh, timeout):
            conn.rollback()
            return {"skipped": "already running"}
        if status == "running" and get_action_fields(fresh)["wake_client"]:
            extra = dict(fresh.get("extra") or {})
            extra["action_status"] = "submission_unknown"
            extra["action_result"] = "Wake worker exited without a receipt; inspect the target before sending again"
            store.update_reminder(reminder_id, extra=extra)
            return {"skipped": "wake submission unknown; automatic resend refused"}
        extra = dict(fresh.get("extra") or {})
        occurrence = fresh.get("next_due") or ""
        if extra.get("action_attempt_occurrence") != occurrence or manual:
            extra["action_attempts"] = 0
            extra["action_attempt_occurrence"] = occurrence
        if int(extra.get("action_attempts") or 0) >= MAX_ACTION_ATTEMPTS:
            # A worker that died mid-run (a stale "running") used its
            # attempt; a sweep does not start one past the cap.
            extra["action_status"] = "exhausted"
            store.update_reminder(reminder_id, extra=extra)  # commits
            return {"skipped": "attempts exhausted for this occurrence; "
                               "run kin remind exec to retry"}
        extra["action_attempts"] = int(extra.get("action_attempts") or 0) + 1
        extra["action_status"] = "running"
        extra["action_claim_id"] = uuid.uuid4().hex
        extra["action_executed_at"] = datetime.datetime.now().isoformat(timespec="seconds")
        store.update_reminder(reminder_id, extra=extra)  # commits the claim
    except BaseException:
        conn.rollback()
        raise
    fresh["extra"] = extra
    return {"reminder": fresh, "attempts": extra["action_attempts"]}


# ── Internal helpers ───────────────────────────────────────────────


def _running_is_stale(reminder: dict, timeout: int) -> bool:
    """True when a ``running`` action_status is a leftover from a dead run.

    A cron process killed mid-action (launchd unload, crash, hang) leaves the
    reminder stuck at ``running`` and, since running actions are skipped, no
    occurrence would ever execute again. Any well-behaved run finishes within
    its subprocess ``timeout``, so a running marker older than twice that (plus
    slack) cannot belong to a live run and is safe to reclaim. A missing or
    unparseable ``action_executed_at`` is also reclaimed — there is no evidence
    of a live run to protect.
    """
    stamp = (reminder.get("extra") or {}).get("action_executed_at", "")
    try:
        executed = datetime.datetime.fromisoformat(stamp)
    except (ValueError, TypeError):
        return True
    age = (datetime.datetime.now() - executed).total_seconds()
    return age > (2 * timeout + 60)


#: How much of an action's output a result keeps.
RESULT_LIMIT = 4000


def _clip(text: str, limit: int = RESULT_LIMIT) -> str:
    """Keep both ends of a long output: a run's summary is at the start and a
    failure's cause is usually at the end, which a head-only cut dropped."""
    if len(text) <= limit:
        return text
    head = limit // 4
    tail = limit - head
    return f"{text[:head]}\n[... {len(text) - limit} characters omitted ...]\n{text[-tail:]}"


def _wake_argv_problem(fields: dict) -> str:
    """Why a stored wake value cannot be passed to an agent's argv, or ''.

    Creation validates these; rows written before that check are refused
    here rather than handed to the agent as options.
    """
    from .reminders import LAST_SESSION, WAKE_TOKEN

    session = str(fields.get("wake_session_id") or "").strip()
    if session.lower() in LAST_SESSION:
        return "wake session must be pinned at creation; recreate this legacy reminder with an explicit id"
    if session and not WAKE_TOKEN.fullmatch(session):
        return f"invalid wake session id {session!r}"
    for name in ("wake_model", "wake_agent"):
        value = str(fields.get(name) or "").strip()
        if value and not WAKE_TOKEN.fullmatch(value):
            return f"invalid {name.replace('_', ' ')} {value!r}"
    cwd = str(fields.get("wake_cwd") or "").strip()
    if cwd and not Path(cwd).is_absolute():
        return f"wake directory is not absolute: {cwd!r}"
    return ""


def _update_action_status(
    store: Store, rid: str, reminder: dict, status: str, result: str,
) -> bool:
    """Write ``action_status`` and ``action_result`` into the reminder's extra."""
    return store.update_reminder_action(
        rid, status=status, result=_clip(redact_text(result)),
        executed_at=datetime.datetime.now().isoformat(timespec="seconds"),
        expected_occurrence=reminder.get("next_due"),
        expected_claim=(reminder.get("extra") or {}).get("action_claim_id"),
    )


class _NotLaunched(OSError):
    """The agent never started, so retrying cannot deliver the prompt twice."""


def _run_process(
    cmd,
    *,
    shell: bool = False,
    input_text: str | None = None,
    timeout: int = 300,
    grace: float = 2.0,
    max_bytes: int | None = None,
    cwd: str | None = None,
) -> tuple[int | None, str, str]:
    """Run ``cmd`` and return ``(returncode, stdout, stderr)``; the return
    code is None when the run timed out and its process group was killed.

    Output is decoded leniently: an undecodable byte is not a failed run.
    The run ends when the command exits, not when every descendant has
    closed its pipes, so a command that starts a background service
    finishes; output that follows within ``grace`` seconds is kept.
    With ``max_bytes`` each stream keeps only its first ``max_bytes`` (the
    rest is still drained, so the child never blocks on a full pipe).
    """
    if os.name == "nt":
        return _run_process_windows(cmd, shell=shell, input_text=input_text, timeout=timeout,
                                    grace=grace, max_bytes=max_bytes, cwd=cwd)
    import selectors

    try:
        proc = subprocess.Popen(
            cmd, shell=shell, start_new_session=True,
            **({"cwd": cwd} if cwd else {}),
            stdin=subprocess.PIPE if input_text is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
    except OSError as e:
        raise _NotLaunched(e.errno, e.strerror, e.filename) from e

    def kill_group() -> None:
        try:
            platform_io.kill_tree(proc.pid)
        except (ProcessLookupError, PermissionError):
            pass

    chunks: dict = {proc.stdout: [], proc.stderr: []}
    held: dict = {proc.stdout: 0, proc.stderr: 0}
    deadline = time.monotonic() + timeout
    timed_out = False
    try:
        selector = selectors.DefaultSelector()
        for stream in chunks:
            os.set_blocking(stream.fileno(), False)
            selector.register(stream, selectors.EVENT_READ)
        # The prompt is fed as the child reads it, alongside its output:
        # writing it all first deadlocks a child that fills its output pipe
        # before reading its input.
        pending = memoryview(input_text.encode("utf-8", errors="replace")) if input_text is not None else None
        if pending is not None:
            os.set_blocking(proc.stdin.fileno(), False)
            selector.register(proc.stdin, selectors.EVENT_WRITE)
        exited_at = None
        while selector.get_map():
            now = time.monotonic()
            if exited_at is None and proc.poll() is not None:
                exited_at = now
            if exited_at is not None and now - exited_at > grace:
                break  # a descendant still holds the pipes
            if now >= deadline:
                timed_out = exited_at is None
                break
            for key, _ in selector.select(timeout=min(0.1, max(0.0, deadline - now))):
                if key.fileobj is proc.stdin:
                    try:
                        pending = pending[os.write(proc.stdin.fileno(), pending[:65536]):]
                    except BlockingIOError:
                        continue
                    except (BrokenPipeError, OSError):
                        pending = pending[:0]
                    if not pending:
                        selector.unregister(proc.stdin)
                        proc.stdin.close()
                    continue
                try:
                    data = os.read(key.fileobj.fileno(), 65536)
                except BlockingIOError:
                    continue
                if data:
                    room = None if max_bytes is None else max_bytes - held[key.fileobj]
                    if room is None or room > 0:
                        kept = data if room is None else data[:room]
                        chunks[key.fileobj].append(kept)
                        held[key.fileobj] += len(kept)
                else:
                    selector.unregister(key.fileobj)
        selector.close()
        if proc.stdin is not None and not proc.stdin.closed:
            proc.stdin.close()
        if not timed_out and proc.poll() is None:
            # The command closed its output but is still running: the
            # deadline still applies.
            try:
                proc.wait(timeout=max(0.0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                timed_out = True
    except BaseException:
        # Interrupted (Ctrl-C) or failed: the detached group must not
        # outlive the runner.
        kill_group()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        raise
    finally:
        for stream in chunks:
            stream.close()
    if timed_out:
        kill_group()
    try:
        returncode = proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        returncode = None
    decode = lambda parts: b"".join(parts).decode("utf-8", errors="replace")  # noqa: E731
    return (None if timed_out else returncode,
            decode(chunks[proc.stdout]), decode(chunks[proc.stderr]))


_SHELL_COMMAND = "KINDEX_SHELL_COMMAND"
_SHELL_RUNNER = f'command=${_SHELL_COMMAND}; unset {_SHELL_COMMAND}; eval "$command"'


def _run_process_windows(cmd, *, shell, input_text, timeout, grace, max_bytes, cwd):
    """``_run_process`` for Windows, with the same contract.

    Windows cannot select() on pipes and has no process groups: threads
    drain the pipes and feed the prompt, and a timeout or interruption kills
    the process tree. A descendant may still hold the pipes after ``grace``:
    the threads' blocked calls are then cancelled, so that nothing it writes
    later is kept and the pipes can be closed.
    """
    import threading

    env = None
    if shell and isinstance(cmd, str):
        # A shell command line is POSIX shell: run it under Git's sh, as /bin/sh
        # would; without Git it falls back to cmd.exe. The line travels in the
        # environment, not in sh's arguments: MSYS re-parses its own command
        # line (a quoted \\ becomes \, globs and @files expand).
        sh = platform_io.posix_shell()
        if sh:
            env = {**os.environ, _SHELL_COMMAND: cmd}
            cmd, shell = [sh, "-c", _SHELL_RUNNER], False
    try:
        proc = subprocess.Popen(
            cmd, shell=shell, env=env, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
            cwd=cwd or None,
            stdin=subprocess.PIPE if input_text is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
    except OSError as e:
        raise _NotLaunched(e.errno, e.strerror, e.filename) from e
    deadline = time.monotonic() + timeout
    chunks: dict = {proc.stdout: [], proc.stderr: []}
    finished = threading.Event()

    def drain(stream) -> None:
        held = 0
        try:
            while not finished.is_set():
                data = stream.read1(65536)
                if not data:
                    return
                room = None if max_bytes is None else max_bytes - held
                if room is None or room > 0:
                    kept = data if room is None else data[:room]
                    chunks[stream].append(kept)
                    held += len(kept)
        except (OSError, ValueError):
            return

    def feed() -> None:
        try:
            proc.stdin.write(input_text.encode("utf-8", errors="replace"))
        except OSError:
            pass
        finally:
            try:
                proc.stdin.close()
            except OSError:
                pass

    readers = [threading.Thread(target=drain, args=(s,), daemon=True) for s in chunks]
    workers = readers + ([threading.Thread(target=feed, daemon=True)] if input_text is not None else [])
    for worker in workers:
        worker.start()

    def kill_tree() -> None:
        try:
            platform_io.kill_tree(proc.pid)
        except (ProcessLookupError, PermissionError):
            proc.kill()

    timed_out = False
    try:
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            kill_tree()
        settle = time.monotonic() + grace
        if not timed_out:
            settle = min(settle, deadline)
        for reader in readers:
            reader.join(timeout=max(0.0, settle - time.monotonic()))
    except BaseException:
        # Interrupted (Ctrl-C) or failed: the tree must not outlive the runner.
        kill_tree()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        raise
    finally:
        finished.set()
        for worker in workers:
            for _ in range(100):  # a call can start just after it was cancelled
                if not worker.is_alive():
                    break
                platform_io.cancel_io(worker)
                worker.join(timeout=0.05)
        for stream, reader in zip(chunks, readers):
            if not reader.is_alive():  # closing would wait for a read still blocked
                stream.close()
    try:
        returncode = proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        returncode = None
    decode = lambda parts: b"".join(parts).decode("utf-8", errors="replace")  # noqa: E731
    return (None if timed_out else returncode,
            decode(chunks[proc.stdout]), decode(chunks[proc.stderr]))


def _resolve_cli(name: str) -> str | None:
    """An agent CLI's absolute path. A scheduler starts jobs with a bare
    system PATH, so the usual install locations are searched as well."""
    found = shutil.which(name)
    if found:
        return found
    extra = [
        "/opt/homebrew/bin", "/usr/local/bin",
        str(platform_io.home() / ".local" / "bin"), str(platform_io.home() / ".npm-global" / "bin"),
        str(platform_io.home() / ".bun" / "bin"), str(platform_io.home() / ".cargo" / "bin"),
    ]
    return shutil.which(name, path=os.pathsep.join(extra))


def _missing_cli(name: str) -> dict:
    return {"ok": False, "terminal": True,
            "output": f"{name} CLI not found (searched PATH={os.environ.get('PATH', '')} "
                      "and the usual install directories)"}


def _run_shell(command: str, *, timeout: int = 300) -> dict:
    """Run a shell command.  Returns ``{"ok": bool, "output": str}``."""
    returncode, stdout, stderr = _run_process(command, shell=True, timeout=timeout)
    if returncode is None:
        return {"ok": False, "output": f"Timed out after {timeout}s"}
    return {"ok": returncode == 0, "output": _combined_output(stdout, stderr)}


def _build_agent_prompt(reminder: dict, fields: dict, store: Store) -> str:
    """Assemble an agent's prompt; a failure here means nothing was launched."""
    try:
        return _compose_agent_prompt(reminder, fields, store)
    except Exception as e:
        raise _NotLaunched(safe_error(e)) from e


def _compose_agent_prompt(reminder: dict, fields: dict, store: Store) -> str:
    """Assemble the prompt string for a headless agent wake/action."""
    parts = [f"# Reminder Action: {reminder['title']}"]
    if reminder.get("body"):
        parts.append(f"\n{reminder['body']}")
    if fields["action_instructions"]:
        parts.append(f"\n## Instructions\n{fields['action_instructions']}")
    if fields["action_command"]:
        parts.append(
            f"\n## Shell Command Available\n```\n{fields['action_command']}\n```"
        )
        parts.append("You may run this command if it helps accomplish the instructions.")

    # Include related knowledge node when present
    related_id = reminder.get("related_node_id")
    if related_id:
        node = store.get_node(related_id)
        if node:
            content = (node.get("content") or "")[:500]
            parts.append(f"\n## Related Knowledge\n**{node['title']}**"
                         f"{state_of(store, node).mark()}: {content}")

    return redact_text("\n".join(parts))


def _build_claude_prompt(reminder: dict, fields: dict, store: Store) -> str:
    """Assemble the prompt string for a headless ``claude -p`` invocation."""
    return _build_agent_prompt(reminder, fields, store)


def _run_claude(
    reminder: dict,
    fields: dict,
    config: Config,
    store: Store,
    *,
    timeout: int = 300,
) -> dict:
    """Launch ``claude -p`` with assembled context.  Returns ``{"ok": bool, "output": str}``."""
    problem = _wake_argv_problem(fields)
    if problem:
        return {"ok": False, "terminal": True, "output": f"Refused: {problem}"}
    prompt = _build_claude_prompt(reminder, fields, store)

    claude = _resolve_cli("claude")
    if claude is None:
        return _missing_cli("claude")
    cmd = [claude, "-p", prompt, "--output-format", "json"]

    if fields.get("wake_session_id"):
        cmd.extend(["--resume", fields["wake_session_id"]])
    model = fields.get("wake_model") or config.reminders.channels.claude.headless_model
    if model:
        cmd.extend(["--model", model])

    # The configured spend cap is the cap. A five-turn limit stood in for it,
    # failed every task needing a sixth turn, and was retried all day.
    budget = config.reminders.channels.claude.max_budget_usd
    if budget:
        cmd.extend(["--max-budget-usd", str(budget)])

    returncode, stdout, stderr = _run_process(
        cmd, timeout=timeout, **({"cwd": fields["wake_cwd"]} if fields.get("wake_cwd") else {}))
    if returncode is None:
        if not fields.get("wake_client"):
            return {"ok": False, "output": f"claude -p timed out after {timeout}s"}
        return {"ok": False, "delivery": "submission_unknown",
                "output": f"Claude run timed out after {timeout}s; inspect the session before retrying"}
    try:
        report = json.loads(stdout)
    except ValueError:
        report = None
    if not isinstance(report, dict):
        return {"ok": returncode == 0, "output": _combined_output(stdout, stderr)}
    text = str(report.get("result") or "")
    subtype = str(report.get("subtype") or "")
    if report.get("is_error") or returncode != 0:
        detail = text or subtype or f"exit {returncode}"
        # claude's stderr carries the cause (auth, network, a crashed hook).
        return {"ok": False, "terminal": subtype.startswith("error_max"),
                "output": _combined_output(detail, stderr)}
    return {"ok": True, "output": _clip(redact_text(text.strip()))}


def _combined_output(stdout: str, stderr: str) -> str:
    output = stdout
    if stderr.strip():
        output += "\n[stderr]\n" + stderr
    return _clip(redact_text(output.strip()))


def _run_codex(
    reminder: dict,
    fields: dict,
    store: Store,
    *,
    timeout: int = 300,
) -> dict:
    """Resume a Codex session, queueing the prompt if it has an active writer."""
    problem = _wake_argv_problem(fields)
    if problem:
        return {"ok": False, "terminal": True, "output": f"Refused: {problem}"}
    prompt = _build_agent_prompt(reminder, fields, store)
    codex = _resolve_cli("codex")
    if codex is None:
        return _missing_cli("codex")
    cmd = [codex, "exec"]

    if fields.get("wake_cwd"):
        cmd.extend(["--cd", fields["wake_cwd"]])
    if fields.get("wake_model"):
        cmd.extend(["--model", fields["wake_model"]])

    session_id = str(fields.get("wake_session_id") or "").strip()
    if session_id:
        cmd.extend(["resume", session_id])
    cmd.append("-")

    started = time.monotonic()
    returncode, stdout, stderr = _run_process(cmd, input_text=prompt, timeout=timeout)
    if returncode is None:
        return {"ok": False, "delivery": "submission_unknown", "output": f"Codex run timed out after {timeout}s; execution is unconfirmed"}
    if returncode != 0 and session_id and any(marker in stderr for marker in (
        f"thread-store conflict: thread {session_id} already has an active writer",
        f"thread/resume failed: thread {session_id} already has an active writer",
    )):
        queue_cmd = [codex, "queue", "--thread", session_id, "--message", prompt]
        if fields.get("wake_cwd"):
            queue_cmd.extend(["--cd", fields["wake_cwd"]])
        if fields.get("wake_model"):
            queue_cmd.extend(["--model", fields["wake_model"]])
        remaining = timeout - (time.monotonic() - started)
        if remaining <= 0:
            return {"ok": False, "output": "Codex session busy; action budget expired before queue submission"}
        queue_code, queue_stdout, queue_stderr = _run_process(
            queue_cmd, input_text=None, timeout=remaining)
        if queue_code is None:
            return {"ok": False, "delivery": "submission_unknown",
                    "output": "Codex queue timed out; acceptance is unknown. Inspect the target before retrying."}
        output = _combined_output(queue_stdout, queue_stderr)
        if queue_code == 0:
            return {"ok": True, "delivery": "queued",
                    "output": f"Queued to Codex session {session_id}; execution is unconfirmed.\n{output}"}
        return {"ok": False, "delivery": "submission_unknown",
                "output": f"Codex queue failed without an acceptance receipt; inspect the target before retrying.\n{output}"}
    return {"ok": returncode == 0, "output": _combined_output(stdout, stderr)}


def _run_opencode(
    reminder: dict,
    fields: dict,
    store: Store,
    *,
    timeout: int = 300,
) -> dict:
    """Launch a headless OpenCode wake via ``opencode run``."""
    problem = _wake_argv_problem(fields)
    if problem:
        return {"ok": False, "terminal": True, "output": f"Refused: {problem}"}
    prompt = _build_agent_prompt(reminder, fields, store)
    opencode = _resolve_cli("opencode")
    if opencode is None:
        return _missing_cli("opencode")
    cmd = [opencode, "run"]

    session_id = str(fields.get("wake_session_id") or "").strip()
    if session_id:
        cmd.extend(["--session", session_id])
    if fields.get("wake_cwd"):
        cmd.extend(["--dir", fields["wake_cwd"]])
    if fields.get("wake_model"):
        cmd.extend(["--model", fields["wake_model"]])
    if fields.get("wake_agent"):
        cmd.extend(["--agent", fields["wake_agent"]])

    cmd.append(prompt)

    returncode, stdout, stderr = _run_process(cmd, timeout=timeout)
    if returncode is None:
        return {"ok": False, "delivery": "submission_unknown", "output": f"OpenCode run timed out after {timeout}s; execution is unconfirmed"}
    return {"ok": returncode == 0, "output": _combined_output(stdout, stderr)}


def _run_targeted_agent(client: str, reminder: dict, fields: dict, store: Store,
                        *, timeout: int = 300) -> dict:
    """Documented headless resume surfaces, never an active-session injection."""
    problem = _wake_argv_problem(fields)
    if problem:
        return {"ok": False, "terminal": True, "output": f"Refused: {problem}"}
    executables, prefix, session_flag = {
        "antigravity": (("agy",), ["-p"], "--conversation"),
        "cursor": (("cursor-agent", "agent"), ["-p"], "--resume"),
        "muse": (("muse",), ["exec"], "--session-id"),
        "grok": (("grok",), ["-p"], "--resume"),
    }[client]
    cli = next(filter(None, map(_resolve_cli, executables)), None)
    if cli is None:
        return _missing_cli(executables[0])
    # Installed versions must advertise the documented transport. A similarly
    # named executable or older IDE launcher must not start a fresh session.
    help_cmd = [cli, "exec", "--help"] if client == "muse" else [cli, "--help"]
    code, help_out, help_err = _run_process(help_cmd, timeout=min(timeout, 10))
    help_text = help_out + help_err
    if code != 0 or session_flag not in help_text:
        return {"ok": False, "terminal": True,
                "output": f"Installed {client} CLI does not advertise supported session resume"}
    cmd = [cli, *prefix, _build_agent_prompt(reminder, fields, store)]
    if fields.get("wake_session_id"):
        cmd.extend([session_flag, fields["wake_session_id"]])
    if fields.get("wake_model"):
        cmd.extend(["--model", fields["wake_model"]])
    code, stdout, stderr = _run_process(cmd, timeout=timeout, cwd=fields.get("wake_cwd") or None)
    if code is None:
        return {"ok": False, "delivery": "submission_unknown",
                "output": f"{client} run timed out; inspect the target before retrying"}
    return {"ok": code == 0, "output": _combined_output(stdout, stderr)}
