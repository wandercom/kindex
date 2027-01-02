"""Short-lived coordination state for agents.

Coordination nodes are operational state, not durable knowledge. They live in
the same Store so MCP clients and CLI users can share them, but cleanup/end
paths clear message bodies and archive expired conversations.
"""

from __future__ import annotations

import datetime
import re
import sqlite3
from copy import copy
from typing import TYPE_CHECKING

from .trust import holds, state_mark, state_of, with_state

if TYPE_CHECKING:
    from .store import Store

_DEFAULT_TTL_MINUTES = 240

#: The longest a conversation or a standing inject may live. Every post slides
#: a conversation's expiry, so without a ceiling a poster could keep one (and
#: its standing injects) in every member's context indefinitely.
MAX_TTL_MINUTES = 7 * 24 * 60


def _now_dt() -> datetime.datetime:
    return datetime.datetime.now()


def _now() -> str:
    return _now_dt().isoformat(timespec="seconds")


def _checked_ttl(ttl_minutes: int) -> int:
    if isinstance(ttl_minutes, bool) or not isinstance(ttl_minutes, int):
        raise ValueError("ttl_minutes must be a whole number of minutes")
    if ttl_minutes > MAX_TTL_MINUTES:
        raise ValueError(f"ttl_minutes cannot exceed {MAX_TTL_MINUTES} (7 days)")
    return ttl_minutes


def _expires_at(ttl_minutes: int | None) -> str:
    ttl = _DEFAULT_TTL_MINUTES if ttl_minutes is None else min(ttl_minutes, MAX_TTL_MINUTES)
    return (_now_dt() + datetime.timedelta(minutes=ttl)).isoformat(timespec="seconds")


def _ttl_from_extra(extra: dict) -> int:
    ttl = extra.get("ttl_minutes")
    if isinstance(ttl, int) and not isinstance(ttl, bool):
        return min(ttl, MAX_TTL_MINUTES)

    # Legacy conversations did not store ttl_minutes. Preserve the configured
    # lifetime when it can be inferred from the original timestamps.
    try:
        created = datetime.datetime.fromisoformat(extra.get("created_at", ""))
        expires = datetime.datetime.fromisoformat(extra.get("expires_at", ""))
        inferred = int((expires - created).total_seconds() / 60)
        if inferred > 0:
            return min(inferred, MAX_TTL_MINUTES)
    except (TypeError, ValueError):
        pass
    return _DEFAULT_TTL_MINUTES


def render_field(value: object, limit: int = 80) -> str:
    """Peer-supplied collab text as it may appear in hook context: one line,
    bounded, and unable to open or close a tag (an author, lock holder or
    message could otherwise end the context envelope or forge a heading)."""
    text = " ".join(str(value or "").split())[:limit]
    return text.replace("<", "\u2039").replace(">", "\u203a").replace("#", "\uff03")


def _slug(name: str) -> str:
    name = name.strip().lower()
    name = re.sub(r"[^a-z0-9\s-]", "", name)
    name = re.sub(r"[\s_]+", "-", name)
    return name.strip("-")


def _is_expired(value: str | None) -> bool:
    if not value:
        return False
    try:
        return datetime.datetime.fromisoformat(value) <= _now_dt()
    except ValueError:
        return False


def _member_entry(agent: str) -> dict:
    return {"agent": agent, "joined_at": _now(), "last_read_id": 0}


def _members_of(extra: dict) -> list[dict]:
    return [m for m in (extra.get("members") or []) if isinstance(m, dict)]


def _participants(extra: dict) -> set[str]:
    """The creator and every member: the agents a conversation belongs to."""
    names = {str(m.get("agent") or "").strip() for m in _members_of(extra)}
    names.add(str(extra.get("created_by") or "").strip())
    names.discard("")
    return names


def _require_participant(extra: dict, actor: str, verb: str) -> None:
    """Refuse an actor who is neither the creator nor a member. A conversation
    that records no participants (created without an agent) has nobody to
    check against, so anyone may act on it."""
    participants = _participants(extra)
    if participants and (actor or "").strip() not in participants:
        raise ValueError(
            f"Only the conversation's creator or members may {verb} it "
            f"({actor or 'an unnamed agent'} is neither; join it first)")


def _inject_live(entry: dict) -> bool:
    return not _is_expired(entry.get("expires_at"))


def create_conversation(
    store: Store,
    name: str,
    *,
    task_id: str | None = None,
    ttl_minutes: int = 240,
    project_path: str | None = None,
    created_by: str = "",
) -> str:
    """Create a short-lived coordination conversation."""
    conv_name = _slug(name)
    if not conv_name:
        raise ValueError("Conversation name cannot be empty")
    ttl_minutes = _checked_ttl(ttl_minutes)
    # Starting a conversation is a write anyway, so it also archives expired
    # ones; without it only the daemon did, and a machine without the cron job
    # kept every expired room active.
    cleanup_expired_conversations(store)

    extra = {
        "coord_kind": "conversation",
        "coord_status": "active",
        "name": conv_name,
        "task_id": task_id or "",
        "project_path": project_path or "",
        "created_by": created_by,
        "created_at": _now(),
        "ttl_minutes": ttl_minutes,
        "expires_at": _expires_at(ttl_minutes),
        "messages": [],
        "members": [_member_entry(created_by)] if created_by else [],
        "resources": [],
        "inject_messages": [],
        "last_inject_id": 0,
    }
    # One live conversation per name: a second one with the same name took
    # over every name-addressed post, read, inject and end, while members
    # of the first kept seeing it in their hooks with nothing unread.
    conn = store.conn
    conn.execute("BEGIN IMMEDIATE")
    try:
        existing = _live_named(store, conv_name)
        if existing:
            raise ValueError(
                f"A conversation named '{conv_name}' is already active "
                f"({existing[0]['id']}); join it or end it first")
        _ensure_inject_counter_triggers(conn)
        conv_id = store.add_node(
            conv_name,
            node_type="coordination",
            content="Short-lived agent coordination state.",
            weight=0.01,
            prov_activity="coordination",
            prov_source=project_path or "",
            prov_who=[created_by] if created_by else [],
            extra=extra,
        )
    except BaseException:
        if conn.in_transaction:
            conn.rollback()
        raise
    if task_id and store.get_node(task_id):
        store.add_edge(conv_id, task_id, "context_of", weight=0.4)
    return conv_id


def get_conversation(store: Store, ref: str) -> dict | None:
    """Find a coordination conversation by id or normalized name."""
    node = store.get_node(ref)
    if node and node.get("type") == "coordination":
        return node

    name = _slug(ref)
    named = _named(store, name)
    live = [row for row in named if _is_live(row)]
    if len(live) > 1:
        raise ValueError(
            f"More than one active conversation is named '{name}' "
            f"({', '.join(row['id'] for row in live)}); use its id")
    if live:
        return live[0]
    # An expired one is still found, so the caller can say it expired.
    return named[0] if named else None


def _named(store: Store, name: str) -> list[dict]:
    """Every active conversation row with this name, newest first. Asked of
    the database by name: a window of recent rows could miss a live
    namesake behind newer expired ones."""
    rows = store.conn.execute(
        "SELECT * FROM nodes WHERE type = 'coordination' AND status = 'active' "
        "AND json_valid(extra) "
        "AND json_extract(extra, '$.coord_kind') = 'conversation' "
        "AND json_extract(extra, '$.name') = ? "
        "ORDER BY updated_at DESC, id",
        (name,),
    ).fetchall()
    return [store._row_to_dict(row) for row in rows]


def _is_live(row: dict) -> bool:
    extra = row.get("extra") or {}
    return (extra.get("coord_status", "active") == "active"
            and not _is_expired(extra.get("expires_at")))


def _live_named(store: Store, name: str) -> list[dict]:
    """Active, unexpired conversations with this name."""
    return [row for row in _named(store, name) if _is_live(row)]


def list_conversations(
    store: Store,
    *,
    status: str = "active",
    project_path: str | None = None,
    task_id: str | None = None,
    limit: int = 20,
) -> list[dict]:
    """List coordination conversations, newest first.

    Filtered in the database rather than from a window of rows, so a large
    store cannot hide one. An expired conversation is not listed as active,
    whether or not it has been archived yet.
    """
    rows = _conversation_rows(
        store, status=status, project_path=project_path, task_id=task_id)
    if status == "active":
        rows = [row for row in rows if _is_live(row) and holds(row)]
    return with_state(store, rows[:limit])


def _conversation_rows(
    store: Store,
    *,
    status: str = "active",
    project_path: str | None = None,
    task_id: str | None = None,
    member: str | None = None,
) -> list[dict]:
    q = ("SELECT * FROM nodes WHERE type = 'coordination' AND json_valid(extra) "
         "AND json_extract(extra, '$.coord_kind') = 'conversation'")
    params: list = []
    if status == "active":
        q += " AND status = 'active'"
    if status != "all":
        q += " AND json_extract(extra, '$.coord_status') = ?"
        params.append(status)
    if project_path:
        q += " AND json_extract(extra, '$.project_path') = ?"
        params.append(project_path)
    if task_id:
        q += " AND json_extract(extra, '$.task_id') = ?"
        params.append(task_id)
    if member:
        q += (" AND EXISTS (SELECT 1 FROM json_each(extra, '$.members') AS m "
              "WHERE json_valid(m.value) AND json_extract(m.value, '$.agent') = ?)")
        params.append(member)
    q += " ORDER BY updated_at DESC, id"
    return [store._row_to_dict(row) for row in store.conn.execute(q, params).fetchall()]


def _join_deadline(value: str | None) -> datetime.datetime | None:
    """Parse explicit offsets for admission without changing shared expiry rules."""
    if not value:
        return None
    try:
        return datetime.datetime.fromisoformat(value)
    except ValueError:
        return None


def join_conversation(store: Store, conversation: str, agent: str) -> dict:
    """Join a live conversation as a member. Idempotent; returns the member entry."""
    agent = (agent or "").strip()
    if not agent:
        raise ValueError("Agent is required to join a conversation")
    try:
        node = get_conversation(store, conversation)
    except TypeError:
        # Name lookup compares local wall time with the stored deadline.
        # Diagnose an expired offset without admitting anyone on a failed lookup.
        named = _named(store, _slug(conversation))
        if len(named) != 1:
            raise
        deadline = _join_deadline(named[0]["extra"].get("expires_at"))
        if deadline and deadline.tzinfo and deadline <= _now_dt().astimezone(deadline.tzinfo):
            raise ValueError(f"Conversation expired: {conversation}") from None
        raise
    if not node:
        raise ValueError(f"Conversation not found: {conversation}")

    joined: dict = {}

    def _mutate(extra: dict) -> None:
        if extra.get("coord_status") != "active":
            raise ValueError(f"Conversation is not active: {conversation}")
        members = _members_of(extra)
        existing = next((m for m in members if m.get("agent") == agent), None)
        entry = existing if existing is not None else _member_entry(agent)
        # The room can expire while scanning members or preparing the entry.
        deadline = _join_deadline(extra.get("expires_at"))
        if deadline is not None:
            now = _now_dt()
            if deadline.tzinfo is not None:
                now = now.astimezone(deadline.tzinfo)
            if deadline <= now:
                raise ValueError(f"Conversation expired: {conversation}")
        if existing is None:
            members.append(entry)
        extra["members"] = members
        joined["member"] = entry

    store.atomic_extra_update(node["id"], _mutate)
    return joined["member"]


def post_message(
    store: Store,
    conversation: str,
    author: str,
    body: str,
    *,
    ttl_minutes: int | None = None,
    to: str | None = None,
) -> dict:
    """Append a message to a live coordination conversation.

    ``to`` targets a specific agent (broadcast when omitted); targeting is
    advisory — everyone can read the room, but unread counts and injection
    only deliver targeted messages to their addressee.
    """
    if not author.strip():
        raise ValueError("Message author is required")
    if not body.strip():
        raise ValueError("Message body is required")
    if ttl_minutes is not None:
        ttl_minutes = _checked_ttl(ttl_minutes)
    node = get_conversation(store, conversation)
    if not node:
        raise ValueError(f"Conversation not found: {conversation}")

    snapshot = node.get("extra") or {}
    if snapshot.get("coord_status") != "active":
        raise ValueError(f"Conversation is not active: {conversation}")
    if _is_expired(snapshot.get("expires_at")):
        _archive_conversation(store, node, summary="Expired before post", expired_only=True)
        raise ValueError(f"Conversation expired: {conversation}")

    posted: dict = {}

    def _mutate(extra: dict) -> None:
        if extra.get("coord_status") != "active":
            raise ValueError(f"Conversation is not active: {conversation}")
        messages = list(extra.get("messages") or [])
        message = {
            "id": max(
                (int(m.get("id", 0)) for m in messages if isinstance(m, dict)),
                default=0,
            ) + 1,
            "at": _now(),
            "author": author.strip(),
            "body": body.strip(),
        }
        if to and to.strip():
            message["to"] = to.strip()
        messages.append(message)
        extra["messages"] = messages
        ttl = ttl_minutes if ttl_minutes is not None else _ttl_from_extra(extra)
        extra["ttl_minutes"] = ttl
        extra["expires_at"] = _expires_at(ttl)
        posted["message"] = message

    store.atomic_extra_update(node["id"], _mutate)
    return posted["message"]


def read_messages(
    store: Store,
    conversation: str,
    *,
    since_id: int | None = None,
    limit: int = 50,
    agent: str | None = None,
) -> dict:
    """Read messages from a coordination conversation.

    When ``agent`` is given and is a member and ``since_id`` is omitted,
    delivery is contiguous from their read cursor (oldest first, up to
    ``limit``), so a backlog larger than ``limit`` is never skipped —
    repeated reads paginate forward and the cursor (``last_read_id``)
    advances only past messages actually returned. An explicit ``since_id``
    is honoured as given (it used to be raised to the cursor, so a re-read
    from 0 found nothing) and leaves the cursor alone. Agentless (or
    non-member) reads keep the newest window and never touch cursors.
    """
    node = get_conversation(store, conversation)
    if not node:
        raise ValueError(f"Conversation not found: {conversation}")
    extra = node.get("extra") or {}

    agent = (agent or "").strip()
    mine = None
    if agent:
        mine = next(
            (m for m in _members_of(extra) if m.get("agent") == agent), None)

    cursor_read = mine is not None and since_id is None
    floor = int(since_id or 0)
    if cursor_read:
        floor = int(mine.get("last_read_id", 0) or 0)
    all_messages = [m for m in extra.get("messages", []) if isinstance(m, dict)]
    messages = [m for m in all_messages if int(m.get("id", 0)) > floor]
    total = len(messages)
    if mine is not None:
        # Member read: oldest-first slice from the floor — contiguous.
        returned = messages[:limit]
    else:
        # Agentless/legacy read: newest window, no cursor to maintain.
        returned = messages[-limit:]

    if cursor_read and returned:
        max_seen = max(int(m.get("id", 0)) for m in returned)
        if max_seen > int(mine.get("last_read_id", 0) or 0):

            def _mutate(e: dict) -> None:
                members = _members_of(e)
                for member in members:
                    if member.get("agent") == agent:
                        if max_seen > int(member.get("last_read_id", 0) or 0):
                            member["last_read_id"] = max_seen
                            e["members"] = members
                        return

            store.atomic_extra_update(node["id"], _mutate)

    return {
        "id": node["id"],
        "name": extra.get("name", node["title"]),
        "status": extra.get("coord_status", "active"),
        "task_id": extra.get("task_id", ""),
        "expires_at": extra.get("expires_at", ""),
        "state": state_of(store, node).text(),
        "messages": returned,
        "total": total,
        "remaining": total - len(returned),
        "remaining_kind": "newer" if mine is not None else "older",
        "already_read": (len(all_messages) - total) if cursor_read else 0,
        # An explicit read does not move the cursor, so it names where the
        # next page starts.
        "next_since_id": (
            max(int(m.get("id", 0)) for m in returned)
            if mine is not None and not cursor_read and returned else None
        ),
    }


def attach_resource(store: Store, conversation: str, node_id: str) -> list:
    """Attach a graph node to a conversation as a shared resource.

    Validates the node exists; idempotent. Returns the resource id list.
    """
    node = get_conversation(store, conversation)
    if not node:
        raise ValueError(f"Conversation not found: {conversation}")
    resource = store.get_node(node_id)
    if not resource:
        raise ValueError(f"Node not found: {node_id}")
    rid = resource["id"]

    result: dict = {}

    def _mutate(extra: dict) -> None:
        resources = list(extra.get("resources") or [])
        if rid not in resources:
            resources.append(rid)
        extra["resources"] = resources
        result["resources"] = resources

    store.atomic_extra_update(node["id"], _mutate)
    return result["resources"]


# Legacy conversations lost all evidence of cleared IDs. Reserve a range
# beyond plausible legacy counts, with room to grow within JSON-safe integers.
_LEGACY_INJECT_ID_FLOOR = 1 << 48


def _ensure_inject_counter_triggers(conn: sqlite3.Connection) -> None:
    """Remember appends by older clients in the same transaction as their write.

    Legacy writers append the highest ID but leave the counter unchanged.
    Once they clear that entry there is no way to infer its ID on reopen.
    Install inside the conversation write transaction so other handles see
    the trigger as soon as a counter becomes visible.
    """
    # A stale whole-extra replacement through update_node must not undo
    # an allocation. Only a new highest message can advance the counter.
    conn.execute("""
        CREATE TRIGGER IF NOT EXISTS coordination_inject_guard
        BEFORE UPDATE OF extra ON nodes
        WHEN OLD.type = 'coordination' AND json_valid(OLD.extra)
          AND json_extract(OLD.extra, '$.last_inject_id') > 0
          AND (json_type(NEW.extra, '$.last_inject_id') IS NOT 'integer'
            OR json_extract(NEW.extra, '$.last_inject_id')
                < json_extract(OLD.extra, '$.last_inject_id')
            OR (json_extract(NEW.extra, '$.last_inject_id')
                > json_extract(OLD.extra, '$.last_inject_id')
              AND json_extract(NEW.extra, '$.last_inject_id')
                  IS NOT json_extract(NEW.extra, '$.inject_messages[#-1].id')))
        BEGIN
            SELECT RAISE(ABORT, 'Invalid standing message counter change');
        END
    """)
    conn.execute("""
        CREATE TRIGGER IF NOT EXISTS coordination_inject_counter
        AFTER UPDATE OF extra ON nodes
        WHEN NEW.type = 'coordination' AND json_valid(NEW.extra)
          AND json_type(NEW.extra, '$.inject_messages[#-1].id') = 'integer'
          AND json_extract(NEW.extra, '$.inject_messages[#-1].id')
              > json_extract(NEW.extra, '$.last_inject_id')
        BEGIN
            UPDATE nodes SET extra = json_set(
                NEW.extra, '$.last_inject_id',
                json_extract(NEW.extra, '$.inject_messages[#-1].id')
            ) WHERE id = NEW.id;
        END
    """)
    # A legacy append always raises the last live ID, even if it also
    # prunes expired entries. A clear can only lower it or leave it alone.
    # Use a separate trigger so stores with the original trigger upgrade too.
    conn.execute("""
        CREATE TRIGGER IF NOT EXISTS coordination_inject_reuse
        AFTER UPDATE OF extra ON nodes
        WHEN NEW.type = 'coordination' AND json_valid(NEW.extra) AND json_valid(OLD.extra)
          AND json_extract(NEW.extra, '$.last_inject_id')
              = json_extract(OLD.extra, '$.last_inject_id')
          AND json_type(NEW.extra, '$.inject_messages[#-1].id') = 'integer'
          AND json_extract(NEW.extra, '$.inject_messages[#-1].id')
              BETWEEN coalesce(json_extract(OLD.extra, '$.inject_messages[#-1].id'), 0) + 1
                  AND json_extract(OLD.extra, '$.last_inject_id')
        BEGIN
            UPDATE nodes SET extra = json_set(
                NEW.extra,
                '$.inject_messages[#-1].id', json_extract(OLD.extra, '$.last_inject_id') + 1,
                '$.last_inject_id', json_extract(OLD.extra, '$.last_inject_id') + 1
            ) WHERE id = NEW.id;
        END
    """)


def _inject_id(message: dict) -> int | None:
    try:
        return int(message["id"])
    except (KeyError, TypeError, ValueError, OverflowError):
        # Unnumbered legacy entries can still be cleared by owner or in bulk.
        return None


def _last_inject_id(extra: dict, msgs: list[dict]) -> int:
    # Include surviving entries before a clear or expiry pruning discards them.
    return max(
        int(extra.get("last_inject_id", _LEGACY_INJECT_ID_FLOOR)),
        max((_inject_id(m) or 0 for m in msgs), default=0),
    )


def set_inject_message(
    store: Store,
    conversation: str,
    text: str,
    set_by: str,
    to: str | None = None,
    *,
    ttl_minutes: int | None = None,
    authorize: bool = False,
) -> dict:
    """Set a standing inject message — surfaced into member sessions by hooks.

    It expires after ``ttl_minutes`` (the conversation's TTL by default, at
    most ``MAX_TTL_MINUTES``). With ``authorize``, ``set_by`` must be the
    creator or a member.
    """
    text = (text or "").strip()
    if not text:
        raise ValueError("Inject message text is required")
    if ttl_minutes is not None:
        ttl_minutes = _checked_ttl(ttl_minutes)
    node = get_conversation(store, conversation)
    if not node:
        raise ValueError(f"Conversation not found: {conversation}")

    created: dict = {}

    def _mutate(extra: dict) -> None:
        if extra.get("coord_status") != "active":
            raise ValueError(f"Conversation is not active: {conversation}")
        if authorize:
            _require_participant(extra, set_by, "set standing messages on")
        msgs = [m for m in (extra.get("inject_messages") or [])
                if isinstance(m, dict)]
        ttl = ttl_minutes if ttl_minutes is not None else _ttl_from_extra(extra)
        _ensure_inject_counter_triggers(store.conn)
        extra["last_inject_id"] = _last_inject_id(extra, msgs) + 1
        entry = {
            "id": extra["last_inject_id"],
            "text": text,
            "to": (to or "").strip(),
            "set_by": (set_by or "").strip(),
            "created_at": _now(),
            "expires_at": _expires_at(ttl),
        }
        # Expired entries are dropped when the list is next written.
        msgs = [m for m in msgs if _inject_live(m)]
        msgs.append(entry)
        extra["inject_messages"] = msgs
        created["entry"] = entry

    store.atomic_extra_update(node["id"], _mutate)
    return created["entry"]


def clear_inject_messages(
    store: Store, conversation: str, message_id: int | None = None,
    *, actor: str | None = None,
) -> int:
    """Clear one (by id) or all standing inject messages. Returns count cleared.

    With ``actor``, only a participant may clear, and only the creator may
    clear another agent's message: clearing "all" as anyone else clears that
    agent's own messages. Without ``actor`` (the operator) nothing is checked.
    """
    node = get_conversation(store, conversation)
    if not node:
        raise ValueError(f"Conversation not found: {conversation}")

    cleared = {"count": 0}

    def _mutate(extra: dict) -> None:
        msgs = [m for m in (extra.get("inject_messages") or [])
                if isinstance(m, dict)]
        mine = None
        if actor is not None:
            _require_participant(extra, actor, "clear standing messages on")
            creator = str(extra.get("created_by") or "").strip()
            if not creator or creator != actor.strip():
                mine = actor.strip()
        if message_id is not None:
            mid = int(message_id)
            target = [m for m in msgs if _inject_id(m) == mid]
            if mine is not None and any(
                    (m.get("set_by") or "").strip() != mine for m in target):
                raise ValueError(
                    f"Standing message #{message_id} was set by another agent; "
                    "only it or the conversation's creator may clear it")
            kept = [m for m in msgs if _inject_id(m) != mid]
        elif mine is not None:
            kept = [m for m in msgs if (m.get("set_by") or "").strip() != mine]
        else:
            kept = []
        cleared["count"] = len(msgs) - len(kept)
        _ensure_inject_counter_triggers(store.conn)
        extra["last_inject_id"] = _last_inject_id(extra, msgs)
        extra["inject_messages"] = kept

    store.atomic_extra_update(node["id"], _mutate)
    return cleared["count"]


def list_inject_messages(store: Store, conversation: str) -> list:
    """List a conversation's standing inject messages that have not expired."""
    node = get_conversation(store, conversation)
    if not node:
        raise ValueError(f"Conversation not found: {conversation}")
    extra = node.get("extra") or {}
    return [m for m in (extra.get("inject_messages") or [])
            if isinstance(m, dict) and _inject_live(m)]


def active_collabs_for_agent(store: Store, agent: str,
                             skipped: list | None = None) -> list[dict]:
    """Live collab summaries for an agent — feeds prime/prompt-check hooks.

    One query for the agent's live conversations; each is processed inside
    its own try/except so a malformed one cannot break the hook path. A
    skipped conversation is appended to ``skipped`` as ``(id, error)`` for a
    hook that records its failures once, at the end; without ``skipped`` it
    is recorded in the degraded ledger at once.
    Returns, per conversation the agent is a member of:
    {name, node_id, task_id, focus, unread_count, inject_messages,
     locked_resources, members}.
    """
    from .store import active_lock

    agent = (agent or "").strip()
    if not agent:
        return []

    collabs = []
    try:
        rows = _conversation_rows(store, status="active", member=agent)
    except sqlite3.Error:
        # Should a members value defeat json_each, read every active
        # conversation instead; a failure here is the caller's to report.
        rows = _conversation_rows(store, status="active")
    for row in rows:
        try:
            extra = row.get("extra") or {}
            if _is_expired(extra.get("expires_at")):
                continue
            members = _members_of(extra)
            me = next((m for m in members if m.get("agent") == agent), None)
            if me is None:
                continue

            last_read = int(me.get("last_read_id", 0) or 0)
            unread = 0
            for msg in extra.get("messages") or []:
                if not isinstance(msg, dict):
                    continue
                if int(msg.get("id", 0)) <= last_read:
                    continue
                to = (msg.get("to") or "").strip()
                if to and to != agent:
                    continue
                unread += 1

            injects = [
                m for m in (extra.get("inject_messages") or [])
                if isinstance(m, dict) and _inject_live(m)
                and (not (m.get("to") or "").strip() or m.get("to") == agent)
            ]

            # Hook paths only display these nodes, so they are read without
            # get_node's last_accessed write.
            locked_resources = []
            for rid in extra.get("resources") or []:
                resource = store.peek_node(rid)
                if not resource:
                    continue
                lock = active_lock(resource)
                if lock:
                    locked_resources.append({
                        "node_id": rid,
                        "title": resource.get("title", rid),
                        "holder": lock.get("agent", ""),
                    })

            task_id = extra.get("task_id") or ""
            focus = ""
            if task_id:
                task = store.peek_node(task_id)
                focus = task["title"] if task else task_id

            collabs.append({
                "name": extra.get("name", row.get("title", "")),
                "node_id": row["id"],
                "task_id": task_id,
                "focus": focus,
                "unread_count": unread,
                "inject_messages": injects,
                "locked_resources": locked_resources,
                "members": [m.get("agent", "") for m in members],
            })
        except Exception as error:
            # A malformed conversation never breaks the hook path, but it is
            # reported rather than silently dropped.
            if skipped is None:
                _record_collab_degraded(store, error, row.get("id"))
            else:
                skipped.append((row.get("id"), error))
            continue
    collabs.sort(key=lambda c: c["name"])
    return collabs


def skipped_conversation_error(conversation_id: str | None, error: Exception) -> RuntimeError:
    where = f" in conversation {conversation_id}" if conversation_id else ""
    return RuntimeError(f"{type(error).__name__}{where}: {error}")


def _record_collab_degraded(store: Store, error: Exception,
                            conversation_id: str | None = None) -> None:
    try:
        from .config import record_degraded
        record_degraded("collab", skipped_conversation_error(conversation_id, error),
                        config=store.config)
    except Exception:
        pass


def end_conversation(store: Store, conversation: str, *, summary: str = "",
                     actor: str | None = None) -> dict | None:
    """Archive a coordination conversation and clear transient message bodies.

    Ending one that has already ended changes nothing (its retained
    ``message_count`` stays). With ``actor``, only the creator or a member may
    end a live conversation; an expired one may be ended by anyone. Without
    ``actor`` (the operator, or expiry) nothing is checked.
    """
    node = get_conversation(store, conversation)
    if not node:
        return None
    if (node.get("extra") or {}).get("coord_status") == "ended":
        return node

    _archive_conversation(store, node, summary=summary, actor=actor)
    return store.peek_node(node["id"])


class _SkipExpiry(Exception):
    """Roll back atomic_extra_update without touching updated_at."""


class _ArchiveTransaction:
    """Let update_node execute inside the enclosing atomic_extra_update."""

    def __init__(self, connection: sqlite3.Connection):
        self.execute = connection.execute

    def commit(self) -> None:
        """Only the outer transaction commits, after message cleanup."""


def _archive_conversation(store: Store, node: dict, *, summary: str,
                          expired_only: bool = False,
                          actor: str | None = None) -> bool:
    """Return whether this writer archived an active conversation."""
    ended = False
    content = summary or node.get("content") or "Ended coordination conversation."

    def _mutate(extra: dict) -> None:
        nonlocal ended
        if expired_only:
            # A post or another sweeper may have won since selection.
            if (extra.get("coord_status") != "active"
                    or not _is_expired(extra.get("expires_at"))):
                raise _SkipExpiry
            current = store.peek_node(node["id"])
            if not current or current["type"] != "coordination":
                raise _SkipExpiry
            if current["status"] == "active":
                # Use a private view so the original Store retains ownership
                # of the transaction and logs only after a successful commit.
                archive = copy(store)
                archive._conn = _ArchiveTransaction(store.conn)
                archive.update_node(node["id"], _log_activity=False,
                                    status="archived", content=content)
                ended = True
            elif current["status"] != "archived":
                raise _SkipExpiry
            # Generic archival leaves messages behind. Finish cleanup without
            # replacing its summary or counting a second archive.
        else:
            if extra.get("coord_status") == "ended":
                return
            if actor is not None and _is_live({"extra": extra}):
                _require_participant(extra, actor, "end")
            ended = True
        extra["coord_status"] = "ended"
        extra["ended_at"] = _now()
        if actor:
            extra["ended_by"] = actor.strip()
        extra["message_count"] = len(extra.get("messages") or [])
        extra["messages"] = []

    try:
        store.atomic_extra_update(node["id"], _mutate)
    except _SkipExpiry:
        return False
    except KeyError:
        # Another writer may have deleted the room after selection.
        if expired_only and store.peek_node(node["id"]) is None:
            return False
        raise
    if ended and expired_only:
        store._log("update_node", node["id"], "", details={"fields": ["status", "content"]})
    elif ended:
        store.update_node(node["id"], status="archived", content=content)
    return ended


def cleanup_expired_conversations(store: Store) -> int:
    """Archive expired coordination conversations and clear messages."""
    count = 0
    for node in _conversation_rows(store, status="active"):
        extra = node.get("extra") or {}
        if _is_expired(extra.get("expires_at")):
            if _archive_conversation(
                store, node, summary="Expired coordination conversation.", expired_only=True
            ):
                count += 1
    return count


def format_conversations(conversations: list[dict]) -> str:
    if not conversations:
        return "No coordination conversations found."
    lines = []
    for conv in conversations:
        extra = conv.get("extra") or {}
        messages = extra.get("messages") or []
        task = f" task:{extra.get('task_id')[:12]}" if extra.get("task_id") else ""
        lines.append(
            f"  [{extra.get('coord_status', '?')}] {extra.get('name', conv['title'])}"
            f"{task} messages:{len(messages)} expires:{extra.get('expires_at', '')}"
            f" {conv['id'][:12]}"
            f"{state_mark(conv) if extra.get('coord_status') != 'ended' else ''}"
        )
    return "\n".join(lines)


def format_messages(payload: dict, *, since_flag: str = "since_id=") -> str:
    """Render a read. ``since_flag`` is how the caller names the since id
    ("since_id=" for the MCP tool, "--since-id " for the CLI)."""
    messages = payload.get("messages") or []
    mark = state_mark(payload) if payload.get("status") != "ended" else ""
    if not messages:
        earlier = int(payload.get("already_read") or 0)
        if earlier:
            return (f"No new messages ({earlier} already read; "
                    f"pass {since_flag}0 to read them again).{mark}")
        return f"No messages.{mark}"
    lines = [
        f"Conversation: {payload.get('name')} ({payload.get('status')}){mark}",
        f"Expires: {payload.get('expires_at', '')}",
    ]
    for msg in messages:
        target = f" -> {msg['to']}" if msg.get("to") else ""
        lines.append(
            f"  #{msg.get('id')} {msg.get('at')} {msg.get('author')}{target}: {msg.get('body')}"
        )
    remaining = int(payload.get("remaining") or 0)
    if remaining > 0:
        kind = payload.get("remaining_kind") or "more"
        if payload.get("next_since_id") is not None:
            hint = f"pass {since_flag}{payload['next_since_id']} to continue"
        elif kind == "newer":
            hint = "read again to continue"
        else:
            hint = f"pass {since_flag.rstrip('= ')} or a larger limit to see them"
        lines.append(
            f"  (showing {len(messages)} of {payload.get('total', len(messages))}"
            f" — {remaining} {kind} message(s) not shown; {hint})"
        )
    return "\n".join(lines)
