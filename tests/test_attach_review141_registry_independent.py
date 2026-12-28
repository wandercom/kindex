"""Finding 2: reading a WAL-mode registry without touching it (ruling R2, amended).

Authority: normative (docs/attach.md "writes no file, makes no directory").
Registries are made with the real writer (`supervisor_health.record`) and SQLite
itself, in a temporary health directory; the directory listing and the bytes of
the `.sqlite3` file are compared before and after the command.

(1) A WAL registry closed cleanly (no `-wal`, no `-shm`) is read like any other:
    `registry.state` is `present`, the counts are right, nothing changes.
(2) A WAL registry another connection holds open, with committed events only in
    the `-wal` file: no file is created, no byte of the `.sqlite3` file changes,
    and the report either includes those events or is `unreadable`
    (`no-evidence` / `registry-unreadable` for every harness but Muse); `present`
    with counts that leave them out is wrong.
(3) Guard: a rollback-journal registry left with a hot journal is `unreadable`
    and untouched; no read-only reader can roll it back.

Falsifiers: (1) a read that leaves `health.sqlite3-wal` / `-shm` behind, as
`mode=ro` does on a closed WAL registry; (2) a reader that ignores the `-wal`
file and reports `present` with fewer events; (3) a reader that reports counts
from a half-written registry.
"""

import shutil
import sqlite3
from contextlib import closing

from kindex import supervisor_health

from test_attach_review141_helpers_independent import NOW, attach, box, check  # noqa: F401

UTC_0900 = "2026-12-28T09:00:00Z"


def _receipt(box, agent, session, kind, at, **details):
    scope = dict(project_path=str(box.home), agent=agent, session_id=session)
    supervisor_health.record(scope, kind, dict(timestamp=at, **details))


def _db(box):
    return box.health / "health.sqlite3"


def _listing(directory):
    return sorted(p.name for p in directory.iterdir())


def _unreadable_everywhere(data):
    assert data["registry"]["state"] == "unreadable"
    assert data["unattributed"] == {"sessions": 0, "tool_calls": 0}
    assert data["summary"]["used"] == 0
    for row in data["harnesses"]:
        use = row["use"]
        reason = "not-attributed" if row["harness"] == "muse" else "registry-unreadable"
        assert (use["state"], use["why"]) == ("no-evidence", reason), row["harness"]
        assert [use[k] for k in ("sessions", "hook_events", "tool_calls", "session_tags",
                                 "searches", "captures")] == [0] * 6
        assert use["last_use_at"] is None


def test_cleanly_closed_wal_registry_is_read_and_left_exactly_as_it_was(box):
    _receipt(box, "codex", "s1", "hook", "2026-12-28T08:00:00Z")
    _receipt(box, "codex", "s1", "use", UTC_0900, tool="search", outcome="success")
    with closing(sqlite3.connect(_db(box))) as conn:
        assert conn.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal"
    # Preconditions: really WAL (header versions 2), and closed cleanly.
    assert _db(box).read_bytes()[18:20] == b"\x02\x02"
    assert _listing(box.health) == ["health.sqlite3"]
    before = _db(box).read_bytes()

    data = check(box)

    assert _listing(box.health) == ["health.sqlite3"]
    assert _db(box).read_bytes() == before
    assert data["registry"]["state"] == "present"
    codex = next(h for h in data["harnesses"] if h["harness"] == "codex")["use"]
    assert codex == dict(state="used", why="", sessions=1, hook_events=1, tool_calls=1,
                         session_tags=0, searches=1, captures=0,
                         last_use_at="2026-12-28T09:00:00+00:00")
    assert data["summary"]["used"] == 1


def test_wal_registry_held_open_with_committed_events_in_the_wal_never_reports_less(box):
    _receipt(box, "codex", "s1", "use", "2026-12-28T08:00:00Z", tool="search", outcome="success")
    holder = sqlite3.connect(_db(box))
    try:
        assert holder.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal"
        holder.execute("PRAGMA wal_autocheckpoint=0")
        holder.execute("SELECT count(*) FROM events").fetchall()  # the holder now has the WAL open
        _receipt(box, "codex", "s2", "use", "2026-12-28T08:30:00Z", tool="search", outcome="success")
        _receipt(box, "codex", "s3", "use", UTC_0900, tool="add", outcome="success")
        wal = box.health / "health.sqlite3-wal"
        # Preconditions: the writer's own side files exist and hold the new events.
        assert wal.is_file() and wal.stat().st_size > 0
        assert (box.health / "health.sqlite3-shm").is_file()
        names = _listing(box.health)
        before = _db(box).read_bytes()

        data = check(box)

        assert _listing(box.health) == names
        assert _db(box).read_bytes() == before
    finally:
        holder.close()

    assert data["registry"]["state"] in {"present", "unreadable"}
    if data["registry"]["state"] == "unreadable":
        _unreadable_everywhere(data)
    else:
        codex = next(h for h in data["harnesses"] if h["harness"] == "codex")["use"]
        assert (codex["state"], codex["tool_calls"], codex["sessions"]) == ("used", 3, 3)
        assert codex["last_use_at"] == "2026-12-28T09:00:00+00:00"


def test_registry_with_a_hot_rollback_journal_is_unreadable_and_untouched(box, monkeypatch, tmp_path):
    """Guard: a half-written registry cannot be rolled back by a read-only reader."""
    builder = tmp_path / "builder-health"
    monkeypatch.setenv("KIN_HEALTH_DIR", str(builder))
    _receipt(box, "codex", "s1", "use", "2026-12-28T08:00:00Z", tool="search", outcome="success")
    monkeypatch.setenv("KIN_HEALTH_DIR", str(box.health))
    box.health.mkdir(parents=True, exist_ok=True)

    source = builder / "health.sqlite3"
    conn = sqlite3.connect(source, isolation_level=None)
    try:
        conn.execute("PRAGMA cache_size=10")
        conn.execute("PRAGMA cache_spill=1")
        conn.execute("BEGIN IMMEDIATE")
        filler = "y" * 2000
        conn.executemany(
            "INSERT INTO events(scope_id,kind,at,details) VALUES ('x','hook',1.0,?)",
            [(filler,)] * 4000)
        journal = builder / "health.sqlite3-journal"
        assert journal.is_file() and journal.stat().st_size > 0
        shutil.copyfile(source, _db(box))
        shutil.copyfile(journal, box.health / "health.sqlite3-journal")
        conn.execute("ROLLBACK")
    finally:
        conn.close()
    copied = box.health / "health.sqlite3-journal"
    assert copied.is_file() and copied.stat().st_size > 0
    names = _listing(box.health)
    before = {name: (box.health / name).read_bytes() for name in names}

    data = check(box)

    assert _listing(box.health) == names
    assert {name: (box.health / name).read_bytes() for name in names} == before
    _unreadable_everywhere(data)
