"""Timestamp every line a scheduled kin job writes to its log.

launchd and cron redirect a job's stdout/stderr straight into
``cron.log``, ``reminders.log`` and friends, so the log said what happened
but never when. Scheduled jobs set ``KIN_LOG_TIMESTAMPS=1``; ``kin`` then
prefixes each line with the local time its first character was written.
Interactive and piped output stay untouched because nothing sets the
variable there.

``install_from_env`` removes the variable from the environment once read,
so only the process whose stdout is the log stamps. A scheduled reminder
action launches agents whose ``kin`` hooks answer in JSON on a captured
stdout; an inherited opt-in would stamp that JSON and break it. Output a
child writes to the inherited log descriptor stays unstamped.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from datetime import datetime
from io import BytesIO, StringIO, TextIOWrapper
from threading import RLock, get_ident
from typing import Callable, TextIO

ENV_VAR = "KIN_LOG_TIMESTAMPS"

_FALSEY = frozenset({"", "0", "false", "no", "off"})


def enabled(environ: "os._Environ[str] | dict[str, str] | None" = None) -> bool:
    value = (os.environ if environ is None else environ).get(ENV_VAR, "")
    return value.strip().lower() not in _FALSEY


def _now() -> datetime:
    return datetime.now().astimezone()


@dataclass(eq=False)
class _Write:
    """Track each sink call by identity, even when its text repeats."""

    rendered: str
    prefix: str
    owner: int

    @property
    def ends_line(self) -> bool:
        return self.rendered.endswith("\n")


class TimestampedStream:
    """Text stream proxy that stamps the start of every line."""

    def __init__(self, stream: TextIO, clock: Callable[[], datetime] = _now):
        self._stream = stream
        self._clock = clock
        self._state_lock = RLock()
        self._at_line_start = True
        self._pending: list[_Write] = []
        self._cursor: int | None = None
        self._accepted_chars = 0

    def _stamp(self) -> str:
        return self._clock().isoformat(timespec="seconds") + " "

    def _render(self, text: str, at_line_start: bool) -> _Write:
        stamped = at_line_start
        out = []
        for line in text.splitlines(keepends=True):
            if at_line_start:
                out.append(self._stamp())
            out.append(line)
            at_line_start = line.endswith("\n")
        return _Write("".join(out), out[0] if stamped else "", get_ident())

    def _memory_buffer(self) -> bool:
        stream = self._stream
        return (
            isinstance(stream, StringIO)
            or (isinstance(stream, TextIOWrapper) and isinstance(stream.buffer, BytesIO))
        ) and stream.seekable() and stream.readable()

    def _position(self) -> int | None:
        stream = self._stream
        # tell() flushes a TextIOWrapper. Never probe a file or pipe, and
        # retain one origin for buffered text between observed overlaps.
        if isinstance(stream, TextIOWrapper):
            if not self._memory_buffer():
                return None
            if self._cursor is not None:
                return self._cursor
        tell = getattr(stream, "tell", None)
        if callable(tell):
            try:
                return tell()
            except (OSError, ValueError):
                # Iteration can disable tell() while writes still work.
                pass
        chunks = getattr(stream, "chunks", None)
        if isinstance(chunks, list):
            return len(chunks)
        return None

    def _observe_buffer(self, completed: _Write | None = None) -> None:
        """Account for complete writes in buffer order, independent of return order."""
        stream = self._stream
        if self._cursor is None:
            return
        end = stream.tell()
        try:
            stream.seek(self._cursor)
            # A text cursor can be a byte offset or an opaque cookie. Advance
            # by confirmed *characters*, including any buffered Unicode.
            if self._accepted_chars:
                stream.read(self._accepted_chars)
            start = stream.tell()
            tail = stream.read()
            if not tail or stream.tell() != end:
                return
        finally:
            stream.seek(end)

        # A single completed write may be identical to the delayed one.
        # Match the entire suffix before deciding which writer got there first.
        if completed is not None and tail == completed.rendered:
            accepted = [completed]
        elif tail == "".join(w.rendered for w in self._pending):
            accepted = self._pending.copy()
        elif tail == "".join(w.rendered for w in reversed(self._pending)):
            accepted = self._pending[::-1]
        else:
            return

        at_line_start = self._at_line_start
        parts = []
        for call in accepted:
            # A writer can be overtaken after formatting but before its
            # adapter appends. Only the first prefix can then be wrong.
            if at_line_start == bool(call.prefix):
                parts.append(call.rendered)
            else:
                if at_line_start:
                    parts.append(self._stamp())
                parts.append(call.rendered[len(call.prefix):])
            at_line_start = call.ends_line
        corrected = "".join(parts)
        if corrected != tail:
            # Edit the verified memory buffer without invoking the adapter's
            # write callback (and its side effects or rejection) a second time.
            stream.seek(start)
            if isinstance(stream, StringIO):
                StringIO.write(stream, corrected)
            else:
                TextIOWrapper.write(stream, corrected)
            stream.truncate()
        for call in accepted:
            self._pending.remove(call)
        self._at_line_start = at_line_start
        self._cursor = stream.tell()
        self._accepted_chars = 0

    def _observe_pending(self) -> bool:
        """Account for accepted writes and report whether progress is observable."""
        stream = self._stream
        if self._memory_buffer() and self._cursor is not None:
            self._observe_buffer()
            return True
        if self._cursor is not None:
            position = self._position()
            advanced = position is not None and position > self._cursor
        else:
            # Nonseekable append-only adapters can expose their accepted
            # text or chunks. Do not request a snapshot on ordinary writes.
            snapshot = getattr(stream, "getvalue", None)
            try:
                if callable(snapshot):
                    value = snapshot()
                    if not isinstance(value, (str, bytes)):
                        return False
                elif isinstance(stream, TextIOWrapper) and isinstance(stream.buffer, BytesIO):
                    stream.flush()
                    value = stream.buffer.getvalue().decode(stream.encoding)
                else:
                    return False
            except (OSError, ValueError):
                return False
            advanced = len(value) > self._accepted_chars
        if advanced:
            call = self._pending.pop()
            self._at_line_start = call.ends_line
            self._accepted_chars += len(call.rendered)
        return True

    def _finish(self, call: _Write, succeeded: bool, parent: _Write | None) -> None:
        if call not in self._pending:
            return  # Another writer has already observed this call's text.
        if not succeeded:
            self._pending.remove(call)
            return
        overlapped = len(self._pending) > 1 or bool(call.prefix) != self._at_line_start
        if overlapped and self._memory_buffer():
            self._observe_buffer(call)
            if call not in self._pending:
                return
        self._pending.remove(call)
        self._at_line_start = call.ends_line
        self._accepted_chars += len(call.rendered)
        if parent is not None and parent in self._pending:
            self._pending.remove(parent)
            self._accepted_chars += len(parent.rendered)

    def write(self, text: str) -> int:
        if not text:
            return 0
        with self._state_lock:
            # Serialize the standard buffered streams, including formatting
            # and publication of the new state. A rejection publishes nothing.
            if type(self._stream) in (StringIO, TextIOWrapper):
                call = self._render(text, self._at_line_start)
                self._stream.write(call.rendered)
                self._at_line_start = call.ends_line
                return len(text)

            parent = None
            if self._pending and not self._observe_pending():
                # An opaque callback follows its caller's text. Keep that
                # tentative state private to the callback until it succeeds.
                parent = next(
                    (w for w in reversed(self._pending) if w.owner == get_ident()), None
                )
            if not self._pending:
                self._cursor = self._position()
                if isinstance(self._stream, StringIO) and self._cursor is not None:
                    self._accepted_chars = 0
            call = self._render(text, parent.ends_line if parent else self._at_line_start)
            self._pending.append(call)

        # An adapter may synchronously log a diagnostic or wait for a second
        # writer. Each caller must get its own result, without queuing writes.
        succeeded = False
        try:
            self._stream.write(call.rendered)
            succeeded = True
        finally:
            with self._state_lock:
                self._finish(call, succeeded, parent)
        return len(text)

    def writelines(self, lines) -> None:
        for line in lines:
            self.write(line)

    def __getattr__(self, name: str):
        return getattr(self._stream, name)


def install_from_env() -> None:
    """Wrap sys.stdout and sys.stderr when the scheduler asked for stamps.

    Consumes the variable so child processes never inherit the opt-in.
    """
    wanted = enabled()
    os.environ.pop(ENV_VAR, None)
    if not wanted:
        return
    for name in ("stdout", "stderr"):
        stream = getattr(sys, name)
        if stream is not None and not isinstance(stream, TimestampedStream):
            setattr(sys, name, TimestampedStream(stream))
