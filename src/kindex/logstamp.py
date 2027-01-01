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
from datetime import datetime
from io import BytesIO, StringIO, TextIOWrapper
from tempfile import SpooledTemporaryFile
from threading import RLock
from typing import Callable, TextIO

ENV_VAR = "KIN_LOG_TIMESTAMPS"

_FALSEY = frozenset({"", "0", "false", "no", "off"})

# Single-character boundaries recognized by str.splitlines().
_LINE_BREAKS = "\n\r\v\f\x1c\x1d\x1e\x85\u2028\u2029"


def enabled(environ: "os._Environ[str] | dict[str, str] | None" = None) -> bool:
    value = (os.environ if environ is None else environ).get(ENV_VAR, "")
    return value.strip().lower() not in _FALSEY


def _now() -> datetime:
    return datetime.now().astimezone()


class TimestampedStream:
    """Text stream proxy that stamps the start of every line."""

    def __init__(self, stream: TextIO, clock: Callable[[], datetime] = _now):
        self._stream = stream
        self._clock = clock
        # Only hold the lock across built-in writes. Either a custom write()
        # or the clock can wait for another writer.
        self._custom_write = getattr(type(stream), "write", None) not in (
            StringIO.write, TextIOWrapper.write,
        )
        self._lock = RLock()
        self._last_char = "\n"
        # A callback can pause on either side of storing text. Keep only the
        # final characters of writes whose position hasn't been settled yet.
        self._pending: dict[int, str] = {}
        self._write_number = 0
        self._cursor: int | None = None

    def _visible_text(self, text: str) -> str:
        if text.isascii():
            return text
        encoding = getattr(self._stream, "encoding", None)
        errors = getattr(self._stream, "errors", None)
        if not encoding or not errors or errors == "strict":
            return text
        try:
            text.encode(encoding)
        except UnicodeEncodeError:
            # stderr can escape a separator as literal ASCII, or a stream
            # can discard it entirely. Split only the text that survives.
            return text.encode(encoding, errors).decode(encoding, errors)
        return text

    def _position(self) -> int | None:
        try:
            return self._stream.tell()
        except (AttributeError, OSError):
            return None  # A write-only sink or pipe has no cursor.

    def _needs_stamp(self, previous: str, text: str, cursor: int | None = None) -> bool:
        split_crlf = previous == "\r" and text.startswith("\n")
        if isinstance(self._stream, StringIO) and (self._custom_write or split_crlf):
            # The actual character also distinguishes a literal CR from one
            # already translated to LF by StringIO(newline=None).
            if cursor is None:
                cursor = self._stream.tell()
            previous = self._stream.getvalue()[cursor - 1:cursor] or "\n"
        return previous in _LINE_BREAKS and not (previous == "\r" and text.startswith("\n"))

    def _starts_line(self, text: str) -> bool:
        previous = self._last_char
        if self._pending:
            cursor = self._position() if self._cursor is not None else None
            if cursor is None:
                # Without a cursor, use the order writes entered the log.
                previous = next(reversed(self._pending.values()))
            elif cursor != self._cursor:
                # The callback stored its text but hasn't returned. Consume
                # its entry now so it can't rewind a later writer's line.
                _, previous = self._pending.popitem()
                self._last_char = previous
                self._cursor = cursor
        return self._needs_stamp(previous, text)

    def _stamp(self) -> str:
        return self._clock().isoformat(timespec="seconds") + " "

    def _begin_write(self, last: str) -> int:
        if not self._pending:
            self._cursor = self._position()
        self._write_number += 1
        self._pending[self._write_number] = last
        return self._write_number

    def _finish_write(self, number: int, accepted: bool, text: str, prefix: str) -> int | None:
        """Record an accepted write and return the position of any missing stamp."""
        last = self._pending.pop(number, None)
        if not accepted or last is None:
            return None
        previous = self._last_char
        self._last_char = last
        if self._pending:
            if self._cursor is not None:
                self._cursor = self._position()
            else:
                # Earlier callbacks on a pipe can't supersede this one.
                self._pending = {n: c for n, c in self._pending.items() if n > number}
        elif self._cursor is not None and number < self._write_number:
            # A later writer could have reached the buffer first. Its end
            # is the actual start of this write. Only the first stamp can change.
            needed = self._needs_stamp(previous, text[len(prefix)], self._cursor)
            if prefix and not needed:
                self._replace_prefix(self._cursor, text, old=prefix)
            elif needed and not prefix:
                return self._cursor
        return None

    def _replace_prefix(self, start: int, sent: str, *, old: str = "", new: str = "") -> None:
        # Only edit a verified suffix of a rewindable buffer. Never truncate
        # a regular log file or invoke a custom write callback a second time.
        log = self._stream
        if isinstance(log, StringIO):
            storage = StringIO
        elif isinstance(log, TextIOWrapper) and isinstance(log.buffer, BytesIO):
            storage = TextIOWrapper
        elif isinstance(log, SpooledTemporaryFile) and "a" not in log.mode:
            storage = SpooledTemporaryFile
        else:
            return
        if not log.readable() or not log.seekable():
            return
        end = storage.tell(log)
        try:
            if storage.seek(log, 0, os.SEEK_END) != end:
                return
            storage.seek(log, start)
            tail = storage.read(log, len(sent) + 1)
            if tail != sent:
                if tail != sent.replace("\r\n", "\n").replace("\r", "\n"):
                    return
                # StringIO stores the translated characters. A text file may
                # instead have translated a literal CR or CRLF only on read.
                if storage is StringIO or log.newlines in (None, "\n"):
                    sent = tail
        finally:
            storage.seek(log, end)
        storage.seek(log, start)
        storage.write(log, new + sent[len(old):])
        if old:
            storage.truncate(log)

    def _write_custom(self, number: int, text: str, prefix: str) -> None:
        accepted = False
        try:
            self._stream.write(text)
            accepted = True
        finally:
            with self._lock:
                missing = self._finish_write(number, accepted, text, prefix)
        if missing is not None:
            # The clock can itself write to the log. Verify the tail afterwards.
            stamp = self._stamp()
            with self._lock:
                if not self._pending:
                    self._replace_prefix(missing, text, new=stamp)

    def _write_visible(self, text: str) -> None:
        lines = text.splitlines(keepends=True)
        # Only the first line can continue an earlier write. Get the guaranteed
        # stamps in order, then at most one more outside the lock.
        stamps = [self._stamp() for _ in range(1, len(lines))]
        while True:
            with self._lock:
                if not self._starts_line(text):
                    if len(stamps) == len(lines):
                        stamps[0] = ""  # Another writer opened the line during the clock call.
                    else:
                        stamps.insert(0, "")
                if len(stamps) == len(lines):
                    stamped = "".join(s + line for s, line in zip(stamps, lines, strict=True))
                    if not self._custom_write:
                        self._stream.write(stamped)
                        self._last_char = text[-1]
                        return
                    number = self._begin_write(text[-1])
                    break
            stamps.append(self._stamp())
        self._write_custom(number, stamped, stamps[0])

    def write(self, text: str) -> int:
        if not text:
            return 0
        visible = self._visible_text(text)
        if visible:
            self._write_visible(visible)
        else:
            self._stream.write("")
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
