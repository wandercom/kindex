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
from itertools import count
from threading import RLock, local
from typing import Callable, TextIO

ENV_VAR = "KIN_LOG_TIMESTAMPS"

_FALSEY = frozenset({"", "0", "false", "no", "off"})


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
        self._state_lock = RLock()
        self._at_line_start = True
        self._sequence = count()
        self._pending: dict[int, tuple[int | None, bool]] = {}
        self._accepted_chars = 0
        self._text_origin: int | None = None
        self._callbacks = local()

    def _position(self, *, observe_overlap: bool = False) -> int | None:
        stream = self._stream
        # TextIOWrapper.tell() drains buffered text. Only inspect its
        # text cursor when overlapping writes need to be disambiguated.
        if isinstance(stream, (StringIO, TextIOWrapper)) and stream.seekable():
            try:
                if isinstance(stream, TextIOWrapper):
                    if not isinstance(stream.buffer, BytesIO):
                        return None
                    if not stream.write_through:
                        # A raw byte cursor omits buffered text. Compare
                        # character counts from the same origin on both
                        # sides of an overlap, even for multibyte text.
                        if self._text_origin is None:
                            self._text_origin = stream.tell()
                        if not observe_overlap:
                            return self._accepted_chars
                        end = stream.tell()
                        try:
                            stream.seek(self._text_origin)
                            return len(stream.read())
                        finally:
                            stream.seek(end)
                return stream.tell()
            except OSError:
                # Iteration can disable tell() while writes still work.
                return None
        # Nonseekable adapters can expose accepted text even when the
        # underlying byte buffer hasn't received it yet.
        snapshot = getattr(stream, "getvalue", None)
        if callable(snapshot):
            # A snapshot may flush the wrapper. For an append-only text
            # sink, count accepted characters until a writer overlaps.
            if not observe_overlap:
                return self._accepted_chars
            try:
                value = snapshot()
            except (OSError, ValueError):
                return None
            if isinstance(value, (str, bytes)):
                return len(value)
        if (
            isinstance(stream, TextIOWrapper)
            and isinstance(stream.buffer, BytesIO)
        ):
            if stream.write_through:
                return len(stream.buffer.getvalue())
            if not observe_overlap:
                return self._accepted_chars
            # A redirected wrapper may expose only its byte sink. Drain
            # buffered text on overlap and compare characters, not bytes.
            try:
                stream.flush()
                return len(stream.buffer.getvalue().decode(stream.encoding))
            except (OSError, UnicodeError):
                return None
        # Append-only chunk collectors expose a record cursor even when
        # they have no tell() or getvalue(). Only cursor movement matters.
        chunks = getattr(stream, "chunks", None)
        if isinstance(chunks, list):
            return len(chunks)
        # An append-only adapter can report its position without supporting
        # seek. Keep callback writes synchronous when that cursor is available.
        # Never probe a file-backed TextIOWrapper here: tell() can flush it.
        if not isinstance(stream, TextIOWrapper):
            tell = getattr(stream, "tell", None)
            if callable(tell):
                try:
                    return tell()
                except (OSError, ValueError):
                    return None
        return None

    def _correct_tail(self, start: int, rendered: str, prefix: str) -> None:
        # Another write reached the buffer first. Only revise a verified
        # in-memory tail, never seek back and rewrite a log file or pipe.
        stream = self._stream
        if not isinstance(stream, StringIO) and not (
            isinstance(stream, TextIOWrapper) and isinstance(stream.buffer, BytesIO)
        ):
            return
        if not stream.seekable():
            return
        end = stream.tell()
        if self._text_origin is not None:
            stream.seek(self._text_origin)
            stream.read(start)
            start = stream.tell()
        if end <= start:
            stream.seek(end)
            return
        stream.seek(start)
        try:
            if stream.read() != rendered or stream.tell() != end:
                return
        finally:
            stream.seek(end)
        if prefix:
            corrected = rendered[len(prefix):]
        else:
            corrected = self._clock().isoformat(timespec="seconds") + " " + rendered
        stream.seek(start)
        stream.write(corrected)
        stream.truncate()
        self._accepted_chars += len(corrected) - len(rendered)

    def write(self, text: str) -> int:
        if not text:
            return 0
        deferred = getattr(self._callbacks, "deferred", None)
        if deferred is not None:
            deferred.append(text)
            return len(text)
        deferred = []
        try:
            self._write(text, deferred)
        except Exception:
            try:
                self.writelines(deferred)
            except Exception:
                # A failed diagnostic must not replace the original error.
                pass
            raise
        self.writelines(deferred)
        return len(text)

    def _write(self, text: str, deferred: list[str]) -> None:
        with self._state_lock:
            at_line_start = self._at_line_start
            position = self._position(observe_overlap=bool(self._pending))
            # A cursor advance shows that a pending write reached the
            # sink before this callback or concurrent writer.
            for start, line_end in reversed(self._pending.values()):
                if start is not None and position is not None and position > start:
                    at_line_start = line_end
                    break
            stamped = at_line_start
            out = []
            for line in text.splitlines(keepends=True):
                if at_line_start:
                    out.append(self._clock().isoformat(timespec="seconds") + " ")
                out.append(line)
                at_line_start = line.endswith("\n")
            rendered = "".join(out)
            token = next(self._sequence)
            self._pending[token] = (position, at_line_start)
        succeeded = False
        try:
            # Only opaque sinks need to wait for the outer outcome to
            # distinguish callbacks before rejection from those after
            # acceptance. Otherwise nested writes get their errors directly.
            if position is None:
                self._callbacks.deferred = deferred
            self._stream.write(rendered)
            succeeded = True
        finally:
            if position is None:
                del self._callbacks.deferred
            with self._state_lock:
                if succeeded:
                    self._accepted_chars += len(rendered)
                pending = self._pending.pop(token, None)
                if succeeded and pending is not None:
                    start, _ = pending
                    if (
                        not self._pending
                        and start is not None
                        and start != position
                        and stamped != self._at_line_start
                    ):
                        self._correct_tail(start, rendered, out[0] if stamped else "")
                    self._at_line_start = at_line_start
                    for earlier in list(self._pending):
                        if earlier > token:
                            break
                        cursor, line_end = self._pending[earlier]
                        if cursor is not None and cursor == start:
                            # Still waiting to write at the old cursor.
                            cursor = self._position(observe_overlap=True)
                            self._pending[earlier] = (cursor, line_end)
                        else:
                            del self._pending[earlier]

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
