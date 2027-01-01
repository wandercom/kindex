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

import itertools
import os
import sys
from datetime import datetime
from io import StringIO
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
        # Keep the last character of each write in log order so a refused
        # write can remove its own entry. Start as if a newline preceded us.
        self._last_chars = {0: "\n"}
        self._write_numbers = itertools.count(1)
        self._translates_cr: bool | None = None

    def _starts_line(self, previous: str, text: str) -> bool:
        if previous != "\r" or not text.startswith("\n"):
            return previous in _LINE_BREAKS

        # A split CRLF normally continues the same break. StringIO(newline=None)
        # already translated the CR to LF, so the next LF starts a blank line.
        # Check once, at the first split pair, without reading from log files.
        if self._translates_cr is None:
            self._translates_cr = (
                isinstance(self._stream, StringIO)
                and self._stream.getvalue().endswith("\n", 0, self._stream.tell())
            )
        return self._translates_cr

    def write(self, text: str) -> int:
        if not text:
            return 0
        # One call, so a writer in another thread can't drop the entry between
        # finding it and reading it.
        _, previous = max(self._last_chars.items())
        at_line_start = self._starts_line(previous, text)
        out = []
        for line in text.splitlines(keepends=True):
            if at_line_start:
                out.append(self._clock().isoformat(timespec="seconds") + " ")
            out.append(line)
            at_line_start = True
        number = next(self._write_numbers)
        self._last_chars[number] = text[-1]
        try:
            self._stream.write("".join(out))
        except Exception:
            self._last_chars.pop(number, None)
            raise
        # Text is in the log now, so no older write can move the line back.
        for older in list(self._last_chars):
            if older < number:
                self._last_chars.pop(older, None)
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
