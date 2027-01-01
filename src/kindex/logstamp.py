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
        # Where each write leaves the line, numbered in the order the writes
        # reached the log: True at the start of a line. The newest entry is
        # the line's position now, and a write the log refuses takes its own
        # entry out again.
        self._line_starts = {0: True}
        self._write_numbers = itertools.count(1)

    def write(self, text: str) -> int:
        if not text:
            return 0
        # One call, so a writer in another thread can't drop the entry between
        # finding it and reading it.
        _, at_line_start = max(self._line_starts.items())
        out = []
        for line in text.splitlines(keepends=True):
            if at_line_start:
                out.append(self._clock().isoformat(timespec="seconds") + " ")
            out.append(line)
            at_line_start = line.endswith("\n")
        number = next(self._write_numbers)
        self._line_starts[number] = at_line_start
        try:
            self._stream.write("".join(out))
        except Exception:
            self._line_starts.pop(number, None)
            raise
        # Text is in the log now, so no older write can move the line back.
        for older in list(self._line_starts):
            if older < number:
                self._line_starts.pop(older, None)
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
