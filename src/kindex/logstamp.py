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
from contextlib import nullcontext
from datetime import datetime
from io import StringIO, TextIOWrapper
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
        # Keep ordinary writes in order. A custom write() can itself wait for
        # another writer, so don't hold a lock across such callbacks.
        self._custom_write = getattr(type(stream), "write", None) not in (
            StringIO.write, TextIOWrapper.write,
        )
        self._lock = nullcontext() if self._custom_write else RLock()
        self._last_char = "\n"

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

    def _starts_line(self, text: str) -> bool:
        previous = self._last_char
        split_crlf = previous == "\r" and text.startswith("\n")
        if isinstance(self._stream, StringIO) and (self._custom_write or split_crlf):
            # A custom writer can pause before or after storing text. Only the
            # character at the cursor tells us what reached the log. It also
            # distinguishes a literal CR from one translated by newline=None.
            cursor = self._stream.tell()
            previous = self._stream.getvalue()[cursor - 1:cursor] or "\n"
        return previous in _LINE_BREAKS and not (previous == "\r" and text.startswith("\n"))

    def _stamp(self) -> str:
        return self._clock().isoformat(timespec="seconds") + " "

    def _stamped_text(self, text: str) -> str:
        if not text:
            return text

        lines = text.splitlines(keepends=True)
        # Only the first line can continue an earlier write. Collect the
        # guaranteed stamps in order before checking the current line.
        stamps = [self._stamp() for _ in range(1, len(lines))]
        if self._starts_line(text):
            stamps.append(self._stamp())
            # Another writer can reach the log during the last clock call.
            if not self._starts_line(text):
                stamps[0] = ""
        else:
            stamps.insert(0, "")

        return "".join(stamp + line for stamp, line in zip(stamps, lines, strict=True))

    def write(self, text: str) -> int:
        if not text:
            return 0
        with self._lock:
            visible = self._visible_text(text)
            self._stream.write(self._stamped_text(visible))
            # Refused or entirely ignored text leaves the last line alone.
            if visible:
                self._last_char = visible[-1]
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
