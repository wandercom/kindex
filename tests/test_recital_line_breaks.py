"""Each visible line gets the time its first character was written."""

import random
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from io import BytesIO, StringIO, TextIOWrapper
from tempfile import SpooledTemporaryFile
from threading import Event
from unittest.mock import Mock

import pytest

from kindex.logstamp import TimestampedStream

START = datetime(2040, 6, 1, 12, tzinfo=timezone.utc)
BREAKS = ("\n", "\r\n", "\r", "\x85", "\u2028", "\u2029")
NEWLINES = (None, "\n", "")


def test_carriage_return_before_a_split_word():
    out = StringIO(newline=None)
    parts = ["low rain\r", "", "pet", "", "als drift"]
    stream = TimestampedStream(out, clock=lambda: START)
    stream.writelines(iter(parts))
    assert out.getvalue() == (
        "2040-06-01T12:00:00+00:00 low rain\n"
        "2040-06-01T12:00:00+00:00 petals drift"
    )


def check_transcript(newline, actions):
    for as_input in (list, iter):
        plain = StringIO(newline=newline)
        clock = Mock()
        stream = TimestampedStream(StringIO(newline=newline), clock)
        stamps = []

        for step, parts in enumerate(actions):
            clock.return_value = START + timedelta(seconds=step)
            plain.writelines(as_input(parts))
            assert stream.writelines(as_input(parts)) is None

            # Count lines after translation. Extending an existing line keeps its time.
            lines = plain.getvalue().splitlines(keepends=True)
            stamps.extend([clock.return_value.isoformat()] * (len(lines) - len(stamps)))
            expected = "".join(
                f"{stamp} {line}" for stamp, line in zip(stamps, lines, strict=True)
            )
            assert stream.getvalue() == expected
            assert clock.call_count == len(lines)


@pytest.mark.parametrize("newline", NEWLINES)
@pytest.mark.parametrize("separator", BREAKS)
def test_breaks_within_and_between_segments(newline, separator):
    check_transcript(newline, [
        ["low rain", separator, "", ""],
        ["pet", "", "als", separator + separator + "drift"],
        [separator],
        ["", ""],
        ["sun", "light"],
    ])


@pytest.mark.parametrize("newline", NEWLINES)
def test_split_crlf_only_stamps_a_blank_line_if_one_is_visible(newline):
    check_transcript(newline, [["a\r\nb\r"], ["", ""], ["\nc\r", "\n", "d"]])


def test_rejected_text_does_not_split_a_crlf_on_a_log_stream():
    buffer = BytesIO()
    with TextIOWrapper(buffer, encoding="ascii", newline="\n") as log:
        stream = TimestampedStream(log, clock=lambda: START)
        assert stream.write("rain\r") == 5
        with pytest.raises(UnicodeEncodeError):
            stream.write("雪")
        assert stream.write("\nsun") == 4
        stream.flush()
        assert buffer.getvalue() == (
            b"2040-06-01T12:00:00+00:00 rain\r\n"
            b"2040-06-01T12:00:00+00:00 sun"
        )


@pytest.mark.parametrize(("encoding", "errors"), [
    ("ascii", "backslashreplace"),  # stderr on an ASCII terminal
    ("ascii", "replace"),
    ("ascii", "ignore"),
    ("ascii", "xmlcharrefreplace"),
    ("ascii", "namereplace"),
    ("latin-1", "backslashreplace"),  # Only U+0085 survives.
    ("latin-1", "ignore"),
    ("utf-8", "backslashreplace"),
])
def test_only_separators_visible_in_the_encoded_log_start_lines(encoding, errors):
    reference, buffer = BytesIO(), BytesIO()
    clock = Mock(return_value=START)
    with (
        TextIOWrapper(reference, encoding=encoding, errors=errors, newline="") as plain,
        TextIOWrapper(buffer, encoding=encoding, errors=errors, newline="") as log,
    ):
        stream = TimestampedStream(log, clock)
        for parts in (["rain\u2028bow", "\x85"], ["sun\u2029"], ["light\n", "end"]):
            plain.writelines(parts)
            stream.writelines(iter(parts))
            plain.flush()
            stream.flush()
            lines = reference.getvalue().decode(encoding).splitlines(keepends=True)
            assert buffer.getvalue().decode(encoding) == "".join(
                f"{START.isoformat()} {line}" for line in lines
            )
            assert clock.call_count == len(lines)


def test_ignored_text_neither_starts_a_line_nor_splits_a_crlf():
    buffer = BytesIO()
    clock = Mock(return_value=START)
    with TextIOWrapper(buffer, encoding="ascii", errors="ignore", newline="") as log:
        stream = TimestampedStream(log, clock)
        assert stream.write("\u2028") == 1
        clock.assert_not_called()
        clock.return_value += timedelta(seconds=5)
        stream.writelines(["rain\r", "\x85", "\n", "sun\r\u2029\n"])
        stream.flush()
        assert buffer.getvalue() == (
            b"2040-06-01T12:00:05+00:00 rain\r\n"
            b"2040-06-01T12:00:05+00:00 sun\r\n"
        )
        assert clock.call_count == 2


class WritePause:
    """Let the second writer run at a known point in the first write."""

    def __init__(self, when, trigger="\r"):
        self.when = when
        self.trigger = trigger
        self.paused = Event()
        self.resume = Event()

    def wait_for_other_writer(self):
        self.paused.set()
        assert self.resume.wait(5)

    def log(self, log_type, **options):
        pause = self

        class PausingLog(log_type):
            def write(self, text):
                if pause.trigger not in text or pause.paused.is_set():
                    return super().write(text)
                if pause.when == "refuse":
                    pause.wait_for_other_writer()
                    raise OSError("log full")
                if pause.when == "before":
                    pause.wait_for_other_writer()
                written = super().write(text)
                if pause.when == "after":
                    pause.wait_for_other_writer()
                return written

        return PausingLog(**options)

    @contextmanager
    def during_write(self, stream, text):
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(stream.write, text)
            try:
                assert self.paused.wait(5)
                yield
            finally:
                self.resume.set()
            if self.when == "refuse":
                with pytest.raises(OSError, match="log full"):
                    pending.result()
            else:
                assert pending.result() == len(text)


@pytest.mark.parametrize("newline", NEWLINES)
@pytest.mark.parametrize(("prefix", "delayed", "during", "pause"), [
    ("", "\r", "rain", "clock"),
    ("", "\r", "rain", "plain_clock"),
    ("", "\n", "rain\r", "clock"),
    ("rain", "bow\rsun", "\r", "clock"),
    ("rain", "\r", "bow", "before"),
    ("rain\u2028", "\n\r", "petals\r", "before"),
    ("rain", "\r", "sun", "after"),
    ("rain", "\r\nsun", "\r", "after"),  # CRLF can shrink by one character.
    ("rain", "\r", "\n", "refuse"),
    ("rain\n", "\r", "\n", "refuse"),
])
def test_overlapping_writes_follow_log_order(newline, prefix, delayed, during, pause):
    gate = WritePause(pause)

    def clock():
        if pause in ("clock", "plain_clock") and overlapping and not gate.paused.is_set():
            gate.wait_for_other_writer()
        return START

    plain = StringIO(newline=newline)
    if pause == "plain_clock":
        log = StringIO(newline=newline)
    else:
        log = gate.log(StringIO, newline=newline)
    stream = TimestampedStream(log, clock)

    def check_output():
        assert stream.getvalue() == "".join(
            f"{START.isoformat()} {line}" for line in plain.getvalue().splitlines(keepends=True)
        )

    overlapping = False
    plain.write(prefix)
    stream.write(prefix)
    overlapping = True
    with gate.during_write(stream, delayed):
        if pause == "after":
            plain.write(delayed)
        plain.write(during)
        stream.write(during)
        check_output()
    if pause in ("clock", "plain_clock", "before"):
        plain.write(delayed)
    check_output()

    # A refused CR must not change how the next real split pair is handled.
    for target in (plain, stream):
        target.writelines(["light\r", "\n", "end"])
    check_output()


@pytest.mark.parametrize("log_type", [TextIOWrapper, SpooledTemporaryFile])
@pytest.mark.parametrize(("pause", "expected"), [
    ("after", "rain\r\n2040-06-01T12:00:01+00:00 petals"),
    ("before", "rainpet\r\n2040-06-01T12:00:02+00:00 als"),
    ("refuse", "rainpetals"),
])
def test_overlapping_crlf_keeps_the_time_of_the_first_character(log_type, pause, expected):
    gate = WritePause(pause)
    options = {"buffer": BytesIO()} if log_type is TextIOWrapper else {"mode": "w+"}
    with gate.log(log_type, encoding="utf-8", newline="", **options) as log:
        clock = Mock(return_value=START)
        stream = TimestampedStream(log, clock)
        stream.write("rain")
        with gate.during_write(stream, "\r\n"):
            clock.return_value = START + timedelta(seconds=1)
            stream.write("pet")
        clock.return_value = START + timedelta(seconds=2)
        stream.write("als")
        log.seek(0)
        assert log.read() == "2040-06-01T12:00:00+00:00 " + expected
        assert clock.call_count == (1 if pause == "refuse" else 2)


@pytest.mark.parametrize("log_type", [StringIO, TextIOWrapper, SpooledTemporaryFile])
@pytest.mark.parametrize("newline", NEWLINES)
@pytest.mark.parametrize("separator", BREAKS)
@pytest.mark.parametrize("ending", BREAKS)
def test_paused_suffix_cannot_stamp_the_middle_of_a_word(log_type, newline, separator, ending):
    gate = WritePause("before", trigger="als")
    options = {}
    if log_type is TextIOWrapper:
        options = {"buffer": BytesIO(), "encoding": "utf-8"}
    elif log_type is SpooledTemporaryFile:
        options = {"mode": "w+", "encoding": "utf-8"}

    with gate.log(log_type, newline=newline, **options) as log:
        times = (START + timedelta(seconds=i) for i in range(4))
        stream = TimestampedStream(log, clock=lambda: next(times))
        stream.write("rain" + separator)
        with gate.during_write(stream, "als" + ending):
            assert stream.write("pet") == 3
        stream.write("drift")

        expected = [
            "2040-06-01T12:00:00+00:00 rain" + separator,
            "2040-06-01T12:00:02+00:00 petals" + ending,
            "2040-06-01T12:00:03+00:00 drift",
        ]
        if log_type is TextIOWrapper:
            # A universal-newline read would hide a CRLF changed to LF.
            with TextIOWrapper(BytesIO(), encoding="utf-8", newline=newline) as reference:
                reference.writelines(expected)
                reference.flush()
                log.flush()
                assert log.buffer.getvalue() == reference.buffer.getvalue()
        plain = StringIO(newline=newline)
        plain.writelines(expected)
        log.seek(0)
        assert log.read() == plain.getvalue()


def test_paused_suffix_preserves_later_stamps_and_does_not_replay_the_callback():
    gate = WritePause("before")
    calls = []

    class RecordingLog(StringIO):
        def write(self, text):
            calls.append(text)
            return super().write(text)

    with gate.log(RecordingLog, newline="") as log:
        clock = Mock(return_value=START)
        stream = TimestampedStream(log, clock)
        stream.write("rain\u2028")
        with gate.during_write(stream, "als\r\n\r\nsnow"):
            stream.write("pet")
            assert log.getvalue() == f"{START.isoformat()} rain\u2028{START.isoformat()} pet"
        stream.write("fall")
        assert log.getvalue() == (
            f"{START.isoformat()} rain\u2028{START.isoformat()} petals\r\n"
            f"{START.isoformat()} \r\n{START.isoformat()} snowfall"
        )
        assert len(calls) == 4


def test_paused_continuation_starts_a_line_if_another_writer_ends_it():
    gate = WritePause("before")
    out = gate.log(StringIO, newline=None)
    clock = Mock(return_value=START)
    stream = TimestampedStream(out, clock)
    stream.write("ra")
    with gate.during_write(stream, "petals\r\n"):
        stream.write("in\u2028")
        clock.return_value += timedelta(seconds=1)
    assert out.getvalue() == (
        "2040-06-01T12:00:00+00:00 rain\u2028"
        "2040-06-01T12:00:01+00:00 petals\n"
    )
    assert clock.call_count == 2


def test_paused_write_leaves_a_suffix_reformatted_by_the_log_intact():
    class FormattingLog(StringIO):
        def write(self, text):
            if text.endswith("als\r\n"):
                super().write("als drift\r\n")
                return len(text)
            return super().write(text)

    gate = WritePause("before")
    out = gate.log(FormattingLog, newline=None)
    stream = TimestampedStream(out, clock=lambda: START)
    stream.write("rain\u2028")
    with gate.during_write(stream, "als\r\n"):
        stream.write("pet")
    assert out.getvalue() == f"{START.isoformat()} rain\u2028{START.isoformat()} petals drift\n"


def test_paused_suffix_keeps_the_newline_stored_by_the_log():
    class UnixLog(StringIO):
        def write(self, text):
            super().write(text.replace("\r\n", "\n"))
            return len(text)

    gate = WritePause("before")
    out = gate.log(UnixLog, newline="")
    stream = TimestampedStream(out, clock=lambda: START)
    stream.write("rain\u2028")
    with gate.during_write(stream, "als\r\n"):
        stream.write("pet")
    assert out.getvalue() == f"{START.isoformat()} rain\u2028{START.isoformat()} petals\n"


def test_nested_writes_to_a_pipe_keep_the_last_accepted_position():
    class Pipe(BytesIO):
        def seekable(self):
            return False

    class ReportingLog(TextIOWrapper):
        def write(self, text):
            if "lost" in text:
                raise OSError("log full")
            written = super().write(text)
            if text == "\r":
                stream.write("\npet")
                with pytest.raises(OSError, match="log full"):
                    stream.write("lost\n")
            return written

    buffer = Pipe()
    times = iter((START, START + timedelta(seconds=1)))
    with ReportingLog(buffer, encoding="utf-8", newline="") as log:
        stream = TimestampedStream(log, clock=lambda: next(times))
        stream.writelines(["rain", "\r", "als"])
        stream.flush()
        assert buffer.getvalue() == (
            b"2040-06-01T12:00:00+00:00 rain\r\n"
            b"2040-06-01T12:00:01+00:00 petals"
        )


def test_clock_that_ends_an_open_line_keeps_the_next_stamps_in_order():
    second = START + timedelta(seconds=1)
    third = START + timedelta(seconds=2)
    times = iter((START, second, third))

    def clock():
        now = next(times)
        if now == second:
            stream.write("\r")
        return now

    out = StringIO()
    stream = TimestampedStream(out, clock)
    stream.writelines(["rain", "bow\u2028sun"])
    assert out.getvalue() == (
        f"{START.isoformat()} rain\r"
        f"{second.isoformat()} bow\u2028"
        f"{third.isoformat()} sun"
    )


@pytest.mark.parametrize("newline", NEWLINES)
@pytest.mark.parametrize("separator", BREAKS)
def test_interrupted_iterator_keeps_what_was_written(newline, separator):
    plain = StringIO(newline=newline)
    clock = Mock(return_value=START)
    stream = TimestampedStream(StringIO(newline=newline), clock)

    def interrupted():
        clock.return_value = START
        yield "low"
        clock.return_value += timedelta(seconds=1)
        yield " rain" + separator
        yield ""
        raise RuntimeError("interrupted")

    for target in (plain, stream):
        with pytest.raises(RuntimeError, match="interrupted"):
            target.writelines(interrupted())
    assert stream.getvalue() == f"{START.isoformat()} {plain.getvalue()}"
    assert clock.call_count == 1

    later = START + timedelta(seconds=5)

    def resumed():
        clock.return_value = later
        yield "pet"
        clock.return_value += timedelta(seconds=1)
        yield "als drift"

    plain.writelines(resumed())
    stream.writelines(resumed())
    first, second = plain.getvalue().splitlines(keepends=True)
    assert stream.getvalue() == f"{START.isoformat()} {first}{later.isoformat()} {second}"
    assert clock.call_count == 2


@pytest.mark.parametrize("newline", NEWLINES)
@pytest.mark.parametrize("seed", range(10))
def test_random_segments_match_plain_stringio(newline, seed):
    rng = random.Random(seed)
    pieces = ("", "pet", "als", " rain ", "a\nb", "雪", *BREAKS)
    actions = [
        ["".join(rng.choices(pieces, k=rng.randrange(4))) for _ in range(rng.randrange(6))]
        for _ in range(50)
    ]
    check_transcript(newline, actions)
