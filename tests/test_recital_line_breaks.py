"""Each visible line gets the time its first character was written."""

import random
from datetime import datetime, timedelta, timezone
from io import BytesIO, StringIO, TextIOWrapper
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
