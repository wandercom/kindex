"""A rejected write must leave timestamp placement unchanged."""

import random
from datetime import datetime
from io import StringIO

import pytest

from kindex.logstamp import TimestampedStream


def fixed_clock():
    return datetime.fromisoformat("2040-03-04T05:06:07+00:00")


class Buffer(StringIO):
    reject_next = False

    def write(self, text):
        if self.reject_next:
            self.reject_next = False
            raise OSError("write rejected")
        return super().write(text)


def single_batch(text):
    buffer = StringIO()
    assert TimestampedStream(buffer, fixed_clock).write(text) == len(text)
    return buffer.getvalue()


def test_retry_after_rejection():
    buffer = Buffer()
    stream = TimestampedStream(buffer, fixed_clock)
    buffer.reject_next = True
    with pytest.raises(OSError, match="write rejected"):
        stream.write("p")
    assert buffer.getvalue() == ""
    assert stream.write("p") == 1
    assert buffer.getvalue() == "2040-03-04T05:06:07+00:00 p"


def test_successful_first_write():
    assert single_batch("p") == "2040-03-04T05:06:07+00:00 p"


@pytest.mark.parametrize("seed", range(10))
def test_accepted_writes_match_single_batch(seed):
    rng = random.Random(seed)
    buffer = Buffer()
    stream = TimestampedStream(buffer, fixed_clock)
    accepted = ""
    expected = ""
    actions = rng.choices(["write", "reject", "flush"], weights=[6, 3, 1], k=50)
    for action in actions:
        text = rng.choice(["p", "雪", "🙂", "\n", "\n\n", "a\nb", "end\n"])
        if action == "flush":
            stream.flush()
        elif action == "reject":
            buffer.reject_next = True
            with pytest.raises(OSError, match="write rejected"):
                stream.write(text)
        else:
            assert stream.write(text) == len(text)
            for char in text:
                if not accepted or accepted.endswith("\n"):
                    expected += "2040-03-04T05:06:07+00:00 "
                expected += char
                accepted += char
        assert buffer.getvalue().count("\n") == accepted.count("\n")
        assert buffer.getvalue() == expected

    # Split a combining sequence across writes and leave the last line open.
    for part in ("\n\n", "e", "\u0301", "!", "!"):
        assert stream.write(part) == len(part)
        accepted += part
    assert buffer.getvalue() == single_batch(accepted)
