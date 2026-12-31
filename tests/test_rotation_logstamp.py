"""A rejected write must leave timestamp placement unchanged."""

import random
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from io import BytesIO, StringIO, TextIOWrapper
from threading import Event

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


def test_rejected_newline_does_not_end_an_open_line():
    buffer = Buffer()
    stream = TimestampedStream(buffer, fixed_clock)
    assert stream.write("p") == 1
    buffer.reject_next = True
    with pytest.raises(OSError, match="write rejected"):
        stream.write("\n")
    assert stream.write("q\n") == 2
    assert stream.write("r") == 1
    assert buffer.getvalue() == single_batch("pq\nr")


def test_write_only_callback_continues_accepted_line():
    chunks = []

    class WriteOnly:
        def write(self, text):
            chunks.append(text)
            if len(chunks) == 1:
                assert stream.write("q\n") == 2
            return len(text)

    stream = TimestampedStream(WriteOnly(), fixed_clock)
    assert stream.write("p") == 1
    assert stream.write("r") == 1
    assert "".join(chunks) == single_batch("pq\nr")


def test_write_only_callback_retries_rejected_diagnostic():
    accepted = StringIO()
    error = OSError("diagnostic rejected")

    class WriteOnly:
        reject = True

        def write(self, text):
            if text.endswith("diagnostic\n") and self.reject:
                self.reject = False
                raise error
            written = accepted.write(text)
            if text.endswith("p"):
                with pytest.raises(OSError) as caught:
                    stream.write("diagnostic\n")
                assert caught.value is error
                assert accepted.getvalue() == single_batch("p")
                assert stream.write("diagnostic\n") == 11
                assert accepted.getvalue() == single_batch("pdiagnostic\n")
            return written

    stream = TimestampedStream(WriteOnly(), fixed_clock)
    assert stream.write("p") == 1
    assert stream.write("q") == 1
    assert accepted.getvalue() == single_batch("pdiagnostic\nq")


def test_write_only_callback_before_rejection():
    chunks = []

    class WriteOnly:
        rejecting = True

        def tell(self):
            # A callback before acceptance can report that no text has
            # reached the sink yet, even though it cannot read or seek.
            return sum(map(len, chunks))

        def write(self, text):
            if self.rejecting:
                self.rejecting = False
                assert stream.write("diagnostic") == 10
                assert "".join(chunks) == single_batch("diagnostic")
                raise OSError("write rejected")
            chunks.append(text)
            return len(text)

    stream = TimestampedStream(WriteOnly(), fixed_clock)
    with pytest.raises(OSError, match="write rejected"):
        stream.write("p")
    assert "".join(chunks) == single_batch("diagnostic")
    stream.write("q")
    assert "".join(chunks) == single_batch("diagnosticq")


@pytest.mark.parametrize("seekable", [True, False])
def test_buffered_line_before_rejected_callback_write(seekable):
    class CallbackBuffer(TextIOWrapper):
        def write(self, text):
            if text.endswith("p"):
                assert stream.write("q") == 1
                raise OSError("write rejected")
            return super().write(text)

    raw = BytesIO() if seekable else NonseekableBuffer()
    with CallbackBuffer(raw, encoding="utf-8") as buffer:
        stream = TimestampedStream(buffer, fixed_clock)
        stream.write("a\n")
        assert buffer.buffer.getvalue() == b""
        with pytest.raises(OSError, match="write rejected"):
            stream.write("p")
        stream.write("r")
        if seekable:
            buffer.seek(0)
            assert buffer.read() == single_batch("a\nqr")
        else:
            stream.flush()
            assert raw.getvalue().decode() == single_batch("a\nqr")


@pytest.mark.parametrize("flush_first", [False, True])
@pytest.mark.parametrize("prior", ["a\n", "雪🙂\n"])
@pytest.mark.parametrize("reject", [True, False])
def test_buffered_line_before_overlapping_write(prior, flush_first, reject):
    pending = Event()
    release = Event()

    class DelayedBuffer(TextIOWrapper):
        def write(self, text):
            if text.endswith("p"):
                pending.set()
                assert release.wait(timeout=5)
                if reject:
                    raise OSError("write rejected")
            return super().write(text)

    with DelayedBuffer(BytesIO(), encoding="utf-8") as buffer:
        stream = TimestampedStream(buffer, fixed_clock)
        stream.write(prior)
        if flush_first:
            stream.flush()
        with ThreadPoolExecutor(max_workers=1) as pool:
            first = pool.submit(stream.write, "p")
            try:
                assert pending.wait(timeout=5)
                assert bool(buffer.buffer.getvalue()) == flush_first
                assert stream.write("q") == 1
            finally:
                release.set()
            if reject:
                with pytest.raises(OSError, match="write rejected"):
                    first.result()
            else:
                assert first.result() == 1
        buffer.seek(0)
        assert buffer.read() == single_batch(prior + ("q" if reject else "qp"))


@pytest.mark.parametrize("first_returns_first", [False, True])
@pytest.mark.parametrize(
    "prior, first, second",
    [
        ("雪🙂\n", "first\n", "b"),
        ("雪🙂", "first", "b\n"),
        ("a\n", "p", "p"),
        ("a\n", "p", "pq\n"),
    ],
)
def test_buffered_writers_follow_acceptance_order(prior, first, second, first_returns_first):
    # The second call reaches the buffer first. Either call may return first.
    first_entered = Event()
    second_accepted = Event()
    release_first = Event()
    release_second = Event()
    attempts = []

    class SharedBuffer(TextIOWrapper):
        def write(self, text):
            attempts.append(text)
            attempt = len(attempts)
            if attempt == 2:
                first_entered.set()
                assert release_first.wait(timeout=5)
            written = super().write(text)
            if attempt == 3:
                second_accepted.set()
                assert release_second.wait(timeout=5)
            return written

    with SharedBuffer(BytesIO(), encoding="utf-8") as buffer:
        stream = TimestampedStream(buffer, fixed_clock)
        assert stream.write(prior) == len(prior)
        with ThreadPoolExecutor(max_workers=2) as pool:
            a = pool.submit(stream.write, first)
            try:
                assert first_entered.wait(timeout=5)
                b = pool.submit(stream.write, second)
                assert second_accepted.wait(timeout=5)
                if first_returns_first:
                    release_first.set()
                    assert a.result(timeout=5) == len(first)
                else:
                    release_second.set()
                    assert b.result(timeout=5) == len(second)
            finally:
                release_first.set()
                release_second.set()
            assert a.result() == len(first)
            assert b.result() == len(second)
        assert stream.write("tail") == 4
        buffer.seek(0)
        assert buffer.read() == single_batch(prior + second + first + "tail")
        assert len(attempts) == 4  # No writer was called twice to repair a stamp.


@pytest.mark.parametrize("backend", [StringIO, TextIOWrapper])
def test_callback_catches_its_own_rejection(backend):
    error = OSError("diagnostic rejected")
    caught = []

    class CallbackBuffer(backend):
        def write(self, text):
            if text.endswith("diagnostic\n"):
                raise error
            count = super().write(text)
            if text.endswith("p"):
                try:
                    stream.write("diagnostic\n")
                except OSError as exc:
                    caught.append(exc)
            return count

    args = (BytesIO(), "utf-8") if backend is TextIOWrapper else ()
    with CallbackBuffer(*args) as buffer:
        stream = TimestampedStream(buffer, fixed_clock)
        assert stream.write("p") == 1
        assert caught == [error]
        assert stream.write("q") == 1
        buffer.seek(0)
        assert buffer.read() == single_batch("pq")


def test_nonseekable_callback_retries_diagnostic_at_current_position():
    accepted = StringIO()
    error = OSError("diagnostic rejected")

    class CountingSink:
        reject = True

        def seekable(self):
            return False

        def tell(self):
            return accepted.tell()

        def write(self, text):
            if text.endswith("diagnostic\n") and self.reject:
                self.reject = False
                raise error
            written = accepted.write(text)
            if text.endswith("p"):
                with pytest.raises(OSError) as caught:
                    stream.write("diagnostic\n")
                assert caught.value is error
                assert stream.write("diagnostic\n") == 11
            return written

    stream = TimestampedStream(CountingSink(), fixed_clock)
    assert stream.write("p") == 1
    assert stream.write("q") == 1
    assert accepted.getvalue() == single_batch("pdiagnostic\nq")


def test_failed_diagnostic_preserves_original_rejection():
    original = OSError("write rejected")
    diagnostic = OSError("diagnostic rejected")
    attempts = []
    accepted = StringIO()

    class WriteOnly:
        def tell(self):
            return accepted.tell()

        def write(self, text):
            attempts.append(text)
            if len(attempts) == 1:
                with pytest.raises(OSError) as inner:
                    stream.write("diagnostic")
                assert inner.value is diagnostic
                raise original
            if len(attempts) == 2:
                raise diagnostic
            return accepted.write(text)

    stream = TimestampedStream(WriteOnly(), fixed_clock)
    with pytest.raises(OSError) as caught:
        stream.write("p")
    assert caught.value is original
    assert accepted.getvalue() == ""
    assert stream.write("p") == 1
    assert attempts == [single_batch(s) for s in ("p", "diagnostic", "p")]
    assert accepted.getvalue() == single_batch("p")


def test_unhandled_write_only_callback_error_reaches_outer_caller():
    diagnostic = OSError("diagnostic rejected")
    accepted = StringIO()

    class WriteOnly:
        rejecting = True

        def write(self, text):
            if self.rejecting:
                self.rejecting = False
                stream.write("diagnostic")
                pytest.fail("the rejected callback returned successfully")
            if text.endswith("diagnostic"):
                raise diagnostic
            return accepted.write(text)

    stream = TimestampedStream(WriteOnly(), fixed_clock)
    with pytest.raises(OSError) as caught:
        stream.write("p")
    assert caught.value is diagnostic
    assert accepted.getvalue() == ""
    assert stream.write("p") == 1
    assert accepted.getvalue() == single_batch("p")


def test_write_after_text_wrapper_iteration():
    with TextIOWrapper(BytesIO(b"previous\n"), encoding="utf-8") as buffer:
        assert next(buffer) == "previous\n"
        stream = TimestampedStream(buffer, fixed_clock)
        assert stream.write("p") == 1
        buffer.seek(0)
        assert buffer.read() == "previous\n2040-03-04T05:06:07+00:00 p"


class Pipe:
    """An in-memory sink with no readable cursor."""

    def __init__(self):
        self._sink = StringIO()

    def seekable(self):
        return False

    def write(self, text):
        return self._sink.write(text)

    def getvalue(self):
        return self._sink.getvalue()


class BufferedPipe(TextIOWrapper):
    def __init__(self):
        super().__init__(BytesIO(), encoding="utf-8")

    def seekable(self):
        return False

    def getvalue(self):
        self.flush()
        return self.buffer.getvalue().decode("utf-8")


def test_nonseekable_wrapper_keeps_fragments_buffered_until_flush():
    with BufferedPipe() as buffer:
        stream = TimestampedStream(buffer, fixed_clock)
        stream.write("p")
        stream.write("q")
        assert buffer.buffer.getvalue() == b""
        stream.flush()
        assert buffer.buffer.getvalue().decode() == single_batch("pq")


def test_text_wrapper_keeps_fragments_buffered_until_flush():
    raw = BytesIO()
    with TextIOWrapper(raw, encoding="utf-8") as buffer:
        stream = TimestampedStream(buffer, fixed_clock)
        stream.write("p")
        stream.write("q")
        assert raw.getvalue() == b""
        stream.flush()
        assert raw.getvalue().decode() == single_batch("pq")


def test_overlapping_write_only_rejections_reach_their_callers():
    pending = Event()
    release = Event()
    first_error = OSError("first rejected")
    second_error = OSError("second rejected")
    accepted = StringIO()

    class RejectingSink:
        def write(self, text):
            if text.endswith("p"):
                pending.set()
                assert release.wait(timeout=5)
                raise first_error
            if text.endswith("q"):
                raise second_error
            return accepted.write(text)

    stream = TimestampedStream(RejectingSink(), fixed_clock)
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(stream.write, "p")
        try:
            assert pending.wait(timeout=5)
            with pytest.raises(OSError) as second:
                stream.write("q")
            assert second.value is second_error
        finally:
            release.set()
        assert first.exception() is first_error
    assert stream.write("r") == 1
    assert accepted.getvalue() == single_batch("r")


class WriteOnlySink:
    def __init__(self):
        self.chunks = []

    def write(self, text):
        self.chunks.append(text)
        return len(text)


class NonseekableBuffer(BytesIO):
    def seekable(self):
        return False

    def tell(self):
        raise OSError("not seekable")


class RedirectedText(TextIOWrapper):
    def __init__(self):
        super().__init__(NonseekableBuffer(), encoding="utf-8")


@pytest.mark.parametrize(
    "backend", [StringIO, TextIOWrapper, Pipe, BufferedPipe, RedirectedText, WriteOnlySink]
)
def test_writer_can_continue_line_before_first_write_returns(backend):
    accepted = Event()
    release = Event()

    class PausingBuffer(backend):
        def write(self, text):
            count = super().write(text)
            if text.endswith("p"):
                accepted.set()
                assert release.wait(timeout=5)
            return count

    if backend is TextIOWrapper:
        buffer = PausingBuffer(BytesIO(), encoding="utf-8")
    else:
        buffer = PausingBuffer()
    stream = TimestampedStream(buffer, fixed_clock)
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(stream.write, "p")
        try:
            assert accepted.wait(timeout=5)
            assert stream.write("q\n") == 2
        finally:
            release.set()
        assert first.result() == 1
    assert stream.write("r") == 1
    if backend is TextIOWrapper:
        buffer.seek(0)
        assert buffer.read() == single_batch("pq\nr")
    elif backend is WriteOnlySink:
        assert "".join(buffer.chunks) == single_batch("pq\nr")
    elif backend is RedirectedText:
        stream.flush()
        assert buffer.buffer.getvalue().decode() == single_batch("pq\nr")
    else:
        assert buffer.getvalue() == single_batch("pq\nr")


@pytest.mark.parametrize(
    "backend", [StringIO, TextIOWrapper, Pipe, BufferedPipe, RedirectedText, WriteOnlySink]
)
@pytest.mark.parametrize("rejected", ["p\n", "p"])
def test_rejection_preserves_intervening_successful_write(backend, rejected):
    pending = Event()
    release = Event()

    class PausingBuffer(backend):
        def write(self, text):
            if not pending.is_set():
                pending.set()
                assert release.wait(timeout=5)
                raise OSError("write rejected")
            return super().write(text)

    if backend is TextIOWrapper:
        buffer = PausingBuffer(BytesIO(), encoding="utf-8")
    else:
        buffer = PausingBuffer()
    stream = TimestampedStream(buffer, fixed_clock)
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(stream.write, rejected)
        try:
            assert pending.wait(timeout=5)
            assert stream.write("q") == 1
            if backend is RedirectedText:
                stream.flush()
                assert buffer.buffer.getvalue().decode() == single_batch("q")
        finally:
            release.set()
        with pytest.raises(OSError, match="write rejected"):
            first.result()
    assert stream.write("p\n") == 2
    if backend is TextIOWrapper:
        buffer.seek(0)
        output = buffer.read()
    elif backend is WriteOnlySink:
        output = "".join(buffer.chunks)
    elif backend is RedirectedText:
        stream.flush()
        output = buffer.buffer.getvalue().decode()
    else:
        output = buffer.getvalue()
    assert output == "2040-03-04T05:06:07+00:00 qp\n"


@pytest.mark.parametrize("backend", [StringIO, TextIOWrapper])
@pytest.mark.parametrize("reject", [True, False])
def test_second_writer_reaches_buffer_first(backend, reject):
    pending = Event()
    release = Event()

    class DelayedBuffer(backend):
        def seekable(self):
            return not reject

        def tell(self):
            if reject:
                raise OSError("not seekable")
            return super().tell()

        def write(self, text):
            if not pending.is_set():
                pending.set()
                assert release.wait(timeout=5)
                if reject:
                    raise OSError("write rejected")
            return super().write(text)

    if backend is TextIOWrapper:
        raw = BytesIO()
        buffer = DelayedBuffer(raw, encoding="utf-8", write_through=True)

        def output():
            return raw.getvalue().decode("utf-8")
    else:
        buffer = DelayedBuffer()
        output = buffer.getvalue

    stream = TimestampedStream(buffer, fixed_clock)
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(stream.write, "p")
        try:
            assert pending.wait(timeout=5)
            assert stream.write("q") == 1
            assert output() == single_batch("q")
        finally:
            release.set()
        if reject:
            with pytest.raises(OSError, match="write rejected"):
                first.result()
        else:
            assert first.result() == 1
    assert stream.write("r") == 1
    assert stream.write("\ns") == 2
    assert output() == single_batch("qr\ns" if reject else "qpr\ns")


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
