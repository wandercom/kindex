"""Sentence boundaries in streamed, time-labelled bulletins."""

import json
import random
from io import BytesIO

import pytest

from kindex.llm import _OpenAIResponsesMessages, _PrivateMessages, _read_stream, _releasable


@pytest.mark.parametrize(("text", "expected"), [
    ('23:59:59 "Rain eased."\n', (22, '23:59:59 "Rain eased."', "\n")),
    ("23:59:59 Rain eased.\n", (20, "23:59:59 Rain eased.", "\n")),
])
def test_release_through_sentence_only(text, expected):
    n = _releasable(text)
    assert (n, text[:n], text[n:]) == expected


@pytest.mark.parametrize("text", [
    "", "\n", "Forecast:\n", '"Rain eased"\n', '"Rain eased.', '"Rain eased."', '"Rain eased."more',
])
def test_no_premature_release(text):
    assert _releasable(text) == 0


def test_last_safe_boundary_before_an_open_block():
    safe = 'First. "Wind rose!"'
    block = '\n-----BEGIN EXAMPLE-----\n"Still inside?"\n\n'
    assert _releasable(safe + block) == len(safe)


def test_last_sentence_after_a_complete_inline_header_is_releasable():
    text = '23:59:59 "Rain eased." Cookie: item="one." ; other=two\n00:00:00 "Clear?"'
    assert _releasable(text + "\n") == len(text)


def _check_stream(steps, *, expected_text=None):
    """Check each callback before the next delta, then check the final flush."""
    shown = []

    def events():
        expected = []
        for delta, release in steps:
            event = {"type": "response.output_text.delta", "delta": delta}
            yield f"data: {json.dumps(event)}\n".encode()
            if release:
                expected.append(release)
            assert shown == expected
        yield b'data: {"type":"response.completed","response":{}}\n'

    _read_stream(events(), shown.append)
    if expected_text is None:
        expected_text = "".join(delta for delta, _ in steps)
    assert "".join(shown) == expected_text


def test_split_midnight_continuation_and_blank_line():
    _check_stream([
        ('23:59:59 "Rain eased.', None),
        ('"', None),
        ("\n00:0", '23:59:59 "Rain eased."'),
        ('0:00 "Clear?', None),
        ('"\n', '\n00:00:00 "Clear?"'),
        ("", None),
        (" \n00:00:01 ", "\n \n"),
        ("Fresh update", None),
    ])


@pytest.mark.parametrize("label", ["Forecast", "FortuneCookie"])
def test_ordinary_label_keeps_its_format_and_releases_at_the_quote(label):
    line = f'23:59:59 {label}: "Rain eased."'
    _check_stream([(line + "\n", line)])


@pytest.mark.parametrize("header", ["Authorization", "Proxy-Authorization", "Cookie", "  sEt-CoOkIe"])
def test_quoted_header_keeps_its_whole_value_until_the_next_line(header):
    before = '23:59:59 "Rain eased."'
    after = '00:00:00 "Clear?"'
    masked = f"\n{header}: [REDACTED]\r\n{after}"
    _check_stream([
        (f'{before}\n{header}: item="one." ', before),
        ('; other="two!" ', None),
        ("; last=three", None),
        (f"\r\n{after}\n", masked),
    ], expected_text=before + masked + "\n")


@pytest.mark.parametrize("label", ["", "23:59:59 "])
def test_header_split_across_deltas_is_redacted_on_final_flush(label):
    _check_stream([
        (label + "Coo", None),
        ('kie: item="one?"', None),
        ("\t; other=two", None),
    ], expected_text=label + "Cookie: [REDACTED]")


def test_quoted_command_header_waits_for_its_last_field():
    before = '23:59:59 "Rain eased."'
    _check_stream([
        (before + "\nexample -H 'Coo", before),
        ('kie: item="one." ', None),
        ("; other=two'", None),
    ], expected_text=before + "\nexample -H 'Cookie: [REDACTED]'")


@pytest.mark.parametrize(("header", "separator", "first", "rest"), [
    ("Cookie", " ", 'item="one."', "; other=two"),
    ("Authorization", " ", 'Digest realm="West?"', ', nonce="sample"'),
    ("Proxy-Authorization", "\n\n  ", 'Digest realm="East!"', ', nonce="other"'),
])
def test_quoted_header_in_a_mapping_stays_intact(header, separator, first, rest):
    before = '23:59:59 "Rain eased."'
    prefix = f"\n{{'{header}':{separator}'"
    after = "'}\n00:00:00 \"Clear?\""
    masked = prefix + "[REDACTED]" + after
    steps = [
        (before + prefix + first + " ", before),
        (rest, None),
        (after + "\n", masked),
    ]
    _check_stream(steps, expected_text=before + masked + "\n")
    _check_every_split("".join(delta for delta, _ in steps), before + masked)


@pytest.mark.parametrize("quote", ["'", '"'])
@pytest.mark.parametrize("after", ["", '\r\n00:00:00 "Clear?"\n'])
def test_unfinished_header_in_a_mapping_stops_at_the_line_end(quote, after):
    prefix = f'23:59:59 {{"Set-Cookie": {quote}'
    masked = prefix + "[REDACTED]"
    _check_stream([
        (prefix + "item=first. ", None),
        ("other=second\\", None),
        (after, masked + after[:-1] if after else None),
    ], expected_text=masked + after)


@pytest.mark.parametrize(("prefix", "masked_prefix"), [
    ("23:59:59 Authorization: ", "23:59:59 Authorization: "),
    (">Authorization: ", ">Authorization: "),
    ("{'Authorization': '", "{'Authorization': '"),
    ('Cookie: item="one." Authorization:\n\n  ', "Cookie: [REDACTED]\n\n  "),
    ('Cookie: item="one." Set-Cookie:\n23:59:59 Authorization: ',
     "Cookie: [REDACTED]\n23:59:59 Authorization: "),
])
def test_streamed_and_returned_answers_mask_the_same_header(monkeypatch, prefix, masked_prefix):
    deltas = [prefix + 'Digest realm="East?" ', ', nonce="two"\n', '00:00:00 "Clear?"\n']
    events = [{"type": "response.output_text.delta", "delta": delta} for delta in deltas]
    events.append({"type": "response.completed", "response": {"output_text": "".join(deltas)}})
    stream = BytesIO(b"".join(f"data: {json.dumps(event)}\n\n".encode() for event in events))
    monkeypatch.setattr("kindex.llm.urllib.request.urlopen", lambda request, timeout: stream)
    messages = _PrivateMessages(_OpenAIResponsesMessages(api_key="unused"))
    shown = []
    answer = messages.create(
        model="sample", max_tokens=100, messages=[{"role": "user", "content": "Show the sample log."}],
        on_text=shown.append,
    )
    expected = masked_prefix + '[REDACTED]\n00:00:00 "Clear?"\n'
    assert "".join(shown) == expected
    assert answer.content[0].text == expected
    _check_every_split("".join(deltas), expected[:-1])


@pytest.mark.parametrize(("header", "first", "rest"), [
    ("Cookie", 'item="one."', "; other=two"),
    ("Set-Cookie", 'item="one!"', "; Path=/sample"),
    ("Authorization", 'Digest realm="East?"', ', opaque="two"'),
    ("Proxy-Authorization", 'Digest realm="West."', ', nonce="three"'),
])
def test_time_label_before_a_header_preserves_only_the_label_and_name(header, first, rest):
    before = '23:59:58 "Rain eased."'
    label = f"\n23:59:59 {header}: "
    after = '\r\n00:00:00 "Clear?"'
    masked = label + "[REDACTED]" + after
    _check_stream([
        (before + label + first + " ", before),
        (rest, None),
        (after + "\n", masked),
    ], expected_text=before + masked + "\n")


@pytest.mark.parametrize("split", [False, True], ids=["together", "separate"])
def test_quoted_header_after_a_sentence_stays_together(split):
    before = '23:59:59 "Rain eased."'
    header = 'Cookie: item="one." '
    after = '\n00:00:00 "Clear?"'
    masked = " Cookie: [REDACTED]" + after
    steps = [(before + " ", before), (header, None)] if split else [(before + " " + header, before)]
    _check_stream([
        *steps,
        ("; other=two", None),
        (after + "\n", masked),
    ], expected_text=before + masked + "\n")


@pytest.mark.parametrize(("header", "first"), [
    ("Cookie", "id=first."),
    ("Set-Cookie", "id=first."),
    ("Authorization", "Bearer first."),
    ("Proxy-Authorization", "Basic first."),
])
def test_inline_header_is_protected_before_its_first_quote(header, first):
    before = '23:59:59 "Rain eased."'
    _check_stream([
        (f"{before} {header}: {first} ", before),
        ('; other="second!" ', None),
        ("; last=third", None),
    ], expected_text=f"{before} {header}: [REDACTED]")


@pytest.mark.parametrize(("separator", "tail", "visible"), [
    (" ", "Done.", " Done."),
    ("\n", "Done.", ""),
    ("\r", "Done.", ""),
    (" ", "other=second", ""),
])
def test_only_inline_auth_allows_trailing_prose(separator, tail, visible):
    _check_stream([
        ("Report." + separator, "Report."),
        ("Authorization: Bearer sample. ", None),
        (tail, None),
    ], expected_text=f"Report.{separator}Authorization: [REDACTED]{visible}")


@pytest.mark.parametrize("separator", [" ", "\u00a0"])
def test_inline_auth_and_following_prose_in_one_delta(separator):
    text = f"Report.{separator}Authorization: Bearer sample. Done.\nNext."
    masked = f"Report.{separator}Authorization: [REDACTED] Done.\nNext."
    _check_stream([(text + "\n", masked)], expected_text=masked + "\n")


def test_second_header_after_an_inline_token_is_not_trailing_prose():
    before = '23:59:59 "Rain eased."'
    headers = "Authorization: Bearer first. Proxy-Authorization: Negotiate second"
    after = '\n00:00:00 "Clear?"'
    masked = " Authorization: [REDACTED]" + after
    text = before + " " + headers + after + "\n"
    _check_every_split(text, before + masked)
    _check_stream([(text, before + masked)], expected_text=before + masked + "\n")
    _check_stream([
        (before + " ", before),
        (headers + after + "\n", masked),
    ], expected_text=before + masked + "\n")


def test_inline_header_waits_for_a_value_after_blank_lines():
    before = '23:59:59 "Rain eased."'
    masked = " Cookie:\n\n  [REDACTED]\n\n"
    _check_stream([
        (before + " ", before),
        ("Cookie:\n\n", None),
        ('  item="one!" ', None),
        ("; other=two\n\n", masked),
    ], expected_text=before + masked)


@pytest.mark.parametrize(
    "separator", [" ", "\n", "\n\n", "\n23:59:59 ", "\r", "\n>"],
    ids=["inline", "line", "paragraph", "label", "carriage-return", "blockquote"],
)
@pytest.mark.parametrize("realm", ["West. End!", "East"])
def test_header_redaction_at_every_delta_split(separator, realm):
    before = '23:59:59 "Rain eased."' + separator
    after = '\r\n00:00:00 "Clear?"'
    text = before + f'Authorization: Digest realm="{realm}" , opaque="sample"' + after + "\n"
    expected = before + "Authorization: [REDACTED]" + after
    _check_every_split(text, expected)


def _check_every_split(text, expected):
    """Every two-delta split releases the same text and flushes only the final newline."""
    document = {"output_text": text}

    def events(split, shown):
        for delta in (text[:split], text[split:]):
            event = {"type": "response.output_text.delta", "delta": delta}
            yield f"data: {json.dumps(event)}\n".encode()
        assert "".join(shown) == expected
        event = {"type": "response.completed", "response": document}
        yield f"data: {json.dumps(event)}\n".encode()

    for split in range(len(text) + 1):
        shown = []
        assert _read_stream(events(split, shown), shown.append) == document
        assert "".join(shown) == expected + "\n"


def test_a_header_ending_at_the_quote_can_be_masked_immediately():
    _check_stream([
        ('Cookie: item="one."', None),
        ("\n", "Cookie: [REDACTED]"),
        ("Next. ", "\nNext."),
    ], expected_text="Cookie: [REDACTED]\nNext. ")


def test_whitespace_before_a_header_value_does_not_separate_it_from_its_name():
    _check_stream([
        ("Report\n\nCookie:\n\n", "Report\n\n"),
        ('  item="one!" ', None),
        ("; other=two\n\n", "Cookie:\n\n  [REDACTED]\n\n"),
    ], expected_text="Report\n\nCookie:\n\n  [REDACTED]\n\n")


def test_open_block_cannot_move_the_cut_back_into_a_header():
    masked = "\nCookie: [REDACTED]\n[REDACTED]\nClear."
    _check_stream([
        ('Report.\nCookie: item="one." ; other=two\n', "Report."),
        ('-----BEGIN PRIVATE KEY-----\n"Inside?"\n', None),
        ("sample\n-----END PRIVATE KEY-----\n", None),
        ("Clear. ", masked),
    ], expected_text="Report." + masked + " ")


def test_header_masking_keeps_a_private_key_block_intact():
    masked = '23:59:59 Authorization: [REDACTED]\n00:00:00 "Clear?"'
    _check_stream([
        ("23:59:59 Authorization: -----BEGIN PRIVATE KEY-----\n", None),
        ('"Sample!"\n\n', None),
        ('-----END PRIVATE KEY-----\n00:00:00 "Clear?"\n', masked),
    ], expected_text=masked + "\n")


def test_adjacent_headers_leave_the_preceding_paragraph_releasable():
    paragraph = "Report\n\n"
    masked = "Cookie: [REDACTED]\nAuthorization: [REDACTED]\n\n"
    _check_stream([
        (paragraph + 'Cookie: item="one." ; other=two\nAuthorization: Three. ', paragraph),
        ("four", None),
        ("\n\n", masked),
    ], expected_text=paragraph + masked)


@pytest.mark.parametrize("label", ["", "23:59:59 ", ">", "> "])
def test_empty_header_does_not_hide_the_next_header_from_the_redactor(label):
    before = '23:59:58 "Rain eased."'
    after = '\n00:00:00 "Clear?"'
    masked = f"\nCookie:[REDACTED]\n{label}Authorization:\n\n  [REDACTED]" + after
    _check_stream([
        (before + f"\nCookie:\n{label}Authorization:\n\n", before),
        ('  Digest realm="East?" ', None),
        (', opaque="sample"' + after + "\n", masked),
    ], expected_text=before + masked + "\n")


def test_overlapping_headers_do_not_expose_either_value():
    _check_stream([
        ('Cookie:\nitem="one." ; other=two Authorization:\n\n', None),
        ('  Digest realm="East?" ', None),
        (', opaque="sample"', None),
    ], expected_text="Cookie:[REDACTED]\nAuthorization:\n\n  [REDACTED]")


@pytest.mark.parametrize("separator", ["\n", "\r\n", "\n\n"])
def test_second_header_on_the_same_line_protects_its_continuation(separator):
    before = '23:59:59 "Rain eased."'
    after = '\n00:00:00 "Clear?"'
    masked = "\nCookie: [REDACTED]" + separator + "  [REDACTED]" + after
    steps = [
        (before + '\nCookie: item="one." ; other=two Authorization:' + separator, before),
        ('  Digest realm="East?" ', None),
        (', opaque="sample"' + after + "\n", masked),
    ]
    _check_stream(steps, expected_text=before + masked + "\n")
    _check_every_split("".join(delta for delta, _ in steps), before + masked)


@pytest.mark.parametrize("seed", range(10))
def test_bulletin_splits_and_flushes(seed):
    rng = random.Random(seed)
    steps = []
    pending = ""
    for second in range(50):
        sentence = rng.choice(['"Rain eased."', '"Wind rose!"', '"Clear?"', "Fog lifted."])
        line = f"00:00:{second:02d} {sentence}"
        split = rng.randint(0, len(line))
        steps.append((line[:split], None))
        separator = rng.choice(["\n", "\t", " ", "\n\n", ""])
        if not separator:
            # End the stream without confirming the last sentence with whitespace.
            steps.append((line[split:], None))
            _check_stream(steps)
            steps = []
            pending = ""
        elif separator == "\n\n":
            steps.append((line[split:] + separator, pending + line + separator))
            pending = ""
        else:
            steps.append((line[split:] + separator, pending + line))
            pending = separator
    _check_stream(steps)
