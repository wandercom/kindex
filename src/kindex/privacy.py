"""Kindex-owned text boundaries: deterministic, local credential minimization.

This is not an entropy detector, a secret vault, or a historical cleanup tool.
It recognizes credential formats and explicit credential-bearing fields. Ordinary
hashes, IDs, email addresses and IP addresses are preserved. Known secret values
the user lists in ``secret_mask`` files are masked as their key names first
(see ``secret_mask``). Never use this on
operational authentication headers; use it on stored data and model/log output.
"""

from __future__ import annotations

import json
import builtins
import logging
import re
import traceback
from typing import Any

from .secret_mask import mask as mask_known_secrets

POLICY_VERSION = "credentials-v1"
REDACTED = "[REDACTED]"

_SENSITIVE_FIELDS = frozenset({
    "authorization", "proxyauthorization", "apikey", "apitoken",
    "accesstoken", "refreshtoken", "idtoken", "password", "passwd",
    "secret", "clientsecret", "secretkey", "secretaccesskey", "privatekey",
    "signingkey", "cookie", "setcookie", "credentials", "token", "authtoken",
})
_FIELD_NAME = re.compile(r"[^a-z0-9]")
_PLACEHOLDER = re.compile(r"^(?:\[REDACTED\]|\$[A-Za-z_][A-Za-z0-9_]*|\$\{[A-Za-z_][A-Za-z0-9_]*\})$")
_KEYS = re.compile(
    r"(?<![A-Za-z0-9])(?:"
    r"sk-(?:ant-(?:api\d+-)?|proj-|svcacct-)?[A-Za-z0-9_-]{20,}"
    r"|(?:gh[pousr]_|github_pat_)[A-Za-z0-9_]{20,}"
    r"|xox[baprs]-[A-Za-z0-9-]{10,}"
    r"|AKIA[0-9A-Z]{16}"
    r"|AIza[0-9A-Za-z_-]{35}"
    r"|(?:rk|sk)_(?:live|test)_[A-Za-z0-9]{16,}"
    r"|eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+"
    r")(?![A-Za-z0-9_-])"
)
_PRIVATE_KEY = re.compile(
    r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----[\s\S]*?"
    r"(?:-----END (?:[A-Z0-9 ]+ )?PRIVATE KEY-----|\Z)"
)
_URL_USERINFO = re.compile(r"(?<![A-Za-z0-9+.-])(?P<scheme>[A-Za-z][A-Za-z0-9+.-]*://)[^\s/@]+@")
_URL_CREDENTIAL = re.compile(
    r"(?P<prefix>[?&](?:key|token|auth|api[_-]?key|access[_-]?token|"
    r"refresh[_-]?token|password|secret)=)(?P<value>[^\s&#\"'<>]+)", re.I,
)
_AUTH = re.compile(
    r"(?P<prefix>\b(?:Authorization|Proxy-Authorization)[\"']?\s*[:=]\s*"
    r"[\"']?(?:Bearer|Basic|Token)\s+)(?P<value>[A-Za-z0-9._~+/=-]+)", re.I,
)
# Explicit assignments in prose, shell, JSON, YAML and URL query strings.
# Environment key prefixes are recognized; *_env names are deliberately not.
_ASSIGNMENT_NAME = (
    r"(?<![A-Za-z0-9_])(?:[A-Za-z][A-Za-z0-9_]*[_-])?"
    r"(?:api[_-]?key|api[_-]?token|access[_-]?token|refresh[_-]?token|"
    r"client[_-]?secret|secret[_-]?access[_-]?key|secret[_-]?key|"
    r"password|passwd|private[_-]?key|authorization|proxy[_-]?authorization|"
    r"cookie|set[_-]?cookie|secret)\b[\"']?"
)
_ASSIGNMENT_VALUE = r'''"(?:[^"\\\n]|\\.)*"|'(?:[^'\\\n]|\\.)*'|[^\s,;&\}\"']+'''
_INLINE_ASSIGNMENT = rf"{_ASSIGNMENT_NAME}[^\S\r\n]*[:=][^\S\r\n]*(?:{_ASSIGNMENT_VALUE})"
# Match the start of the string or a line after CR, LF or CRLF. Keep
# indentation separate so it can never consume the next header.
_HEADER_START = r"(?<![^\r\n])[^\S\r\n]*"
# Even when the matcher backtracks, one CRLF is only one line break.
_LINE_BREAK = r"(?:\r\n|\r(?!\n)|\n)"
_SYMBOL_MARKER = r"[^\x00-\x7f\w\s]"
_LIST_MARKER = rf"(?:[-*+]|{_SYMBOL_MARKER})[^\S\r\n]+"
_QUOTED_LABEL = (
    r"""(?:'[^'=\\\r\n]+'|"[^"=\\\r\n]+"|"""
    r"‘[^’=\\\r\n]+’|“[^”=\\\r\n]+”)"
)
# An '=' inside a Markdown link destination or autolink belongs to the URL.
# Keep checking assignments in the label, after the link and in URL parameters.
_INLINE_LINK = (
    r"[*_]{0,3}(?:!?\[[^\]=\r\n]*\]\([^\r\n)]*\)|<https?://[^\s<>]+>)"
    r"(?![*_]{0,3}[^\S\r\n]*=)"
)
_COOKIE_PAIR = r"[^\s=]+[^\S\r\n]*="
# Walk all nested list markers before checking the item. Never backtrack to
# treat an inner dash as prose, or strip a cookie name such as '- =value'.
_LIST_PREFIX = rf"(?:(?!{_COOKIE_PAIR}){_LIST_MARKER})*(?!{_LIST_MARKER})"
# Alphabetic units need a separator so an alphanumeric token or a bare
# numeric credential cannot be mistaken for a measurement.
_MEASUREMENT = r"[+-]?\d+(?:\.\d+)?(?:[^\S\r\n]*[°%]|[^\S\r\n]+[^\W\d_]+)"
# Require a phrase at the start of a caption and after a colon, so a
# short list or key/value pair stays protected. Commas can add one word.
_CAPTION_WORD = r'[^\s\[\]{},:"=]+'
_CAPTION_WORDS = rf"(?=\w){_CAPTION_WORD}(?:[^\S\r\n]+{_CAPTION_WORD})*"
_MEASURED_LABEL = rf"{_CAPTION_WORDS}[^\S\r\n]*=[^\S\r\n]*{_MEASUREMENT}"
_MEASURED_DETAIL = rf"(?:[^\S\r\n]+\({_MEASURED_LABEL}\))?"
_PROSE_WORD = rf"\*{{0,3}}(?=\w){_CAPTION_WORD}"
_CAPTION_LABEL = rf"(?:{_PROSE_WORD}|{_QUOTED_LABEL})"
_PHRASE = rf"{_CAPTION_WORDS}[^\S\r\n]+{_CAPTION_WORD}"
_CAPTION_PHRASE = (
    # Quotes can enclose just a label or the whole phrase.
    rf'(?:{_CAPTION_LABEL}(?:[^\S\r\n]+(?:{_CAPTION_WORD}|"[^"=\\\r\n]+"))+'
    rf"""|"{_PHRASE}"|“{_PHRASE}”|'{_PHRASE}'|‘{_PHRASE}’)"""
)
_BRACKETED_CAPTION = (
    rf"\[(?:{_CAPTION_LABEL}:[^\S\r\n]+)?{_CAPTION_PHRASE}"
    rf"(?::[^\S\r\n]+{_CAPTION_PHRASE}|,[^\S\r\n]+{_CAPTION_WORDS})*"
    rf"{_MEASURED_DETAIL}\]"
)
# A Markdown blockquote can contain a label and a phrase on the same
# line. A YAML folded scalar would start its contents on the next line.
_BLOCKQUOTE = (
    rf"(?:>[^\S\r\n]*)+{_CAPTION_WORDS}:[^\S\r\n]+{_CAPTION_PHRASE}"
    r"(?=[,\s]|\Z)(?![^\S\r\n]*=)"
)
# A list item or indented label can introduce prose. Require two words
# before any comment. Only allow assignments that will be masked separately.
_LABELED_PROSE = (
    rf"(?:\*{{0,3}}{_CAPTION_WORDS}|{_QUOTED_LABEL}):[^\S\r\n]+"
    rf"{_PROSE_WORD}(?:[^\S\r\n]+{_PROSE_WORD})+{_MEASURED_DETAIL}"
    rf"(?:,[^\S\r\n]+(?:{_CAPTION_WORDS}|{_INLINE_ASSIGNMENT}))*"
    r"[^\S\r\n]*(?=[\r\n]|\Z)"
)
# A closed label or task box followed by prose is not a YAML collection.
# Match quoted words in full so a ']' inside a quoted item cannot end it.
_LABEL_WORD = rf"(?:(?=\w){_CAPTION_WORD}|{_QUOTED_LABEL})"
_ANNOTATED_PROSE = (
    rf"\[(?: |{_LABEL_WORD}(?:[^\S\r\n]+{_LABEL_WORD})*"
    rf"|{_MEASURED_LABEL})\]"
    # Check for an assignment after any dash or bullet, including emphasis.
    rf"[^\S\r\n]+{_LIST_PREFIX}(?!{_COOKIE_PAIR})\*{{0,3}}\w"
)
# A flat sequence ends at the first ']'. An apostrophe following a word
# character is literal, so it cannot extend a label across the next one.
# Nested or quoted items can contain ']' and need the final bracket.
_YAML_SEQUENCE = (
    r"""\[(?:[^\[\]"'\r\n]|(?<=\w)')*"""
    r"""(?:(?:[\["]|(?<!\w)')[^\r\n]*)?\]"""
)
# YAML anchors and tags can precede a scalar. Protect a flow collection or
# a cookie pair inside it, without treating an '=' after a task box as one.
_YAML_VALUE = (
    r"(?:[&!][^\s,\[\]{}]*[^\S\r\n]+"
    rf"|(?:{_YAML_SEQUENCE}|\{{[^\r\n]*\}})[^\S\r\n]*(?:#|[\r\n]|\Z)"
    r"|[\[{][^\]}\r\n]*=)"
)
_QUOTED_PROSE = (
    # Punctuation can join a quoted label to a word or another quoted label.
    # Require it outside the quotes and exclude assignment and escape syntax.
    rf"""(?:{_QUOTED_LABEL}[^\w\s='"\\]+(?:\w|{_QUOTED_LABEL}(?![^\S\r\n]*=))"""
    # A parenthesized annotation between a closed label and prose can
    # contain a measurement such as "(angle=30°)".
    rf"|{_QUOTED_LABEL}:?[^\S\r\n]+\(\w[^()\r\n]*\)[^\S\r\n]+\w"
    # Check the first word after a label and any blockquote or list markers.
    rf"|{_QUOTED_LABEL}:?[^\S\r\n]*{_LINE_BREAK}[^\S\r\n]*(?:>[^\S\r\n]*)*"
    # A symbol such as an arrow can touch the text on the continuation line.
    rf"(?:{_LIST_MARKER}|{_SYMBOL_MARKER})?"
    r"(?:\[[^\[\]=\r\n]+\][^\S\r\n]+)?"  # Task box or bracketed annotation.
    rf"(?:{_INLINE_LINK}|(?!{_COOKIE_PAIR})\*{{0,3}}"
    rf"(?:\w|(?:{_QUOTED_LABEL}|`[^`=\r\n]+`)(?![^\S\r\n]*=)"
    r"|\(\w[^)\r\n]*\)))"
    # A second word can complete a cookie name ("session id=value").
    # Check both leading tokens for assignment, allowing measurements later.
    rf"|(?![^\s=]+(?:[^\S\r\n]+|{_LINE_BREAK}[^\S\r\n]*){_COOKIE_PAIR})"
    # A wrap can separate the first two words only inside an open quote.
    r"(?=[^\s=]+[^\S\r\n][^\w=\r\n]*\w"
    rf"""|(?:'[^'\s=]+|"[^"\s=]+){_LINE_BREAK}[^\S\r\n]*\w)"""
    # Leading apostrophes in elisions and decades need no closing quote.
    r"(?:'(?:[^\W\d_]+|[0-9]0s)[^\S\r\n](?![^'\r\n]*'[^\S\r\n]*=)"
    # Allow a matching quote on a later line of the same paragraph.
    r"""|(?P<quote>['"])"""
    rf"(?:(?!(?P=quote))[^\r\n]|{_LINE_BREAK}(?![^\S\r\n]*(?:{_LINE_BREAK}|\Z)))+"
    r"(?P=quote)(?![^\S\r\n]*=)))"
)
# Both redaction passes must leave an empty heading's paragraph available
# for independent credential checks. Links and annotated prose can be
# indented, but a standalone bracketed caption could then be a YAML list.
_EMPTY_COOKIE = (
    rf"(?P<heading>(?P<indent>{_HEADER_START})Cookie:)"
    rf"(?=(?:[^\S\r\n]*{_LINE_BREAK}){{2,}}"
    rf"(?:[^\S\r\n]*{_LIST_PREFIX}"
    rf"(?:{_INLINE_LINK}|{_ANNOTATED_PROSE}|{_BLOCKQUOTE}|{_LABELED_PROSE})"
    # A quoted key at the heading's level starts a sibling field regardless
    # of the format of its contents. Indented keys may belong to Cookie.
    r"|(?!(?P=indent)[^\S\r\n]+)[^\S\r\n]*"
    rf"(?:{_BRACKETED_CAPTION}|{_QUOTED_LABEL}:)[^\S\r\n]*(?:[\r\n]|\Z)"
    # YAML permits a sequence dash aligned with its parent key. A mapping
    # without the dash still needs deeper indentation to belong to Cookie.
    # A Markdown heading starts a YAML comment, even if it contains a colon.
    r"|(?!(?P=indent)-?[^\S\r\n]+(?!#{1,6}[^\S\r\n])\S[^\r\n]*:[^\S\r\n]+\S)"
    # A scalar, including an aligned sequence item, can end in a YAML comment.
    rf"(?!(?:[^\S\r\n]+|(?P=indent)-[^\S\r\n]+)(?:{_LIST_MARKER})*"
    r"\S+(?:[^\S\r\n]+#|[^\S\r\n]*(?:[\r\n]|\Z)))"
    rf"[^\S\r\n]*{_LIST_PREFIX}"
    # A cookie name can contain apostrophes. Check the entire leading
    # name for an assignment before interpreting quotes as a label.
    rf"(?!{_YAML_VALUE}|{_COOKIE_PAIR})"
    rf"""(?:[^\s"']|{_QUOTED_PROSE})))"""
)
_HEADER = re.compile(
    _EMPTY_COOKIE + r"|"
    rf"(?P<prefix>{_HEADER_START}(?:Authorization|Proxy-Authorization|Cookie|Set-Cookie):\s*)[^\r\n]+",
    re.I,
)
_KEY_DECLARATION = re.compile(
    r"(?P<prefix>\bAPI[ _-]?(?:key|token)\s+is\s+)"
    r"(?P<value>[^\s,;]+)", re.I,
)
_ASSIGNMENT = re.compile(
    _EMPTY_COOKIE + r"|"
    rf"(?P<prefix>{_ASSIGNMENT_NAME}\s*[:=]\s*)(?P<value>{_ASSIGNMENT_VALUE})",
    re.I,
)


def _field_sensitive(key: str) -> bool:
    normalized = _FIELD_NAME.sub("", key.lower())
    return normalized in _SENSITIVE_FIELDS or any(
        normalized.endswith(suffix)
        for suffix in ("apikey", "apitoken", "clientsecret", "secretaccesskey")
    )


def _hidden(value: str) -> str:
    if not value or _PLACEHOLDER.fullmatch(value):
        return value
    return REDACTED


def redact_text(text: str) -> str:
    """Redact recognizable credentials, preserving nonsecret text and shape.

    Known secret values from the user's ``secret_mask`` files become ``$NAME``
    first, so an assignment of a masked value reads as a safe placeholder.
    """
    if not isinstance(text, str) or not text:
        return text
    text = mask_known_secrets(text)
    text = _PRIVATE_KEY.sub(REDACTED, text)
    text = _HEADER.sub(lambda m: m["heading"] or m["prefix"] + REDACTED, text)
    text = _KEY_DECLARATION.sub(lambda m: m["prefix"] + _hidden(m["value"]), text)
    text = _URL_USERINFO.sub(lambda m: m["scheme"] + REDACTED + "@", text)
    text = _URL_CREDENTIAL.sub(lambda m: m["prefix"] + _hidden(m["value"]), text)
    text = _KEYS.sub(REDACTED, text)
    text = _AUTH.sub(lambda m: m["prefix"] + _hidden(m["value"]), text)

    def assignment(match: re.Match) -> str:
        if match["heading"]:
            return match["heading"]
        value = match["value"]
        quote = value[0] if value[:1] in ("'", '"') else ""
        inside = value[1:-1] if quote else value
        return match["prefix"] + quote + _hidden(inside) + quote

    return _ASSIGNMENT.sub(assignment, text)


def redact(value: Any) -> Any:
    """Return a sanitized copy of JSON-compatible data, retaining scalar types.

    Sensitive dictionary fields are interpreted before text matching, so short
    passwords and multiline credentials need no recognizable token prefix.
    Structured IDs/digests receive no entropy/length heuristic.
    """
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, dict):
        cleaned = {}
        for key, item in value.items():
            clean_key = redact_text(key) if isinstance(key, str) else key
            if clean_key in cleaned:
                # Do not silently merge fields if two credential-bearing keys
                # collapse to the marker. Reject before any persistence occurs.
                raise ValueError("Credential redaction would merge object fields")
            cleaned[clean_key] = (
                _redact_field(item) if isinstance(key, str) and _field_sensitive(key)
                else redact(item)
            )
        if "content_digest" in value and "digest_scope" in value:
            for location in ("path", "url"):
                if location in value and cleaned.get(location) != value[location]:
                    # Preserve evidence of the original referent without
                    # claiming that a substituted location has that digest.
                    cleaned.pop(location, None)
                    cleaned[location + "_redacted"] = True
        return cleaned
    if isinstance(value, list):
        return [redact(item) for item in value]
    if isinstance(value, tuple):
        return tuple(redact(item) for item in value)
    return value


def _redact_field(value: Any) -> Any:
    if isinstance(value, str):
        return _hidden(value)
    if isinstance(value, dict):
        cleaned = {}
        for key, item in value.items():
            clean_key = redact_text(key) if isinstance(key, str) else key
            if clean_key in cleaned:
                raise ValueError("Credential redaction would merge object fields")
            cleaned[clean_key] = _redact_field(item)
        return cleaned
    if isinstance(value, list):
        return [_redact_field(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_redact_field(item) for item in value)
    return None if value is None else REDACTED


def redact_serialized(text: str) -> str:
    """Sanitize a stored JSON string structurally; retain unchanged formatting."""
    try:
        original = json.loads(text)
    except (ValueError, TypeError):
        return redact_text(text)
    cleaned = redact(original)
    if cleaned == original:
        return text
    leading = text[:len(text) - len(text.lstrip())]
    trailing = text[len(text.rstrip()):]
    return leading + json.dumps(cleaned, ensure_ascii=False, separators=(",", ":")) + trailing


def safe_error(error: BaseException, limit: int = 200) -> str:
    """Sanitize before truncation; a failed formatter cannot leak raw errors."""
    try:
        return redact_serialized(str(error))[:limit]
    except Exception:
        return "Error details unavailable"


def redacting_print(*values, sep=" ", end="\n", file=None, flush=False) -> None:
    """A complete Kindex print event; joins arguments before credential checks.

    This does not claim to intercept arbitrary writes or fragmented byte streams.
    Already-safe JSON retains its original formatting and serialized shape.
    """
    separator = " " if sep is None else sep
    ending = "\n" if end is None else end
    rendered = separator.join(str(value) for value in values) + ending
    builtins.print(redact_serialized(rendered), end="", file=file, flush=flush)


class RedactingFilter(logging.Filter):
    """Protect Kindex logger messages, interpolation arguments and tracebacks."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            record.msg = redact_serialized(record.getMessage())
            record.args = ()
            if record.exc_info:
                record.exc_text = redact_text("".join(traceback.format_exception(*record.exc_info)))
                record.exc_info = None
            elif record.exc_text:
                record.exc_text = redact_text(record.exc_text)
            if record.stack_info:
                record.stack_info = redact_text(record.stack_info)
            # Structured extras can be rendered by custom formatters too.
            for key, value in tuple(record.__dict__.items()):
                if key not in {"msg", "args", "exc_info", "exc_text", "stack_info"}:
                    record.__dict__[key] = _redact_field(value) if _field_sensitive(key) else redact(value)
        except Exception:
            record.msg, record.args = "Kindex log details unavailable", ()
            record.exc_info, record.exc_text = None, None
            record.stack_info = None
            # A malformed extra must not let a formatter emit its raw value.
            for key in record.__dict__:
                if key not in logging.makeLogRecord({}).__dict__:
                    record.__dict__[key] = REDACTED
        return True


def protect_logger(logger: logging.Logger) -> logging.Logger:
    if not any(isinstance(item, RedactingFilter) for item in logger.filters):
        logger.addFilter(RedactingFilter())
    return logger
