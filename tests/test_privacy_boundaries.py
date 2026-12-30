"""Offline regression tests for credential boundaries and logging failures."""

import logging
import unittest

from kindex.privacy import RedactingFilter, redact, redact_text, safe_error

KEY = "sk-" + "x" * 20


class TestPrivacyBoundaries(unittest.TestCase):
    def test_sk_body_below_minimum(self):
        short = "sk-" + "x" * 19
        text = f"before {short} after"
        self.assertEqual(redact_text(text), text)

    def test_sk_body_at_minimum(self):
        self.assertEqual(redact_text(f"before {KEY} after"), "before [REDACTED] after")

    def test_unterminated_private_key_consumes_remaining_lines(self):
        text = "before\n-----BEGIN PRIVATE KEY-----\nsynthetic data\nmore data"
        self.assertEqual(redact_text(text), "before\n[REDACTED]")

    def test_cookie_header_masks_every_value(self):
        text = "before\nCookie: session=first; theme=second; flag=third\nafter"
        self.assertEqual(redact_text(text), "before\nCookie: [REDACTED]\nafter")

    def test_colliding_keys_inside_credentials(self):
        credentials = {KEY: "first", "sk-" + "y" * 20: "second"}
        with self.assertRaisesRegex(ValueError, "Credential redaction would merge object fields"):
            redact({"credentials": credentials})

    def test_safe_error_redacts_before_truncating(self):
        error = ValueError(f"failed {KEY} during upload")
        expected = "failed [REDACTED] during"
        self.assertEqual(safe_error(error, limit=len(expected)), expected)


class TestRedactingFilter(unittest.TestCase):
    def test_cached_exception_text(self):
        record = logging.makeLogRecord({"msg": "failed", "exc_text": f"error {KEY} here"})
        self.assertTrue(RedactingFilter().filter(record))
        self.assertEqual(record.exc_text, "error [REDACTED] here")

    def test_stack_info(self):
        record = logging.makeLogRecord({"msg": "failed", "stack_info": f"frame {KEY} here"})
        self.assertTrue(RedactingFilter().filter(record))
        self.assertEqual(record.stack_info, "frame [REDACTED] here")

    def test_malformed_interpolation_suppresses_custom_extras(self):
        record = logging.makeLogRecord({
            "msg": "failed %s at %s",
            "args": (KEY,),
            "detail": f"input {KEY}",
            "password": "synthetic",
        })
        self.assertTrue(RedactingFilter().filter(record))
        self.assertEqual(record.args, ())
        formatter = logging.Formatter("%(message)s | %(detail)s | %(password)s")
        self.assertEqual(
            formatter.format(record),
            "Kindex log details unavailable | [REDACTED] | [REDACTED]",
        )
