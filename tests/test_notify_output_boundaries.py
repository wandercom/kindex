"""Offline regression tests for notification output and idle suppression."""

import os
from unittest.mock import patch

import pytest

from kindex import notify
from kindex.config import Config


@pytest.fixture
def config(tmp_path):
    return Config(data_dir=str(tmp_path))


def test_short_writes_complete_utf8_line(config, tmp_path):
    destination = tmp_path / "notice"
    config.reminders.output_destination = str(destination)
    expected = "Reminder due: Café ☕\n".encode("utf-8")
    write = os.write
    total = 0

    def short_write(fd, data):
        nonlocal total
        assert data == expected[total:]
        written = write(fd, data[:2])
        total += written
        return written

    with patch.object(notify.os, "write", side_effect=short_write):
        result = notify.OutputChannel().send({"title": "Café ☕"}, config)

    assert result.success
    assert destination.read_bytes() == expected


def test_zero_write_stops_without_fallback(config, tmp_path):
    config.reminders.output_destination = str(tmp_path / "notice")
    # A second call exhausts the sequence immediately, even if the loop regresses.
    with patch.object(notify.os, "write", side_effect=[0]) as write, patch.object(
        notify.TerminalChannel, "send"
    ) as fallback:
        results = notify.dispatch({"title": "Check inventory"}, config, ["output", "terminal"])

    write.assert_called_once()
    fallback.assert_not_called()
    assert [(result.channel, result.success) for result in results] == [("output", False)]


@pytest.mark.parametrize("destination", [
    "https://example.invalid/notice#section",
    "https://example.invalid:bad/notice",
    "https://example.invalid:65536/notice",
    "fd:2147483648",
])
def test_invalid_destination(destination):
    with pytest.raises(ValueError):
        notify.validate_destination(destination)


def test_maximum_descriptor():
    assert notify.validate_destination("fd:2147483647") == "fd:2147483647"


@pytest.mark.parametrize("code, stdout, accepted", [
    (1, "200\n", False),
    (0, "invalid\n", False),
    (0, "199\n", False),
    (0, "200\n", True),
    (0, "299\n", True),
    (0, "300\n", False),
])
def test_http_delivery_requires_successful_helper_and_2xx(config, code, stdout, accepted):
    config.reminders.output_destination = "https://example.invalid/notice"
    with patch("kindex.actions._run_process", return_value=(code, stdout, "")) as helper:
        result = notify.OutputChannel().send({"title": "Check inventory"}, config)

    helper.assert_called_once()
    assert result.success is accepted


@pytest.mark.parametrize("seconds, suppressed", [(60.0, False), (60.1, True)])
def test_idle_suppression_threshold(config, seconds, suppressed):
    config.reminders.idle_suppress_after = 60
    with patch.object(notify, "get_idle_seconds", return_value=seconds):
        assert notify.is_user_idle(config) is suppressed
