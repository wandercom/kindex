"""Registry contracts without installed plugins or real prerequisite checks."""

import logging
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from kindex.adapters import registry
from kindex.adapters.sessions import adapter as sessions


def fake_adapter(name, ready=True):
    return SimpleNamespace(
        meta=SimpleNamespace(name=name),
        ingest=Mock(),
        is_available=Mock(return_value=ready),
    )


def entry(name, obj):
    return SimpleNamespace(name=name, load=Mock(return_value=obj))


@pytest.fixture(autouse=True)
def entry_points(monkeypatch):
    lookup = Mock(return_value=[])
    monkeypatch.setattr(registry, "_BUILTIN", {})
    monkeypatch.setattr(registry, "_cache", None)
    monkeypatch.setattr(registry, "entry_points", lookup)
    return lookup


def test_sessions_builtin_takes_precedence(entry_points):
    registry._register_builtins()
    duplicate = entry("sessions", fake_adapter("sessions"))
    entry_points.return_value = [duplicate]

    assert registry.discover()["sessions"] is sessions
    duplicate.load.assert_not_called()


def test_grouped_discovery_loads_direct_and_wrapped_plugins(entry_points):
    direct = fake_adapter("direct")
    wrapped = fake_adapter("wrapped")
    entry_points.return_value = [
        entry("first", direct),
        entry("second", SimpleNamespace(adapter=wrapped)),
    ]

    assert registry.discover() == {"first": direct, "second": wrapped}
    entry_points.assert_called_once_with(group="kindex.adapters")


def test_legacy_discovery_selects_only_adapter_group(entry_points):
    plugin = fake_adapter("sample")
    unrelated = entry("other", fake_adapter("other"))
    entry_points.side_effect = [
        TypeError("unexpected keyword argument 'group'"),
        {"kindex.adapters": [entry("sample", plugin)], "other": [unrelated]},
    ]

    assert registry.discover() == {"sample": plugin}
    assert entry_points.call_args_list == [call(group="kindex.adapters"), call()]
    unrelated.load.assert_not_called()


@pytest.mark.parametrize("missing", ["meta", "ingest"])
def test_incomplete_plugin_warns_and_discovery_continues(entry_points, caplog, missing):
    incomplete = fake_adapter("incomplete")
    delattr(incomplete, missing)
    valid = fake_adapter("valid")
    entry_points.return_value = [entry("incomplete", incomplete), entry("valid", valid)]

    with caplog.at_level(logging.WARNING, logger=registry.__name__):
        assert registry.discover() == {"valid": valid}
    message = "Entry point incomplete does not expose an Adapter"
    assert (registry.__name__, logging.WARNING, message) in caplog.record_tuples


def test_load_failure_warns_and_discovery_continues(entry_points, caplog):
    broken = entry("broken", None)
    broken.load.side_effect = RuntimeError("load failed")
    valid = fake_adapter("valid")
    entry_points.return_value = [broken, entry("valid", valid)]

    with caplog.at_level(logging.WARNING, logger=registry.__name__):
        assert registry.discover() == {"valid": valid}
    message = "Failed to load adapter entry point: broken"
    assert (registry.__name__, logging.WARNING, message) in caplog.record_tuples


def test_lookup_and_availability_follow_prerequisites(entry_points):
    ready = fake_adapter("ready")
    pending = fake_adapter("pending", ready=False)
    entry_points.return_value = [entry("ready", ready), entry("pending", pending)]

    assert registry.get("missing") is None
    assert registry.get("pending") is pending
    assert registry.available() == {"ready": ready}
    pending.is_available.return_value = True
    assert registry.available() == {"ready": ready, "pending": pending}


def test_initial_and_cached_results_are_independent(entry_points):
    plugin = fake_adapter("sample")
    entry_points.return_value = [entry("sample", plugin)]

    initial = registry.discover()
    assert initial == {"sample": plugin}
    initial.clear()
    cached = registry.discover()
    assert cached == {"sample": plugin}
    cached["extra"] = fake_adapter("extra")
    assert registry.discover() == {"sample": plugin}
    entry_points.assert_called_once_with(group="kindex.adapters")


def test_register_and_reset_refresh_discovery(entry_points):
    assert registry.discover() == {}
    plugin = fake_adapter("plugin")
    entry_points.return_value = [entry("plugin", plugin)]
    builtin = fake_adapter("builtin")
    registry.register(builtin)
    assert registry.discover() == {"builtin": builtin, "plugin": plugin}

    entry_points.return_value = []
    registry.reset()
    assert registry.discover() == {"builtin": builtin}
