"""Boundary cases for agent identity, override selection, and config paths."""

import pytest

from kindex.agent_settings import (
    agent_config_write_key,
    agent_setting_value,
    agent_settings_summary,
    apply_agent_overrides,
    flatten_agent_override,
    resolve_agent_instance_key,
)
from kindex.config import Config


@pytest.mark.parametrize("explicit", ["  thread-1\t", "alpha:thread-1"])
def test_explicit_instance_has_one_canonical_prefix(explicit):
    assert resolve_agent_instance_key("Alpha", explicit=explicit) == "alpha:thread-1"


def test_hook_conversation_id_takes_priority_over_session_id():
    payload = {"conversation_id": "thread-1", "session_id": "session-2"}
    assert resolve_agent_instance_key("Alpha", hook_payload=payload) == "alpha:thread-1"


def test_flatten_keeps_only_supported_settings():
    override = {
        "attention": {"enabled": False, "unknown": 42},
        "hooks": {"prime_tokens": 900, "extra": True},
    }
    assert flatten_agent_override(override) == {
        "attention.enabled": False,
        "hooks.prime_tokens": 900,
    }


def test_instance_declared_for_another_client_preserves_client_settings(tmp_path):
    config = Config(
        data_dir=str(tmp_path),
        agents={
            "clients": {
                "alpha": {
                    "attention": {"tick_interval": 7},
                    "hooks": {"prime_tokens": 900},
                },
            },
            "instances": {
                "alpha:thread-1": {
                    "client": "beta",
                    "attention": {"tick_interval": 2},
                    "hooks": {"prime_tokens": 1200},
                },
            },
        },
    )

    effective = apply_agent_overrides(config, client="alpha", instance_key="alpha:thread-1")
    assert effective.attention.tick_interval == 7
    assert agent_setting_value(
        config, client="alpha", instance_key="alpha:thread-1", key="hooks.prime_tokens"
    ) == 900


def test_summary_defaults_to_750_prime_tokens(tmp_path):
    summary = agent_settings_summary(Config(data_dir=str(tmp_path)), client="alpha")
    assert summary["hook_values"]["prime_tokens"] == 750


@pytest.mark.parametrize(
    "scope, client, instance_key",
    [
        ("client", "", ""),
        ("client", " \t", ""),
        ("client", "plain", ""),
        ("client", "alpha.beta", ""),
        ("instance", "alpha", ""),
        ("instance", "alpha", "alpha:thread.1"),
    ],
)
def test_write_path_rejects_invalid_identifiers(scope, client, instance_key):
    with pytest.raises(ValueError):
        agent_config_write_key(
            scope=scope, client=client, instance_key=instance_key, setting_key="hooks.prime_tokens"
        )


@pytest.mark.parametrize(
    "scope, instance_key, expected",
    [
        ("client", "", "agents.clients.alpha.hooks.prime_tokens"),
        ("instance", "alpha:thread-1", "agents.instances.alpha:thread-1.hooks.prime_tokens"),
    ],
)
def test_write_path_for_valid_identifiers(scope, instance_key, expected):
    assert agent_config_write_key(
        scope=scope, client="Alpha", instance_key=instance_key, setting_key="hooks.prime_tokens"
    ) == expected
