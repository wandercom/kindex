"""Conversation overrides are scoped by client and conversation ID."""

import random

import pytest

from kindex.agent_settings import agent_settings_summary, resolve_agent_instance_key
from kindex.config import AgentInstanceConfig, AgentOverrideConfig, Config


def conversation_key(client, conversation_id="mist"):
    payload = {"conversation_id": conversation_id, "title": "Halo"}
    return resolve_agent_instance_key(client, hook_payload=payload)


def summary(config, client, conversation_id="mist"):
    key = conversation_key(client, conversation_id)
    return agent_settings_summary(config, client=client, instance_key=key)


@pytest.mark.parametrize("order", [("ridge", "bay"), ("bay", "ridge")])
def test_conflicting_declaration_hides_only_the_inactive_override(tmp_path, order):
    config = Config(data_dir=str(tmp_path))
    for client in order:
        config.agents.instances[conversation_key(client)] = AgentInstanceConfig(
            client=client, hooks={"prime_tokens": 960 if client == "bay" else 840}
        )

    ridge = summary(config, "ridge")
    assert ridge["hook_values"]["prime_tokens"] == 840
    bay = summary(config, "bay")
    assert bay["instance_overrides"] == {"hooks.prime_tokens": 960}
    assert bay["hook_values"]["prime_tokens"] == 960

    config.agents.instances["bay:mist"].client = "ridge"
    bay = summary(config, "bay")
    assert bay["hook_values"]["prime_tokens"] == 750
    assert bay["instance_overrides"] == {}
    assert summary(config, "ridge") == ridge


@pytest.mark.parametrize("order", [("mist", "fog"), ("fog", "mist")])
def test_same_client_conversations_are_isolated(tmp_path, order):
    config = Config(data_dir=str(tmp_path))
    for conversation_id in order:
        config.agents.instances[conversation_key("bay", conversation_id)] = AgentInstanceConfig(
            client="bay", hooks={"prime_tokens": 960 if conversation_id == "mist" else 880}
        )

    fog = summary(config, "bay", "fog")
    assert fog["instance_overrides"] == {"hooks.prime_tokens": 880}
    assert fog["hook_values"]["prime_tokens"] == 880
    assert summary(config, "bay", "mist")["hook_values"]["prime_tokens"] == 960

    config.agents.instances["bay:mist"].client = "ridge"
    mist = summary(config, "bay", "mist")
    assert mist["instance_overrides"] == {}
    assert mist["hook_values"]["prime_tokens"] == 750
    assert summary(config, "bay", "fog") == fog


@pytest.mark.parametrize("seed", range(10))
def test_isolated_conversation_edits(tmp_path, seed):
    rng = random.Random(seed)
    config = Config(data_dir=str(tmp_path))
    clients = ("ridge", "bay")
    for client in clients:
        config.agents.clients[client] = AgentOverrideConfig(hooks={"prime_tokens": 800})

    conversations = [(client, name) for client in clients for name in ("mist", "fog")]
    for _ in range(50):
        client, other = rng.sample(clients, 2)
        conversation_id = rng.choice(("mist", "fog"))
        before = {
            pair: summary(config, *pair)
            for pair in conversations if pair != (client, conversation_id)
        }
        tokens = rng.randint(900, 1200)
        declaration = rng.choice([None, client, client.upper(), other])
        fields = {} if declaration is None else {"client": declaration}
        config.agents.instances[conversation_key(client, conversation_id)] = AgentInstanceConfig(
            hooks={"prime_tokens": tokens}, **fields
        )

        current = summary(config, client, conversation_id)
        active = declaration != other
        assert current["instance_overrides"] == ({"hooks.prime_tokens": tokens} if active else {})
        assert current["hook_values"]["prime_tokens"] == (tokens if active else 800)
        for pair, previous in before.items():
            assert summary(config, *pair) == previous
