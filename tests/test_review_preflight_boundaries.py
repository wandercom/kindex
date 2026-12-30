"""Socket-free checks for local review validation and shared allowances."""

from unittest.mock import Mock

import pytest

from kindex import ollama_review, subscription_review
from kindex.config import Config


@pytest.fixture
def config(tmp_path, monkeypatch):
    config = Config(data_dir=str(tmp_path))
    config.sim.ollama_url = "http://127.0.0.1:11434"
    config.sim.ollama_model = "local-review"
    config.sim.max_output_tokens = 1

    def unexpected_call(*args, **kwargs):
        pytest.fail("Unexpected accounting or HTTP call")

    monkeypatch.setattr(subscription_review, "allowance_status", unexpected_call)
    monkeypatch.setattr(subscription_review, "reserve_attempt", unexpected_call)
    monkeypatch.setattr(ollama_review, "_request", unexpected_call)
    return config


@pytest.mark.parametrize("url", [
    "https://127.0.0.1",
    "http://user@127.0.0.1",
    "http://user:pass@127.0.0.1",
    "http://127.0.0.1/api",
    "http://127.0.0.1/?key=value",
    "http://127.0.0.1/#section",
    " http://127.0.0.1",
    "http://127.0.0.1 ",
    "http://127.0.0.1:0",
])
def test_invalid_endpoint(config, url):
    config.sim.ollama_url = url
    assert ollama_review.preflight(config, "thread") == ("unavailable", "ollama_endpoint_invalid")
    assert ollama_review.run_review(config, "thread", "Review this") == {
        "status": "ollama_endpoint_invalid"
    }


def test_zero_output_limit(config):
    config.sim.max_output_tokens = 0
    assert ollama_review.preflight(config, "thread") == ("unavailable", "ollama_output_limit_invalid")
    assert ollama_review.run_review(config, "thread", "Review this") == {
        "status": "ollama_output_limit_invalid"
    }


@pytest.mark.parametrize("conversation, day, expected", [
    (0, 1, ("budget_exhausted", "review_budget_exhausted")),
    (1, 0, ("budget_exhausted", "review_budget_exhausted")),
    (1, 1, None),
])
def test_preflight_allowances(config, monkeypatch, conversation, day, expected):
    status = Mock(return_value={
        "conversation": {"remaining": conversation},
        "day": {"remaining": day},
    })
    monkeypatch.setattr(subscription_review, "allowance_status", status)

    assert ollama_review.preflight(config, "thread") == expected
    status.assert_called_once_with(config, "thread")


def test_one_output_token_reaches_reservation(config, monkeypatch):
    reserve = Mock(return_value={"status": "review_budget_exhausted"})
    monkeypatch.setattr(subscription_review, "reserve_attempt", reserve)

    assert ollama_review.run_review(config, "thread", "Review this") == {
        "status": "review_budget_exhausted"
    }
    reserve.assert_called_once()
