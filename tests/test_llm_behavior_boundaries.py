"""Offline regression tests for graph calls and provider response handling."""

import json
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from kindex import llm
from kindex.config import Config


MODEL = "test-model"


@pytest.fixture
def priced_model(monkeypatch):
    monkeypatch.setitem(llm.PRICING, MODEL, {
        "input": 2e-6, "output": 5e-6, "cache_read": 0.5e-6, "cache_write": 3e-6,
    })
    return MODEL


@pytest.fixture
def graph_call(monkeypatch, tmp_path, priced_model):
    config = Config(data_dir=str(tmp_path))
    config.llm.model = priced_model
    ledger = Mock(spec=llm.BudgetLedger)
    factory = Mock()
    monkeypatch.setattr(llm, "_get_client", factory)
    return config, ledger, factory


@pytest.mark.parametrize("operation", [llm.classify_for_graph, llm.smart_search])
def test_exhausted_budget_prevents_client_creation(operation, graph_call):
    config, ledger, factory = graph_call
    ledger.can_spend.return_value = False

    assert operation("soil", ["garden"], config, ledger) is None

    factory.assert_not_called()
    factory.return_value.messages.create.assert_not_called()
    ledger.record.assert_not_called()


@pytest.mark.parametrize(("operation", "purpose", "reply", "expected"), [
    (llm.classify_for_graph, "classify",
     "Result:\n```yaml\nrelated_topics: [garden]\nis_skill: false\n```",
     {"related_topics": ["garden"], "is_skill": False}),
    (llm.classify_for_graph, "classify", "```yaml\nrelated_topics: [\n```", None),
    (llm.smart_search, "search", "soil, unknown, garden", ["soil", "garden"]),
])
def test_completed_call_records_usage_even_if_parsing_fails(
    graph_call, operation, purpose, reply, expected,
):
    config, ledger, factory = graph_call
    ledger.can_spend.return_value = True
    create = factory.return_value.messages.create
    create.return_value = SimpleNamespace(
        content=[SimpleNamespace(type="text", text=reply)],
        usage=SimpleNamespace(input_tokens=100, output_tokens=20),
    )

    assert operation("compost", ["garden", "soil"], config, ledger) == expected

    create.assert_called_once()
    ledger.record.assert_called_once_with(
        100 * 2e-6 + 20 * 5e-6, model=MODEL, purpose=purpose, tokens_in=100, tokens_out=20,
    )


@pytest.fixture
def raw_usage():
    return {
        "input_tokens": 100,
        "input_tokens_details": {"cached_tokens": 40},
        "output_tokens": 20,
    }


def test_adapter_separates_cached_input(monkeypatch, priced_model, raw_usage):
    body = json.dumps({"output_text": "ok", "usage": raw_usage}).encode()
    monkeypatch.setattr(llm.urllib.request, "urlopen", Mock(return_value=BytesIO(body)))
    adapter = llm._OpenAIResponsesMessages(api_key="fake")
    response = adapter.create(
        model=priced_model, max_tokens=32, messages=[{"role": "user", "content": "soil"}],
    )

    usage = response.usage
    assert usage.input_tokens == 60
    assert usage.cache_read_input_tokens == 40
    assert usage.cache_creation_input_tokens == 0
    assert usage.output_tokens == 20
    assert llm.calculate_cost(priced_model, usage)["amount"] == 0.00024


def test_raw_usage_charges_cached_tokens_only_at_cache_rate(priced_model, raw_usage):
    # In millionths, 60 fresh * 2 + 40 cached * 0.5 + 20 output * 5.
    assert llm.calculate_cost(priced_model, raw_usage) == {
        "amount": 0.00024,
        "tokens_in": 100,
        "tokens_out": 20,
        "cache_creation_tokens": 0,
        "cache_read_tokens": 40,
    }


def test_stream_requires_completion_even_after_valid_text():
    stream = BytesIO(b'data: {"type":"response.output_text.delta","delta":"Soil."}\n\n')
    chunks = []
    with pytest.raises(RuntimeError, match="ended without a response"):
        llm._read_stream(stream, chunks.append)
    assert "".join(chunks) == "Soil."


def test_reply_excludes_non_text_blocks_even_when_they_have_text():
    response = SimpleNamespace(content=[
        SimpleNamespace(type="thinking", text="discard"),
        {"type": "text", "text": "Garden"},
        {"type": "tool_use", "text": "discard"},
        SimpleNamespace(text=" soil"),
    ])
    assert llm.response_text(response) == "Garden soil"
