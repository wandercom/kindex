"""Offline regression tests for extraction and session summaries."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from kindex import extract
from kindex.config import Config
from kindex.llm import estimate_cost


@pytest.fixture
def config(tmp_path):
    return Config(data_dir=str(tmp_path))


@pytest.fixture
def get_client(monkeypatch):
    factory = Mock()
    monkeypatch.setattr(extract, "_get_client", factory)
    return factory


def test_exhausted_summary_budget_prevents_client_use(config, get_client):
    ledger = Mock()
    ledger.can_spend.return_value = False

    assert extract.llm_summarize_session("Review notes", config, ledger) is None
    get_client.assert_not_called()
    ledger.record.assert_not_called()


def test_summary_redacts_request_and_strips_and_redacts_reply(config, get_client):
    ledger = Mock()
    ledger.can_spend.return_value = True
    create = get_client.return_value.messages.create
    create.return_value = SimpleNamespace(
        content=[{"type": "text", "text": "  Updated password=synthetic-reply  \n"}],
        usage=SimpleNamespace(input_tokens=80, output_tokens=8),
    )

    summary = extract.llm_summarize_session("Check password=synthetic-input", config, ledger)

    create.assert_called_once()
    prompt = create.call_args.kwargs["messages"][0]["content"]
    assert "Check password=[REDACTED]" in prompt
    assert "synthetic-input" not in repr(create.call_args)
    assert summary == "Updated password=[REDACTED]"


class ProviderTimeoutError(Exception):
    """A provider timeout independent of the built-in TimeoutError."""


@pytest.mark.parametrize("error", [TimeoutError, ProviderTimeoutError])
def test_extraction_timeout_records_input_cost_and_completion_estimate(config, get_client, error):
    ledger = Mock()
    ledger.can_spend.return_value = True
    create = get_client.return_value.messages.create
    create.side_effect = error()

    assert extract.llm_extract("Review notes", [], config, ledger) is None

    create.assert_called_once()
    request = create.call_args.kwargs
    tokens_in = len(request["messages"][0]["content"]) // 4
    model = config.llm.model
    input_cost = estimate_cost(model, tokens_in, 0)
    estimate = estimate_cost(model, tokens_in, request["max_tokens"])
    assert 0 < input_cost < estimate
    ledger.record.assert_called_once_with(
        input_cost,
        model=model,
        purpose="extract",
        estimate=estimate,
    )


def test_unquoted_capitalized_phrase():
    result = extract.keyword_extract("Amber Orchard")
    assert "Amber Orchard" in [c["title"] for c in result["concepts"]]


def test_final_question_without_trailing_newline():
    result = extract.keyword_extract("Notes.\nWhen will the trees bloom?")
    assert [q["question"] for q in result["questions"]] == ["When will the trees bloom?"]


def test_first_five_questions_in_order():
    questions = [f"Where is plot {i}?" for i in (4, 2, 6, 1, 5, 3)]
    result = extract.keyword_extract("\n".join(questions) + "\n")
    assert [q["question"] for q in result["questions"]] == questions[:5]


def test_distinct_paragraphs_produce_a_bridge():
    result = extract.keyword_extract("Amber Orchard.\n\nSilver Meadow.")
    bridges = result["bridge_opportunities"]
    assert ("Amber Orchard", "Silver Meadow") in [
        (b["concept_a"], b["concept_b"]) for b in bridges
    ]


@pytest.mark.parametrize("separator", [" ", "\n"], ids=["same-line", "single-newline"])
def test_one_paragraph_produces_no_bridge(separator):
    result = extract.keyword_extract(f"Amber Orchard.{separator}Silver Meadow.")
    assert {"Amber Orchard", "Silver Meadow"} <= {c["title"] for c in result["concepts"]}
    assert result["bridge_opportunities"] == []


@pytest.mark.parametrize(
    "existing_titles",
    [["Cedar Grove", "Hidden Lake"], ["Hidden Lake", "Cedar Grove"]],
    ids=["mentioned-first", "mentioned-last"],
)
def test_keyword_fallback_links_only_mentioned_existing_titles(config, get_client, existing_titles):
    ledger = Mock()
    ledger.can_spend.return_value = False

    result = extract.extract(
        "Amber Orchard borders cedar grove.",
        existing_titles,
        config,
        ledger,
    )

    get_client.assert_not_called()
    assert "Amber Orchard" in [c["title"] for c in result["concepts"]]
    assert {(b["concept_a"], b["concept_b"]) for b in result["bridge_opportunities"]} == {
        ("Amber Orchard", "Cedar Grove")
    }
