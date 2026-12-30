"""Offline contracts for extractor results and the review queue."""

from unittest.mock import Mock, patch, sentinel

import pytest

from kindex.extractors import KEYWORD, LLM, ExtractionResult, get_extractor, stage_candidates


@pytest.mark.parametrize(
    "config, ledger",
    [
        pytest.param(None, sentinel.ledger, id="missing-config"),
        pytest.param(sentinel.config, None, id="missing-ledger"),
    ],
)
def test_llm_requires_both_prerequisites(config, ledger):
    with pytest.raises(ValueError):
        get_extractor(LLM, config=config, ledger=ledger)


def test_unavailable_llm_returns_keyword_result():
    extractor = get_extractor(LLM, config=sentinel.config, ledger=sentinel.ledger)
    text = "Rain gauges measure rainfall."
    titles = ["Rainfall"]
    concepts = [{"title": "Rain gauges", "content": text}]
    with (
        patch("kindex.extract.llm_extract", return_value=None) as llm,
        patch("kindex.extract.keyword_extract", return_value={"concepts": concepts}) as keyword,
    ):
        result = extractor.extract(text, titles)

    llm.assert_called_once_with(text, titles, sentinel.config, sentinel.ledger)
    keyword.assert_called_once_with(text, existing_titles=titles)
    assert result == ExtractionResult(
        engine=KEYWORD,
        concepts=[{"title": "Rain gauges", "content": text}],
    )


def test_questions_survive_legacy_round_trip_and_count_as_items():
    expected_questions = [
        {"question": "Where should gauges go?", "context": "Uneven terrain"},
        {"question": "Who records the readings?"},
    ]
    result = ExtractionResult(
        concepts=[{"title": "Rain gauges"}],
        decisions=[{"title": "Record daily totals"}],
        questions=[question.copy() for question in expected_questions],
    )
    legacy = result.to_legacy()
    assert legacy["questions"] == expected_questions
    restored = ExtractionResult.from_legacy(legacy, engine=result.engine)
    assert restored.questions == expected_questions
    assert restored == result
    assert restored.item_count == 4


def test_staging_preserves_decision_metadata_and_distinguishes_content():
    store = Mock(spec=["add_capture_candidate"])
    result = ExtractionResult(decisions=[
        {"title": "Sampling", "content": "Daily", "domains": ["weather", "fieldwork"]},
        {"title": "Sampling", "content": "Hourly", "domains": ["monitoring"]},
    ])

    stage_candidates(store, result, ttl_days=7)

    first, second = store.add_capture_candidate.call_args_list
    assert first.kwargs["content"] == "Daily"
    assert first.kwargs["domains"] == ["weather", "fieldwork"]
    assert second.kwargs["content"] == "Hourly"
    assert second.kwargs["domains"] == ["monitoring"]
    for call in (first, second):
        assert call.kwargs["title"] == "Sampling"
        assert call.kwargs["node_type"] == "decision"
        assert call.kwargs["ttl_days"] == 7
    assert first.kwargs["source_digest"] != second.kwargs["source_digest"]


def test_decision_digest_follows_content_across_batch_positions():
    def digests(*contents):
        store = Mock(spec=["add_capture_candidate"])
        result = ExtractionResult(decisions=[
            {"title": "Sampling", "content": content, "domains": ["weather", "fieldwork"]}
            for content in contents
        ])
        stage_candidates(store, result, ttl_days=7)
        return [call.kwargs["source_digest"] for call in store.add_capture_candidate.call_args_list]

    daily, hourly = digests("Daily", "Hourly")
    assert daily != hourly
    assert digests("Hourly", "Daily") == [hourly, daily]
    assert digests("Daily") == [daily]
    assert digests("Hourly") == [hourly]


def test_staging_continues_after_middle_candidate_is_rejected():
    store = Mock(spec=["add_capture_candidate"])
    store.add_capture_candidate.side_effect = ["first", ValueError("duplicate"), "last"]
    result = ExtractionResult(
        concepts=[{"title": "Rain gauges"}],
        decisions=[{"title": "Record daily totals"}],
        questions=[{"question": "Where should gauges go?"}],
    )

    assert stage_candidates(store, result) == ["first", "last"]
    assert [call.kwargs["title"] for call in store.add_capture_candidate.call_args_list] == [
        "Rain gauges", "Record daily totals", "Where should gauges go?",
    ]
