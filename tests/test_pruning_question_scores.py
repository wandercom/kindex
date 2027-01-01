"""A blank optional title must leave the question available for scoring."""

import json
from contextlib import closing
from random import Random
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from kindex import extract, extractors
from kindex.config import Config
from kindex.extract_eval import run_eval, score_engine
from kindex.extractors import ExtractionResult, KeywordExtractor
from kindex.store import Store


@pytest.fixture
def trial(monkeypatch):
    candidate = Mock()
    engines = {"keyword": KeywordExtractor(), "trial": candidate}
    monkeypatch.setattr(extractors, "get_extractor", lambda name, **kwargs: engines[name])
    return candidate


@pytest.mark.parametrize(
    "concepts, question, proposed, accepted",
    [
        pytest.param([{"title": "buds"}], "none", 2, False, id="unsupported-question"),
        pytest.param([], "buds", 1, True, id="sole-correct-question"),
    ],
)
def test_blank_title_preserves_gate(tmp_path, trial, concepts, question, proposed, accepted):
    config = Config(data_dir=str(tmp_path))
    with closing(Store(config)) as store:
        store.add_node("buds", '"wire", buds nonetheless.'.ljust(200, "."), node_id="tip")

        def evaluate(title):
            trial.extract.return_value = ExtractionResult(
                concepts=concepts, questions=[{"title": title, "question": question}]
            )
            return run_eval(store, config, engines=("keyword", "trial"))

        control = evaluate("")
        report = evaluate(" ")

    assert report["sample_size"] == 1
    assert report["baseline_grounding"] == 1
    assert report["baseline_recall"] == 0
    score = report["scores"]["trial"]
    assert score["errors"] == 0
    assert score["items_proposed"] == proposed
    assert score["items_grounded"] == 1
    assert score["grounding_precision"] == 1 / proposed
    assert score["recall"] == 1
    assert report["gate"]["trial"]["beats_title_recall"] is True
    assert report["gate"]["trial"]["clears_grounding_floor"] is accepted
    assert report["passes_gate"] is accepted
    assert report == control


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4, 15, 36, 47, 62, 153])
def test_wrapped_question_scores(tmp_path, monkeypatch, seed):
    rng = Random(seed)
    blank = rng.choice([" ", "\t", "\r\n", "\u00a0", " \u2003\t"])
    questions = [
        {"title": " buds ", "question": "bud"},
        {"title": blank, "question": "none"},
        {"title": None, "question": "wire\nloops"},
        {"question": "bud"},
        {},
        {"question": None},
        {"title": blank, "question": "\n"},
    ]
    rng.shuffle(questions)
    reply = json.dumps({"questions": questions})
    cut = rng.randrange(1, len(reply))
    client = Mock()
    client.messages.create.return_value = SimpleNamespace(
        content=[{"text": "```json\n" + reply[:cut]}, {"text": reply[cut:] + "\n```"}],
        usage=SimpleNamespace(input_tokens=10, output_tokens=20),
    )
    monkeypatch.setattr(extract, "_get_client", lambda config: client)
    config = Config(data_dir=str(tmp_path))
    sample = [{"id": "tip", "title": "buds", "content": "Wire\nloops, “buds” nonetheless."}]
    score = score_engine("llm", sample, config=config, ledger=Mock())

    # Only the preferred title and wrapped phrase occur as complete words.
    assert score.errors == 0
    assert (score.items_proposed, score.items_grounded) == (4, 2)
    assert score.per_doc_best == [1.0]


def test_missing_text_and_literal_none_across_interruption(trial):
    sample = [
        {"id": key, "title": "none", "content": "“none”."}
        for key in ("empty", "interrupted", "literal")
    ]
    empty = ExtractionResult(questions=[{}, {"title": None, "question": None}, {"title": " "}])
    literal = ExtractionResult(questions=[{"title": "\t", "question": "none"}])
    for _ in range(2):
        trial.extract.side_effect = [empty, InterruptedError(), literal]
        score = score_engine("trial", sample)
        assert score.errors == 1
        assert (score.items_proposed, score.items_grounded) == (1, 1)
        assert score.per_doc_best == [0.0, 0.0, 1.0]
        assert score.recall == 1 / 3
