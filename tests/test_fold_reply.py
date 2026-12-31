"""Offline completed replies and their effect on extraction scores."""

import json
import random
from io import BytesIO
from unittest.mock import patch

import pytest

from kindex.budget import BudgetLedger
from kindex.config import Config
from kindex.extract_eval import score_engine
from kindex.extractors import ExtractionResult
from kindex.llm import _extract_openai_text


def _reasoning():
    return {
        "type": "reasoning",
        "content": [{"type": "reasoning_text", "text": "none"}],
    }


def _message(*parts):
    return {
        "type": "message",
        "content": [{"type": "output_text", "text": part} for part in parts],
    }


def _check(reply, expected):
    text = _extract_openai_text(reply)
    assert text == expected
    title = expected.strip() or "none"
    sample = [{"id": "a", "title": title, "content": f"Known title is {title}"}]
    with patch("kindex.extractors.get_extractor") as factory:
        factory.return_value.extract.return_value = ExtractionResult(
            concepts=[{"title": text}]
        )
        score = score_engine("fixture", sample)
    assert score.errors == 0
    count = int(bool(expected.strip()))
    assert (score.items_proposed, score.items_grounded, score.documents_recalled) == (
        count, count, count
    )
    return score.to_dict()


@pytest.mark.parametrize(
    "reply, expected",
    [
        ({"output": [_reasoning()]}, ""),
        ({"output": [_message("none")]}, "none"),
        ({"output": [{"type": "message", "content": [{"type": "output_text"}]}]}, ""),
        ({"output": [_message("")]}, ""),
        ({"output": [_message("  ")]}, "  "),
        ({"output": [_message("「", "Seed storage", "」", "!")]}, "「Seed storage」!"),
        ({"output": [{"content": [{"text": "ordinary"}]}]}, "ordinary"),
        ({"output": [{"content": [{"type": "text", "text": "ok"}]}]}, "ok"),
        ({"output_text": "none"}, "none"),
        ({"choices": [{"message": {"content": "none"}}]}, "none"),
        ({"output": [{"type": "message", "content": _reasoning()["content"]}]}, ""),
        ({"output": [{"type": "reasoning", "content": [{"text": "none"}]}]}, ""),
    ],
)
def test_completed_controls(reply, expected):
    _check(reply, expected)


def test_score_split_reply(tmp_path, monkeypatch):
    config = Config(data_dir=str(tmp_path))
    config.llm.enabled = True
    config.llm.provider = "openai"
    config.llm.model = "fixture-model"
    config.llm.api_key_env = "FIXTURE_REPLY_KEY"
    monkeypatch.setenv(config.llm.api_key_env, "fixture-only")
    ledger = BudgetLedger(config.ledger_path, config.budget)
    sample = [{"id": "a", "title": "Seed storage", "content": "Seed storage needs dry air."}]
    # A newline between parts would invalidate the JSON string.
    reply = {"output": [_reasoning(), _message('{"concepts":[{"title":"Seed', ' storage"}]}')]}
    with patch("urllib.request.urlopen", return_value=BytesIO(json.dumps(reply).encode())) as http:
        score = score_engine("llm", sample, config=config, ledger=ledger)

    http.assert_called_once()
    assert score.errors == 0
    assert (score.items_proposed, score.items_grounded, score.documents_recalled) == (1, 1, 1)
    assert score.per_doc_best == [1.0]


@pytest.mark.parametrize("seed", [*range(10), 19])  # Seed 19 reads the initial empty reply.
def test_fold_reply(seed, tmp_path):
    rng = random.Random(seed)
    path = tmp_path / "reply.json"
    reply = {"output": []}
    expected = ""
    path.write_text(json.dumps(reply), encoding="utf-8")
    for step in range(50):
        action = rng.choice(("reason", "append", "split", "clear", "reopen", "read"))
        if action == "reason":
            reply["output"].append(_reasoning())
        elif action == "append":
            part = rng.choice(("none", "", "Title", ".", " (detail)", "\n"))
            reply["output"].append(_message(part))
            expected += part
        elif action == "split":
            reply["output"].append(_message("[", "Seed", " storage", "]", "?"))
            expected += "[Seed storage]?"
        elif action == "clear":
            reply = {"output": []}
            expected = ""
        elif action == "reopen" and step:
            reply = json.loads(path.read_text(encoding="utf-8"))
        elif action == "read":
            saved = json.loads(path.read_text(encoding="utf-8"))
            assert saved == reply
            assert _check(saved, expected) == _check(reply, expected)
            continue

        path.write_text(json.dumps(reply), encoding="utf-8")
        first = _check(reply, expected)
        assert _check(reply, expected) == first
        assert _check(json.loads(path.read_text(encoding="utf-8")), expected) == first
