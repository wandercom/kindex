"""Offline checks for the final document in Responses API streams."""

import json
import random
from io import BytesIO

import pytest

from kindex import llm


@pytest.mark.parametrize(
    "fields",
    [{}, {"response": None}, {"response": False}, {"response": []}],
    ids=["omitted", "null", "false", "empty-array"],
)
def test_completion_requires_response_document(fields):
    event = {"type": "response.completed", **fields}
    stream = BytesIO(f"data: {json.dumps(event)}\n\n".encode())
    chunks = []
    with pytest.raises(RuntimeError, match="ended without a response"):
        llm._read_stream(stream, chunks.append)
    assert chunks == []


def _run_actions(actions):
    chunks = [[], []]
    results = []
    for group, case in actions:
        title = f'**"Shared title"**\nGroup {group}'
        delta = {"type": "response.output_text.delta", "delta": title}
        events = [delta]
        document = {}
        if case != "interrupted":
            completion = {"type": "response.completed"}
            if case == "null":
                completion["response"] = None
            elif case != "missing":
                if case != "omitted-text":
                    document["output_text"] = {"empty": "", "literal": "none", "title": title}[case]
                completion["response"] = document
            events.append(completion)

        stream = BytesIO(b"".join(f"data: {json.dumps(e)}\n\n".encode() for e in events))
        before = ["".join(parts) for parts in chunks]
        callback = chunks[group].append
        if case in ("interrupted", "missing", "null"):
            with pytest.raises(RuntimeError, match="ended without a response"):
                llm._read_stream(stream, callback)
            results.append(None)
        else:
            final = llm._read_stream(stream, callback)
            assert final == document
            assert llm._extract_openai_text(final) == document.get("output_text", "")
            results.append(final)
        assert "".join(chunks[group]) == before[group] + title
        assert "".join(chunks[1 - group]) == before[1 - group]
    return results, chunks


@pytest.mark.parametrize("seed", range(10))
def test_streams_with_shared_title_are_isolated_and_repeatable(seed):
    cases = ("interrupted", "missing", "null", "empty", "omitted-text", "literal", "title")
    pairs = [(group, case) for group in range(2) for case in cases]
    rng = random.Random(seed)
    actions = pairs + rng.choices(pairs, k=50 - len(pairs))
    rng.shuffle(actions)
    assert _run_actions(actions) == _run_actions(actions)
