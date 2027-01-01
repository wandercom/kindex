"""Exercise the inclusive grounding floor against the real keyword baseline."""

from contextlib import closing
from random import Random
from unittest.mock import Mock, patch

import pytest

from kindex import extractors
from kindex.config import Config
from kindex.extract_eval import EngineScore, run_eval
from kindex.store import Store


@pytest.mark.parametrize("seed", range(55, 65))
@pytest.mark.parametrize("title", ["paper wing", "barco azul"])
@pytest.mark.parametrize("staged", [False, True], ids=["fresh", "staged"])
def test_paper_floor(tmp_path, monkeypatch, seed, title, staged):
    phrases = ["Valley Crease", "thin sheet", "mesa verde", "left corner",
               "doblez suave", "outer edge", "small triangle"]
    Random(seed).shuffle(phrases)
    content = (
        f"para hacer {title}, place a thin sheet on the mesa verde. "
        "bring the left corner to the outer edge and make a Valley Crease. "
        "con un doblez suave se forma un pequeño bolsillo. press the small triangle "
        "flat and smooth the fold with the tip of your finger."
    )
    config = Config(data_dir=str(tmp_path))
    keyword = extractors.get_extractor("keyword")
    trial = Mock()
    monkeypatch.setattr(extractors, "get_extractor",
                        lambda name, **kwargs: keyword if name == "keyword" else trial)

    def add_document(store):
        store.add_node(title, content=content, node_type="document", audience="private")

    if staged:
        with closing(Store(config)) as store:
            add_document(store)

    with closing(Store(config)) as store:
        if not staged:
            add_document(store)
        absent = ["lunar eclipse", "copper kettle", "frozen lake", "velvet curtain"]
        for grounded, recalled in [(6, True), (7, True), (8, True), (7, False)]:
            titles = ([title] if recalled else []) + phrases[:grounded - int(recalled)]
            titles += absent[:10 - grounded]
            trial.extract.return_value = extractors.ExtractionResult(
                concepts=[{"title": item} for item in titles]
            )
            result = run_eval(store, config, engines=("keyword", "trial"))
            assert result["sample_size"] == 1
            assert result["baseline_grounding"] == 1
            assert result["baseline_recall"] == 0
            score = result["scores"]["trial"]
            assert score["items_proposed"] == 10
            assert score["items_grounded"] == grounded
            assert score["recall"] == int(recalled)
            gate = result["gate"]["trial"]
            assert gate["grounding_delta"] == (grounded - 10) / 10
            assert gate["clears_grounding_floor"] is (grounded >= 7)
            assert gate["beats_title_recall"] is recalled
            assert gate["beats_baseline"] is (grounded >= 7 and recalled)
            assert result["passes_gate"] is gate["beats_baseline"]


@pytest.mark.parametrize(
    "grounded, proposed, accepted",
    [(2102, 3003, False), (2100, 3000, True)],
    ids=["just-below", "exact-floor"],
)
def test_grounding_floor_before_rounding(grounded, proposed, accepted):
    # Across 200 documents, 2102/3003 falls just short of 70% but displays as 0.7.
    baseline = EngineScore("keyword", documents=200, items_grounded=200, items_proposed=200)
    trial = EngineScore("trial", documents=200, documents_recalled=1,
                        items_grounded=grounded, items_proposed=proposed)
    with patch("kindex.extract_eval.build_sample", return_value=[{}] * 200), \
         patch("kindex.extract_eval.score_engine", side_effect=[baseline, trial]):
        result = run_eval(Mock(), Mock(), engines=("keyword", "trial"))

    gate = result["gate"]["trial"]
    assert result["scores"]["trial"]["grounding_precision"] == 0.7
    assert gate["grounding_delta"] == -0.3
    assert gate["beats_title_recall"] is True
    assert gate["clears_grounding_floor"] is accepted
    assert gate["beats_baseline"] is accepted
    assert result["passes_gate"] is accepted
