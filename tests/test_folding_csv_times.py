"""A UTF-8 signature must not become part of a folding card's first column."""

import csv
import runpy
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from random import Random

import pytest

from kindex.adapters.base import IngestResult
from kindex.adaptive_sim import generation_time
from kindex.config import Config
from kindex.store import Store


MIDNIGHT = datetime(2040, 3, 1, tzinfo=timezone.utc)
BEFORE_MIDNIGHT = MIDNIGHT - timedelta(seconds=1)
FAN = {"title": "Fan fold", "at": "2040-02-29T23:59:59Z"}
BOX = {"title": "Box fold", "at": "2040-03-01T00:00:00Z"}


def check_cards(store, expected):
    nodes = store.all_nodes()
    assert sorted(n["title"] for n in nodes) == sorted(card["title"] for card, _ in expected)
    by_title = {n["title"]: n["extra"] for n in nodes}
    for card, instant in expected:
        extra = by_title[card["title"]]
        timing = generation_time(extra, clock=MIDNIGHT.timestamp(), ttl=60)
        assert timing == (instant.timestamp(), instant.timestamp() + 60)
        assert extra == {"at": card["at"]}


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize(
    "fields", [("title", "at"), ("at", "title")], ids=["title-first", "at-first"]
)
@pytest.mark.parametrize("marked", [False, True], ids=["plain", "bom"])
def test_folding_csv_times(tmp_path, seed, fields, marked):
    template = Path(__file__).resolve().parents[1] / "examples" / "adapter-template"
    adapter = runpy.run_path(str(template / "kindex_adapter_csv.py"))["adapter"]

    def write_csv(name, cards):
        path = tmp_path / name
        with path.open("w", encoding="utf-8", newline="") as stream:
            if marked:
                stream.write("\ufeff")
            writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(cards)
        return str(path)

    fan = write_csv("fan.csv", [FAN])
    box = write_csv("box.csv", [BOX])
    pair = write_csv("pair.csv", [FAN, BOX])
    expected = [(FAN, BEFORE_MIDNIGHT), (BOX, MIDNIGHT)]
    with closing(Store(Config(data_dir=str(tmp_path / "staged")))) as staged:
        assert adapter.ingest(staged, path=fan) == IngestResult(created=1)
        assert adapter.ingest(staged, path=box) == IngestResult(created=1)
        check_cards(staged, expected)
        assert adapter.ingest(staged, path=pair) == IngestResult(skipped=2)
        check_cards(staged, expected)

    with closing(Store(Config(data_dir=str(tmp_path / "batch")))) as batch:
        assert adapter.ingest(batch, path=pair) == IngestResult(created=2)
        check_cards(batch, expected)
        for path in (fan, box):
            assert adapter.ingest(batch, path=path) == IngestResult(skipped=1)

        # A distinct title at the same instant as Fan fold, expressed with an offset.
        rng = Random(seed)
        zone = timezone(timedelta(minutes=rng.randrange(-720, 841, 15)))
        third = {"title": "Fan\ufeff fold", "at": BEFORE_MIDNIGHT.astimezone(zone).isoformat()}
        replay = [FAN, BOX]
        rng.shuffle(replay)
        mixed = write_csv("mixed.csv", [*replay, third])
        assert adapter.ingest(batch, path=mixed, limit=2) == IngestResult(skipped=2)
        check_cards(batch, expected)
        assert adapter.ingest(batch, path=mixed) == IngestResult(created=1, skipped=2)
        assert adapter.ingest(batch, path=mixed) == IngestResult(skipped=3)
        check_cards(batch, [*expected, (third, BEFORE_MIDNIGHT)])
