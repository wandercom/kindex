import csv
import runpy
from contextlib import closing
from pathlib import Path

import pytest

from kindex.config import Config
from kindex.store import Store


@pytest.fixture
def adapter():
    template = Path(__file__).resolve().parents[1] / "examples" / "adapter-template"
    return runpy.run_path(str(template / "kindex_adapter_csv.py"))["adapter"]


def test_blank_and_missing_csv_cells(tmp_path, adapter):
    path = tmp_path / "books.csv"
    path.write_text("title,content,type\nInk Map,About maps,\nQuiet Sea\n", encoding="utf-8")

    with closing(Store(Config(data_dir=str(tmp_path)))) as store:
        result = adapter.ingest(store, path=str(path))

        assert not result.errors
        assert result.created == 2
        assert {n["title"]: (n["type"], n["content"]) for n in store.all_nodes()} == {
            "Ink Map": ("concept", "About maps"),
            "Quiet Sea": ("concept", ""),
        }


@pytest.mark.parametrize("content, expected_content", [
    pytest.param("About maps", "About maps", id="text"),
    pytest.param("", "", id="empty"),
    pytest.param("   ", "", id="spaces"),
    pytest.param(" \t\n", "", id="mixed-whitespace"),
    pytest.param("  About maps  ", "  About maps  ", id="padded-text"),
])
def test_whitespace_type_does_not_stop_csv_import(tmp_path, adapter, content, expected_content):
    path = tmp_path / "books.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([
            ["title", "content", "type"],
            ["Ink Map", content, "   "],
            ["Quiet Sea"],
            ["Later", "0", "document"],
        ])

    config = Config(data_dir=str(tmp_path))
    with closing(Store(config)) as store:
        result = adapter.ingest(store, path=str(path))
        assert not result.errors
        assert result.created == 3

    with closing(Store(config)) as store:
        assert {n["title"]: (n["type"], n["content"]) for n in store.all_nodes()} == {
            "Ink Map": ("concept", expected_content),
            "Quiet Sea": ("concept", ""),
            "Later": ("document", "0"),
        }
