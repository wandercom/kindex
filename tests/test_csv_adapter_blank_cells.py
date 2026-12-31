import runpy
from contextlib import closing
from pathlib import Path

from kindex.config import Config
from kindex.store import Store


def test_blank_and_missing_csv_cells(tmp_path):
    template = Path(__file__).resolve().parents[1] / "examples" / "adapter-template"
    adapter = runpy.run_path(str(template / "kindex_adapter_csv.py"))["adapter"]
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


def test_whitespace_type_does_not_stop_csv_import(tmp_path):
    template = Path(__file__).resolve().parents[1] / "examples" / "adapter-template"
    adapter = runpy.run_path(str(template / "kindex_adapter_csv.py"))["adapter"]
    path = tmp_path / "books.csv"
    path.write_text(
        "title,content,type\nInk Map,About maps,   \nQuiet Sea\nLater,0,document\n",
        encoding="utf-8",
    )

    with closing(Store(Config(data_dir=str(tmp_path)))) as store:
        result = adapter.ingest(store, path=str(path))

        assert not result.errors
        assert result.created == 3
        assert {n["title"]: (n["type"], n["content"]) for n in store.all_nodes()} == {
            "Ink Map": ("concept", "About maps"),
            "Quiet Sea": ("concept", ""),
            "Later": ("document", "0"),
        }
