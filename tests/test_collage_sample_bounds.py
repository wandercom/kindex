"""Extraction samples count the complete decoded description before limiting."""

import json
import subprocess
import sys
from contextlib import closing
from random import Random

import pytest

from kindex.config import Config
from kindex.extract_eval import build_sample
from kindex.graph_transfer import import_records
from kindex.store import Store


def _cli(root, *args):
    return subprocess.run(
        [sys.executable, "-m", "kindex.cli", *args, "--data-dir", str(root / "graph")],
        cwd=root, check=True, capture_output=True, text=True, timeout=10,
    ).stdout


def _description(n, marker):
    return 'Cut, fold.\n\n"blue seam"\n\n'.ljust(n - 2, "x") + marker + "."


@pytest.mark.parametrize("marker", ["!", "\0"], ids=["plain", "nul"])
@pytest.mark.parametrize("n, status", [(200, "ok"), (8001, "no_sample")])
def test_single_description(tmp_path, n, status, marker):
    path = tmp_path / "note.json"
    path.write_text(json.dumps({
        "id": "note-a", "type": "document", "status": "active",
        "title": "blue seam", "content": _description(n, marker),
    }), encoding="utf-8")
    _cli(tmp_path, "import", str(path))
    report = json.loads(_cli(tmp_path, "extract", "eval", "--engines", "keyword", "--json"))
    assert report["status"] == status
    if status == "ok":
        assert report["sample_size"] == report["scores"]["keyword"]["documents"] == 1


def test_linked_description_replacement(tmp_path):
    path = tmp_path / "notes.json"
    later = "Lay the strips flat. " * 12
    path.write_text(json.dumps([
        {"id": "note-b", "type": "document", "title": "blue seam allowance", "content": later},
        {"id": "note-a", "type": "document", "title": "blue seam",
         "content": _description(200, "!"), "edges": [{"to": "note-b", "bidirectional": False}]},
    ]), encoding="utf-8")
    _cli(tmp_path, "import", str(path))
    content = _description(8001, "\0")
    path.write_text(json.dumps({"id": "note-a", "content": content}), encoding="utf-8")
    _cli(tmp_path, "import", str(path), "--mode", "replace")

    note = json.loads(_cli(tmp_path, "show", "note-a", "--json"))
    assert note["content"] == content
    assert [edge["to_id"] for edge in note["edges_out"]] == ["note-b"]
    exported = json.loads(_cli(tmp_path, "export", "--audience", "private", "--format", "json"))
    assert [(row["id"], row["content"]) for row in exported] == [
        ("note-a", content), ("note-b", later),
    ]
    assert [edge["to"] for edge in exported[0]["edges"]] == ["note-b"]
    assert exported[1]["edges"] == []
    report = json.loads(_cli(tmp_path, "extract", "eval", "--engines", "keyword",
                             "--limit", "1", "--json"))
    score = report["scores"]["keyword"]
    assert score["documents"] == 1
    assert score["errors"] == 0
    assert score["documents_recalled"] == 0  # Only the oversized note quotes its own title.


@pytest.mark.parametrize("seed", range(10))
def test_shuffled_descriptions(tmp_path, seed):
    rng = Random(seed)
    paragraphs = ["Cut, fold.", '"blue seam" meets "blue seam allowance".', "Align the café trim 🧵."]
    rng.shuffle(paragraphs)
    prose = "\n\n".join(paragraphs)
    later = "Stitch the paper strips together. " * 10
    records = [
        {"id": "note-a", "title": "blue seam", "type": "document", "edges": [{"to": "note-b"}]},
        {"id": "note-b", "title": "blue seam allowance", "type": "document", "content": later},
        {"id": "archived", "status": "archived", "content": later},
        {"id": "artifact", "type": "artifact", "content": later},
        *({"id": prefix + "x", "content": later} for prefix in ("file-", "code-mod-", "code-sym-")),
    ]
    rng.shuffle(records)
    with closing(Store(Config(data_dir=str(tmp_path)))) as store:
        import_records(store, records)
        untouched = store.peek_node("note-b")
        for marker in ("!", "\0"):
            for n in (199, 200, 201, 7999, 8000, 8001):
                content = prose.ljust(n - 2, "x") + marker + "."
                import_records(store, [{"id": "note-a", "content": content}], replace=True)
                assert store.peek_node("note-a")["content"] == content
                assert store.peek_node("note-b") == untouched
                assert [e["to_id"] for e in store.edges_from("note-a")] == ["note-b"]
                assert [e["to_id"] for e in store.edges_from("note-b")] == ["note-a"]
                expected = ["note-a", "note-b"] if 200 <= len(content) <= 8000 else ["note-b"]
                limited = build_sample(store, limit=1)
                assert [row["id"] for row in limited] == expected[:1], (marker, n)
                assert limited[0]["content"] == (content if expected[0] == "note-a" else later)
                assert [row["id"] for row in build_sample(store)] == expected


def test_custom_character_bounds_and_limits(tmp_path):
    lower, upper = "\0é\0🧵", "fold\0"
    records = [
        {"id": "note-z", "type": "question", "content": upper},
        {"id": "note-a", "type": "decision", "content": lower},
        {"id": "a-short", "content": "é\0🧵"},
        {"id": "a-long", "content": "fold\0é"},
        {"id": "archived", "status": "archived", "content": upper},
        {"id": "artifact", "type": "artifact", "content": upper},
        *({"id": key, "content": upper} for key in ("file-x", "code-mod-x", "code-sym-x")),
    ]
    bounds = {"min_content_chars": 4, "max_content_chars": 5}
    with closing(Store(Config(data_dir=str(tmp_path)))) as store:
        import_records(store, records)
        assert build_sample(store, limit=0, **bounds) == []
        assert [row["id"] for row in build_sample(store, limit=1, **bounds)] == ["note-a"]
        sample = build_sample(store, limit=-1, **bounds)
        assert [(row["id"], row["content"]) for row in sample] == [
            ("note-a", lower), ("note-z", upper),
        ]
