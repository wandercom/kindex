"""Extraction samples count the complete decoded description before limiting."""

import json
import subprocess
import sys
from contextlib import closing
from random import Random

import pytest

from kindex.config import Config
from kindex.extract_eval import build_sample, run_eval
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


@pytest.mark.parametrize("seed", range(10))
def test_two_slots_after_replacing_first_description(tmp_path, seed):
    """An extra combining mark after two NULs must free a slot for the linked note."""
    rng = Random(seed)
    paragraphs = ['Trace "blue seam".', 'Mark "blue seam allowance".', "Fold the café trim."]
    rng.shuffle(paragraphs)
    prose = "\n\n".join(paragraphs)
    prefix = prose.ljust(rng.randint(200, 7997), "x")
    upper = (prefix + "\0").ljust(7998, "縫") + "\0e"
    oversized = upper + "\u0301"
    assert (len(upper), len(oversized)) == (8000, 8001)

    first = {"id": "a", "title": "blue seam", "content": upper}
    second = {"id": "b", "title": "trim", "content": prose.ljust(200, "!")}
    linked = {"id": "c", "title": "blue seam allowance", "content": r"Literal \u0000. " * 16}
    records = [
        {**first, "edges": [{"to": "c", "bidirectional": False}]},
        second, linked, {"id": "d", "title": "spare", "content": prose.ljust(201, ".")},
    ]
    rng.shuffle(records)
    config = Config(data_dir=str(tmp_path))
    with closing(Store(config)) as store:
        import_records(store, [dict(row, type="document") for row in records])
        assert build_sample(store, limit=2) == [first, second]
        untouched = store.peek_node("c")
        import_records(store, [{"id": "a", "content": oversized}], replace=True)

    with closing(Store(config)) as store:
        assert store.peek_node("a")["content"] == oversized
        assert store.peek_node("c") == untouched
        assert [edge["to_id"] for edge in store.edges_from("a")] == ["c"]
        assert [edge["from_id"] for edge in store.edges_to("c")] == ["a"]
        assert store.edges_from("c") == []
        assert build_sample(store, limit=2) == [second, linked]


def test_zero_limit_keeps_profile_mismatch_diagnostic(tmp_path):
    config = tmp_path / "profiles.yaml"
    config.write_text(
        "profiles:\n  blue:\n    data_dir: graph\n  green:\n    data_dir: other\n",
        encoding="utf-8",
    )
    with closing(Store(Config(data_dir=str(tmp_path / "graph"), active_profile="blue"))) as store:
        assert store.get_meta("kin_profile") == "blue"

    args = ("extract", "eval", "--engines", "keyword", "--json", "--limit", "0",
            "--config", str(config), "--profile")
    assert json.loads(_cli(tmp_path, *args, "blue"))["status"] == "no_sample"
    with pytest.raises(subprocess.CalledProcessError) as mismatch:
        _cli(tmp_path, *args, "green")
    assert mismatch.value.returncode == 2
    assert "stamped for profile 'blue'" in mismatch.value.stderr


@pytest.mark.parametrize("boundary, step", [(2**63 - 1, 1), (-(2**63), -1)])
def test_out_of_range_limit_does_not_score_corpus(tmp_path, boundary, step):
    """Moving the cutoff out of SQL must preserve rejection beyond SQLite's integer range."""
    with closing(Store(Config(data_dir=str(tmp_path / "graph")))) as store:
        import_records(store, [
            {"id": "a", "title": "blue seam", "content": _description(200, "!")},
            {"id": "b", "title": "green seam", "content": "Green trim. " * 20},
        ])
    args = ("extract", "eval", "--engines", "keyword", "--json", "--limit")
    assert json.loads(_cli(tmp_path, *args, str(boundary)))["sample_size"] == 2
    with pytest.raises(subprocess.CalledProcessError):
        _cli(tmp_path, *args, str(boundary + step))


def test_limit_one_does_not_sort_all_descriptions_on_disk(tmp_path):
    """A one-row sample should fit under an 8 MiB per-file limit."""
    data_dir = str(tmp_path / "graph")
    content = _description(8000, "!")
    assert len(content) == 8000

    # Seed the full corpus in one transaction. A CLI import rewrites the
    # embedding queue for every row and can time out before sampling starts.
    with closing(Store(Config(data_dir=data_dir))) as store, store.conn as conn:
        conn.executemany(
            """INSERT INTO nodes (id, type, status, title, content)
               VALUES (?, 'document', 'active', ?, ?)""",
            ((f"note-{i:04d}", "blue seam" if i == 0 else f"pattern {i}", content)
             for i in reversed(range(1400))),
        )
        assert conn.execute(
            """SELECT COUNT(*) FROM nodes
               WHERE type = 'document' AND status = 'active' AND content = ?""",
            (content,),
        ).fetchone()[0] == 1400

    # Apply the file limit in the child only, after the database has been written.
    capped_cli = """
import os
import sys
from resource import RLIMIT_FSIZE, getrlimit, setrlimit

setrlimit(RLIMIT_FSIZE, (8 * 1024**2, getrlimit(RLIMIT_FSIZE)[1]))
os.execv(sys.executable, [sys.executable, "-m", "kindex.cli", *sys.argv[1:]])
"""
    result = subprocess.run(
        [sys.executable, "-c", capped_cli, "extract", "eval", "--engines", "keyword",
         "--limit", "1", "--json", "--data-dir", data_dir],
        cwd=tmp_path, capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    score = report["scores"]["keyword"]
    assert report["sample_size"] == score["documents"] == 1
    assert score["errors"] == 0
    assert score["documents_recalled"] == 1  # Only the first ID quotes its title.


def test_repeated_sampling_with_an_open_reader(tmp_path):
    config = Config(data_dir=str(tmp_path))
    with closing(Store(config)) as store:
        import_records(store, [
            {"id": "a", "content": _description(8001, "\0")},
            {"id": "b", "content": _description(200, "\0")},
            {"id": "c", "content": _description(200, "!")},
        ])

    with closing(Store(config, read_only=True)) as store:
        reader = store.conn.execute("SELECT id FROM nodes ORDER BY id")
        assert reader.fetchone()["id"] == "a"
        for _ in range(2):
            assert [row["id"] for row in build_sample(store, limit=1)] == ["b"]
        assert [row["id"] for row in reader] == ["b", "c"]


@pytest.mark.parametrize("marker", ["!", "\0"], ids=["plain", "nul"])
def test_eval_with_dictionary_rows(tmp_path, marker):
    def as_dict(cursor, row):
        return {column[0]: value for column, value in zip(cursor.description, row)}

    config = Config(data_dir=str(tmp_path))
    with closing(Store(config)) as store:
        store.conn.row_factory = as_dict
        import_records(store, [{
            "id": "note-a", "type": "document", "status": "active",
            "title": "blue seam", "content": _description(200, marker),
        }])
        report = run_eval(store, config, engines=("keyword",), limit=1)
        assert store.conn.row_factory is as_dict
        assert report["status"] == "ok"
        assert report["sample_size"] == report["scores"]["keyword"]["documents"] == 1
        assert report["scores"]["keyword"]["errors"] == 0
