"""Regression tests for file hashing, directory imports and registered refreshes."""

import hashlib

import pytest

from kindex.adapters.files import FilesAdapter, sha256_file
from kindex.config import Config
from kindex.store import Store


@pytest.fixture
def store(tmp_path):
    db = Store(Config(data_dir=str(tmp_path)))
    yield db
    db.close()


def test_sha256_file_includes_bytes_after_first_chunk(tmp_path):
    prefix = bytes(range(256)) * 32  # 8192 bytes
    first = tmp_path / "first.bin"
    second = tmp_path / "second.bin"
    first.write_bytes(prefix + b"tail A")
    second.write_bytes(prefix + b"tail B")

    first_digest = sha256_file(first)
    second_digest = sha256_file(second)
    assert first_digest == hashlib.sha256(first.read_bytes()).hexdigest()
    assert second_digest == hashlib.sha256(second.read_bytes()).hexdigest()
    assert first_digest != second_digest


def test_ingest_counts_all_imports_and_only_changed_sources(store, tmp_path):
    directory = tmp_path / "docs"
    directory.mkdir()
    paths = [directory / name for name in ("intro.md", "guide.md", "index.md")]
    for path in paths:
        path.write_text(f"Original {path.stem}", encoding="utf-8")

    adapter = FilesAdapter()
    imported = adapter.ingest(store, directory=directory)
    assert (imported.created, imported.updated) == (3, 0)
    repeated_import = adapter.ingest(store, directory=directory)
    assert (repeated_import.created, repeated_import.updated) == (0, 0)

    for path in paths[:2]:
        path.write_text(f"Revised {path.stem}", encoding="utf-8")

    refreshed = adapter.ingest(store)
    assert (refreshed.created, refreshed.updated) == (0, 2)
    repeated_refresh = adapter.ingest(store)
    assert (repeated_refresh.created, repeated_refresh.updated) == (0, 0)


def test_directory_import_keeps_first_4000_characters_of_uppercase_md(store, tmp_path):
    directory = tmp_path / "docs"
    directory.mkdir()
    excerpt = "é" * 3999 + "Z"
    (directory / "guide.MD").write_text(excerpt + "outside", encoding="utf-8")

    adapter = FilesAdapter()
    result = adapter.ingest(store, directory=directory)
    assert result.created == 1
    assert result.updated == 0
    document, = store.all_nodes(node_type="document")
    assert document["content"] == excerpt

    repeat = adapter.ingest(store, directory=directory)
    assert repeat.created == 0
    assert repeat.updated == 0


def test_refresh_preserves_notes_and_replaces_only_registered_excerpt(store, tmp_path):
    path = tmp_path / "draft.md"
    path.write_text("Old excerpt", encoding="utf-8")
    notes = "Handwritten notes\nKeep the opening paragraph."
    heading = "## Registered files"
    node_id = store.add_node(
        "Draft",
        content=f"{notes}\n\n{heading}\n\n## draft.md\nOld excerpt",
        extra={
            "file_paths": [str(path)],
            "file_hashes": {str(path): hashlib.sha256(path.read_bytes()).hexdigest()},
        },
    )
    excerpt = "λ" * 1999 + "X"
    path.write_text(excerpt + "outside", encoding="utf-8")

    adapter = FilesAdapter()
    result = adapter.ingest(store)
    assert result.created == 0
    assert result.updated == 1
    content = store.get_node(node_id)["content"]
    assert content.count(heading) == 1
    assert "Old excerpt" not in content
    assert content == f"{notes}\n\n{heading}\n\n## draft.md\n{excerpt}"

    repeat = adapter.ingest(store)
    assert repeat.created == 0
    assert repeat.updated == 0
