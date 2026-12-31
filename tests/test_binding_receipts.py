"""Offline CSV receipts must describe the rows retained before a parse error."""

import csv
import random
import runpy
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from threading import Barrier, Event
from types import SimpleNamespace

import pytest

from kindex.adapters import registry
from kindex.adapters.base import AdapterMeta, IngestResult
from kindex.adapters.pipeline import IngestConfig, run_adapter
from kindex.config import Config
from kindex.store import Store


@pytest.mark.parametrize("seed", range(10))
def test_csv_receipts(tmp_path, seed):
    template = Path(__file__).resolve().parents[1] / "examples" / "adapter-template"
    adapter = runpy.run_path(str(template / "kindex_adapter_csv.py"))["adapter"]
    valid = ["Paste", "Leaf", "Stem", "Root"]
    random.Random(seed).shuffle(valid)
    malformed = ("Grain", "x" * (csv.field_size_limit() + 1))
    path = tmp_path / "rows.csv"

    for order, titles in enumerate((valid, valid[::-1])):
        rows = [(title, "leaf") for title in titles + titles[:2]]
        for first in (False, True):
            sequence = [malformed, *rows] if first else [*rows, malformed]
            for staged in (False, True):
                directory = tmp_path / f"{order}-{first}-{staged}"
                expected = set()
                with closing(Store(Config(data_dir=str(directory)))) as store:
                    batches = [[row] for row in sequence] if staged else [sequence]
                    for batch in batches:
                        with path.open("w", newline="", encoding="utf-8") as stream:
                            writer = csv.writer(stream)
                            writer.writerow(["title", "content"])
                            writer.writerows(batch)
                        before = len(expected)
                        completed = 0
                        for title, content in batch:
                            if len(content) > csv.field_size_limit():
                                break
                            expected.add(title)
                            completed += 1

                        result = run_adapter(adapter, store, path=str(path))
                        created = len(expected) - before
                        assert (result.created, result.updated, result.skipped) == (
                            created, 0, completed - created
                        )
                        assert {node["title"] for node in store.all_nodes()} == expected
                        if completed < len(batch):
                            assert len(result.errors) == 1
                            assert "field larger than field limit" in result.errors[0]
                            break
                        assert not result.errors


@pytest.mark.parametrize("explicit", [False, True])
def test_csv_plugin_updates_with_original_store(tmp_path, explicit):
    class UpdatingCSV:
        meta = AdapterMeta(name="csv", description="Update an existing row")

        def is_available(self):
            return True

        def ingest(self, store, *, malformed=False, **kwargs):
            assert store is original
            result = IngestResult()
            if store.get_node("paste"):
                store.update_node("paste", content="leaf")
                result.updated += 1
            if malformed:
                error = csv.Error("malformed row")
                if explicit:
                    error.result = result
                raise error
            return result

    with closing(Store(Config(data_dir=str(tmp_path)))) as original:
        original.add_node("Paste", "stem", node_id="paste")
        for malformed in (True, False):
            result = run_adapter(UpdatingCSV(), original, malformed=malformed)
            assert (result.created, result.updated, result.skipped) == (0, 1, 0)
            assert original.get_node("paste")["content"] == "leaf"
            assert result.errors == (["csv: Error: malformed row"] if malformed else [])


def test_csv_short_row_preserves_counts_on_retry(tmp_path):
    template = Path(__file__).resolve().parents[1] / "examples" / "adapter-template"
    adapter = runpy.run_path(str(template / "kindex_adapter_csv.py"))["adapter"]
    path = tmp_path / "short.csv"
    path.write_text("content,title\nleaf,Paste\nleaf,Paste\ngrain\n", encoding="utf-8")

    with closing(Store(Config(data_dir=str(tmp_path)))) as store:
        for created, skipped in [(1, 1), (0, 2)]:
            result = run_adapter(adapter, store, path=str(path))
            assert {node["title"] for node in store.all_nodes()} == {"Paste"}
            assert (result.created, result.updated, result.skipped) == (created, 0, skipped)
            assert len(result.errors) == 1
            assert result.errors[0].startswith("csv: AttributeError:")


def test_csv_timestamp_fields_are_not_row_counts(tmp_path):
    class TimestampCSV:
        meta = AdapterMeta(name="csv", description="Import timestamped rows")

        def is_available(self):
            return True

        def ingest(self, store, *, path, **kwargs):
            with path.open(newline="", encoding="utf-8") as stream:
                row = next(csv.DictReader(stream))
                created = int(row["created"])
                updated = int(row["updated"])
                store.add_node(row["title"], row["content"],
                               extra={"created": created, "updated": updated})
            return IngestResult(created=1)

    path = tmp_path / "timestamps.csv"
    path.write_text("title,content,created,updated\nPaste,leaf,1700000000,\n", encoding="utf-8")
    with closing(Store(Config(data_dir=str(tmp_path)))) as store:
        result = run_adapter(TimestampCSV(), store, path=path)
        assert not list(store.all_nodes())
        assert len(result.errors) == 1
        assert result.errors[0].startswith("csv: ValueError:")
        assert (result.created, result.updated, result.skipped) == (0, 0, 0)


@pytest.mark.parametrize("delegate", [False, True, "accumulate"])
def test_inherited_csv_ingest_keeps_completed_rows(tmp_path, delegate):
    template = Path(__file__).resolve().parents[1] / "examples" / "adapter-template"
    csv_adapter = runpy.run_path(str(template / "kindex_adapter_csv.py"))["CSVAdapter"]

    class CustomCSV(csv_adapter):
        meta = AdapterMeta(name="csv", description="Custom CSV importer")

    class DelegatingCSV(CustomCSV):
        def ingest(self, store, **kwargs):
            return super().ingest(store, **kwargs)

    class AccumulatingCSV(CustomCSV):
        def ingest(self, store, **kwargs):
            result = IngestResult()
            batch = super().ingest(store, **kwargs)
            result.created += batch.created
            result.skipped += batch.skipped
            return result

    adapter = {False: CustomCSV, True: DelegatingCSV, "accumulate": AccumulatingCSV}[delegate]()
    path = tmp_path / "rows.csv"
    path.write_text("title,content\nPaste,leaf\nPaste,leaf\nGrain," +
                    "x" * (csv.field_size_limit() + 1), encoding="utf-8")
    with closing(Store(Config(data_dir=str(tmp_path)))) as store:
        result = run_adapter(adapter, store, path=str(path))
        assert {node["title"] for node in store.all_nodes()} == {"Paste"}
        assert (result.created, result.updated, result.skipped) == (1, 0, 1)
        assert len(result.errors) == 1
        assert "field larger than field limit" in result.errors[0]


def test_csv_retry_does_not_mutate_previous_receipt(tmp_path):
    class RetryCSV:
        meta = AdapterMeta(name="csv", description="Retry an incomplete batch")

        def is_available(self):
            return True

        def ingest(self, store, **kwargs):
            error = csv.Error("malformed row")
            error.result = progress
            raise error

    progress = IngestResult(warnings=["missing header"])
    with closing(Store(Config(data_dir=str(tmp_path)))) as store:
        first = run_adapter(RetryCSV(), store)
        second = run_adapter(RetryCSV(), store)
        assert first.errors == second.errors == ["csv: Error: malformed row"]
        assert progress.errors == []
        progress.warnings.clear()
        assert first.warnings == second.warnings == ["missing header"]


def test_csv_completed_batch_survives_later_partial_batch(tmp_path):
    template = Path(__file__).resolve().parents[1] / "examples" / "adapter-template"
    csv_adapter = runpy.run_path(str(template / "kindex_adapter_csv.py"))["CSVAdapter"]

    class BatchCSV(csv_adapter):
        def ingest(self, store, *, paths, **kwargs):
            result = IngestResult()
            for path in paths:
                batch = super().ingest(store, path=str(path), **kwargs)
                result.created += batch.created
                result.skipped += batch.skipped
            return result

    first = tmp_path / "first.csv"
    second = tmp_path / "second.csv"
    first.write_text("title,content\nPaste,leaf\nPaste,leaf\n", encoding="utf-8")
    second.write_text("title,content\nPaste,leaf\nRoot,stem\nGrain," +
                      "x" * (csv.field_size_limit() + 1), encoding="utf-8")
    with closing(Store(Config(data_dir=str(tmp_path)))) as store:
        result = run_adapter(BatchCSV(), store, paths=[first, second])
        assert {node["title"] for node in store.all_nodes()} == {"Paste", "Root"}
        assert (result.created, result.updated, result.skipped) == (2, 0, 2)
        assert len(result.errors) == 1
        assert "field larger than field limit" in result.errors[0]


@pytest.mark.parametrize("delegate", ["instance", "super", "shared", "wrapped"])
def test_csv_nested_batches_keep_each_receipt_once(tmp_path, delegate):
    template = Path(__file__).resolve().parents[1] / "examples" / "adapter-template"
    csv_adapter = runpy.run_path(str(template / "kindex_adapter_csv.py"))["CSVAdapter"]

    class FileCSV(csv_adapter):
        def ingest(self, store, *, result=None, **kwargs):
            if result is None:
                result = IngestResult()
            batch = super().ingest(store, **kwargs)
            result.created += batch.created
            result.skipped += batch.skipped
            return result

    class BatchCSV(FileCSV):
        def ingest(self, store, *, first, second, **kwargs):
            result = super().ingest(store, path=str(first), **kwargs)
            if delegate == "shared":
                return super().ingest(store, result=result, path=str(second), **kwargs)
            reader = csv_adapter() if delegate == "instance" else super()
            batch = reader.ingest(store, path=str(second), **kwargs)
            result.created += batch.created
            result.skipped += batch.skipped
            return result

    class WrappedCSV(csv_adapter):
        def ingest(self, store, **kwargs):
            return BatchCSV().ingest(store, **kwargs)

    adapter = WrappedCSV() if delegate == "wrapped" else BatchCSV()
    first = tmp_path / "first.csv"
    second = tmp_path / "second.csv"
    first.write_text("title,content\nPaste,leaf\nPaste,leaf\n", encoding="utf-8")
    oversized = "x" * (csv.field_size_limit() + 1)
    second.write_text(
        f"title,content\nRoot,stem\nRoot,stem\nPaste,leaf\nGrain,{oversized}\n",
        encoding="utf-8",
    )
    with closing(Store(Config(data_dir=str(tmp_path)))) as store:
        for counts in [(2, 0, 3), (0, 0, 5)]:
            result = run_adapter(adapter, store, first=first, second=second)
            assert sorted(node["title"] for node in store.all_nodes()) == ["Paste", "Root"]
            assert (result.created, result.updated, result.skipped) == counts
            assert len(result.errors) == 1
            assert "field larger than field limit" in result.errors[0]


def test_csv_preview_does_not_count_as_saved_rows(tmp_path):
    template = Path(__file__).resolve().parents[1] / "examples" / "adapter-template"
    csv_adapter = runpy.run_path(str(template / "kindex_adapter_csv.py"))["CSVAdapter"]

    class ValidatingCSV(csv_adapter):
        def ingest(self, store, **kwargs):
            super().ingest(preview, **kwargs)
            return super().ingest(store, **kwargs)

    path = tmp_path / "preview.csv"
    oversized = "x" * (csv.field_size_limit() + 1)
    path.write_text(f"title,content\nPaste,leaf\nPaste,leaf\nGrain,{oversized}\n", encoding="utf-8")
    with (
        closing(Store(Config(data_dir=str(tmp_path / "preview")))) as preview,
        closing(Store(Config(data_dir=str(tmp_path / "target")))) as store,
    ):
        result = run_adapter(ValidatingCSV(), store, path=str(path))
        assert [node["title"] for node in preview.all_nodes()] == ["Paste"]
        assert not list(store.all_nodes())
        assert (result.created, result.updated, result.skipped) == (0, 0, 0)
        assert len(result.errors) == 1
        assert "field larger than field limit" in result.errors[0]


def test_reused_csv_exception_does_not_replay_previous_import(tmp_path):
    class RequiredTitleCSV:
        meta = AdapterMeta(name="csv", description="Require a title on every row")
        missing_title = csv.Error("missing title")

        def is_available(self):
            return True

        def ingest(self, destination, *, rows, **kwargs):
            result = IngestResult()
            for title, content in csv.reader(rows):
                if not title:
                    raise self.missing_title
                destination.add_node(title, content)
                result.created += 1
            return result

    adapter = RequiredTitleCSV()
    with closing(Store(Config(data_dir=str(tmp_path)))) as store:
        for rows, created in [(["Paste,leaf", ",grain"], 1), ([",grain"], 0)]:
            result = run_adapter(adapter, store, rows=rows)
            assert [node["title"] for node in store.all_nodes()] == ["Paste"]
            assert (result.created, result.updated, result.skipped) == (created, 0, 0)
            assert result.errors == ["csv: Error: missing title"]


@pytest.mark.parametrize("preview_only", [True, False], ids=["preview", "target"])
@pytest.mark.parametrize("nested_pipeline", [False, True], ids=["direct", "nested"])
def test_csv_completed_first_row_counts_only_for_its_store(tmp_path, preview_only, nested_pipeline):
    template = Path(__file__).resolve().parents[1] / "examples" / "adapter-template"
    csv_adapter = runpy.run_path(str(template / "kindex_adapter_csv.py"))["CSVAdapter"]

    class TwoPassCSV(csv_adapter):
        def ingest(self, store, *, path, **kwargs):
            first_store = preview if preview_only else store
            if nested_pipeline:
                result = run_adapter(csv_adapter(), first_store, IngestConfig(limit=1), path=path)
            else:
                result = super().ingest(first_store, limit=1, path=path, **kwargs)
            if result.errors:
                return result
            batch = super().ingest(store, path=path, **kwargs)
            if preview_only:
                return batch
            result.created += batch.created
            result.skipped += batch.skipped
            return result

    path = tmp_path / "rows.csv"
    oversized = "x" * (csv.field_size_limit() + 1)
    path.write_text(f"title,content\nPaste,leaf\nGrain,{oversized}\n", encoding="utf-8")
    target = Config(data_dir=str(tmp_path / "target"))
    with (
        closing(Store(Config(data_dir=str(tmp_path / "preview")))) as preview,
        closing(Store(target)) as store,
    ):
        expected_preview = ["Paste"] if preview_only else []
        completed = 1 if preview_only else 2
        for created in (1, 0):
            result = run_adapter(TwoPassCSV(), store, path=str(path))
            assert [node["title"] for node in preview.all_nodes()] == expected_preview
            assert (result.created, result.updated, result.skipped) == (
                created, 0, completed - created
            )
            assert len(result.errors) == 1
            assert "field larger than field limit" in result.errors[0]
    with closing(Store(target)) as reopened:
        assert [node["title"] for node in reopened.all_nodes()] == ["Paste"]


@pytest.mark.parametrize("plugin_name", ["catalog-csv", "catalog"])
def test_csv_plugin_with_its_own_name_reports_explicit_progress(tmp_path, plugin_name):
    class CatalogCSV:
        meta = AdapterMeta(name=plugin_name, description="Import a catalog")

        def is_available(self):
            return True

        def ingest(self, store, *, path, **kwargs):
            progress = IngestResult()
            with path.open(newline="", encoding="utf-8") as stream:
                try:
                    for row in csv.DictReader(stream):
                        title = row["title"]
                        if store.get_node(title):
                            progress.skipped += 1
                        else:
                            store.add_node(title, row["content"], node_id=title)
                            progress.created += 1
                except csv.Error as error:
                    error.result = progress
                    raise
            return progress

    path = tmp_path / "catalog.csv"
    oversized = "x" * (csv.field_size_limit() + 1)
    path.write_text(
        f"title,content\nPaste,leaf\nPaste,leaf\nGrain,{oversized}\n", encoding="utf-8"
    )
    target = Config(data_dir=str(tmp_path / "target"))
    with closing(Store(target)) as store:
        result = run_adapter(CatalogCSV(), store, path=path)
    with closing(Store(target)) as reopened:
        assert [node["title"] for node in reopened.all_nodes()] == ["Paste"]
    assert (result.created, result.updated, result.skipped) == (1, 0, 1)
    assert len(result.errors) == 1
    assert result.errors[0].startswith(f"{plugin_name}: Error: field larger than field limit")


@pytest.mark.parametrize("at_limit", [False, True], ids=["plain", "quoted-at-limit"])
def test_renamed_csv_reader_matches_staged_import_after_reopen(tmp_path, at_limit):
    template = Path(__file__).resolve().parents[1] / "examples" / "adapter-template"
    csv_adapter = runpy.run_path(str(template / "kindex_adapter_csv.py"))["CSVAdapter"]

    class Catalog(csv_adapter):
        meta = replace(csv_adapter.meta, name="catalog")

    limit = csv.field_size_limit()
    content = "leaf\n".ljust(limit, "x") if at_limit else "leaf"
    rows = [("Paste", content), ("Paste", content), ("Grain", "x" * (limit + 1))]

    def import_batches(directory, batches):
        config = Config(data_dir=str(directory))
        path = tmp_path / "catalog.csv"
        results = []
        with closing(Store(config)) as store:
            for batch in batches:
                with path.open("w", newline="", encoding="utf-8") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["title", "content"])
                    writer.writerows(batch)
                results.append(run_adapter(Catalog(), store, path=str(path)))
        with closing(Store(config)) as reopened:
            (node,) = reopened.all_nodes()
            assert (node["title"], node["content"]) == ("Paste", content)
        return results

    first, repeat, failure = import_batches(tmp_path / "staged", [[row] for row in rows])
    assert first == IngestResult(created=1)
    assert repeat == IngestResult(skipped=1)
    assert len(failure.errors) == 1
    assert failure.errors[0].startswith("catalog: Error: field larger than field limit")
    assert failure.created == failure.updated == failure.skipped == 0
    assert not failure.warnings

    (combined,) = import_batches(tmp_path / "combined", [rows])
    assert combined == replace(failure, created=first.created, skipped=repeat.skipped)


@pytest.mark.parametrize("name", ["csv", "catalog"])
def test_registered_csv_retry_reports_only_this_attempt(tmp_path, monkeypatch, name):
    template = Path(__file__).resolve().parents[1] / "examples" / "adapter-template"
    reader = runpy.run_path(str(template / "kindex_adapter_csv.py"))["CSVAdapter"]

    class Catalog(reader):
        meta = replace(reader.meta, name="catalog")

    plugin = reader() if name == "csv" else Catalog()
    entry = SimpleNamespace(name=name, load=lambda: plugin)
    monkeypatch.setattr(registry, "_cache", None)
    monkeypatch.setattr(registry, "entry_points", lambda **kwargs: [entry])
    adapter = registry.get(name)
    assert adapter is plugin

    target = Config(data_dir=str(tmp_path / "graph"))
    path = tmp_path / "rows.csv"
    prefix = "title,content\nPaste,leaf\nPaste,leaf\nGrain,"
    path.write_text(prefix + "x" * (csv.field_size_limit() + 1), encoding="utf-8")
    for created, skipped in [(1, 1), (0, 2)]:
        with closing(Store(target)) as store:
            result = run_adapter(adapter, store, path=str(path))
        with closing(Store(target)) as reopened:
            assert [node["title"] for node in reopened.all_nodes()] == ["Paste"]
        assert (result.created, result.updated, result.skipped) == (created, 0, skipped)
        assert len(result.errors) == 1
        assert result.errors[0].startswith(f"{name}: Error: field larger than field limit")

    path.write_text(prefix + "seed\n", encoding="utf-8")
    with closing(Store(target)) as store:
        assert run_adapter(adapter, store, path=str(path)) == IngestResult(created=1, skipped=2)
    with closing(Store(target)) as reopened:
        assert sorted(node["title"] for node in reopened.all_nodes()) == ["Grain", "Paste"]


@pytest.mark.parametrize("save_first", [False, True])
@pytest.mark.parametrize("nested", [False, True])
def test_explicit_preview_receipt_excludes_work_in_other_store(tmp_path, save_first, nested):
    class Catalog:
        meta = AdapterMeta(name="catalog", description="Import CSV rows")

        def is_available(self):
            return True

        def ingest(self, store, *, path, **kwargs):
            progress = IngestResult()
            try:
                with path.open(newline="", encoding="utf-8") as stream:
                    for row in csv.DictReader(stream):
                        title = row["title"]
                        if store.get_node(title):
                            progress.skipped += 1
                        else:
                            store.add_node(title, row["content"], node_id=title)
                            progress.created += 1
            except csv.Error as error:
                error.result = progress
                raise
            return progress

    class ValidatingCatalog(Catalog):
        def ingest(self, store, *, path, **kwargs):
            result = IngestResult()
            if save_first:
                result = super().ingest(store, path=first)
            if nested:
                check = run_adapter(Catalog(), preview, path=path)
                if check.errors:
                    error = ValueError(check.errors[0])
                    error.result = check
                    raise error
            else:
                super().ingest(preview, path=path)
            batch = super().ingest(store, path=path)
            result.created += batch.created
            result.skipped += batch.skipped
            return result

    first = tmp_path / "first.csv"
    first.write_text("title,content\nRoot,stem\n", encoding="utf-8")
    path = tmp_path / "preview.csv"
    oversized = "x" * (csv.field_size_limit() + 1)
    path.write_text(f"title,content\nPaste,leaf\nPaste,leaf\nGrain,{oversized}\n", encoding="utf-8")
    target = Config(data_dir=str(tmp_path / "target"))
    with (
        closing(Store(Config(data_dir=str(tmp_path / "preview")))) as preview,
        closing(Store(target)) as store,
    ):
        receipt = run_adapter(ValidatingCatalog(), store, path=path)
        assert [node["title"] for node in preview.all_nodes()] == ["Paste"]
    with closing(Store(target)) as reopened:
        assert [node["title"] for node in reopened.all_nodes()] == (["Root"] if save_first else [])
    assert (receipt.created, receipt.updated, receipt.skipped) == (int(save_first), 0, 0)
    assert len(receipt.errors) == 1
    prefix = "catalog: ValueError: " if nested else ""
    assert receipt.errors[0].startswith(prefix + "catalog: Error: field larger than field limit")


@pytest.mark.parametrize("failed_first", [False, True])
def test_overlapping_csv_imports_report_one_creation(tmp_path, failed_first):
    template = Path(__file__).resolve().parents[1] / "examples" / "adapter-template"
    adapter = runpy.run_path(str(template / "kindex_adapter_csv.py"))["adapter"]
    valid = tmp_path / "valid.csv"
    interrupted = tmp_path / "interrupted.csv"
    prefix = "title,content\nPaste,leaf\n"
    valid.write_text(prefix, encoding="utf-8")
    oversized = "x" * (csv.field_size_limit() + 1)
    interrupted.write_text(f"{prefix}Grain,{oversized}\n", encoding="utf-8")
    paths = (interrupted, valid) if failed_first else (valid, interrupted)
    errors = [f"csv: Error: field larger than field limit ({csv.field_size_limit()})"]

    target = Config(data_dir=str(tmp_path / "target"))
    with closing(Store(target)) as empty:
        assert empty.all_nodes() == []
    ready = Barrier(2, timeout=5)
    first_done = Event()

    def import_file(path):
        with closing(Store(target)) as store:
            assert store.all_nodes() == []
            synchronized = False

            def interleave(statement):
                # Both readers reach their first write transaction before
                # either commits. Any prior duplicate check can now be stale.
                nonlocal synchronized
                if not synchronized and statement.startswith("BEGIN"):
                    ready.wait()
                    synchronized = path == paths[0] or first_done.wait(timeout=5)

            store.conn.set_trace_callback(interleave)
            result = run_adapter(adapter, store, path=str(path))
            if path == paths[0]:
                first_done.set()
            assert synchronized
            return result

    with ThreadPoolExecutor(max_workers=2) as workers:
        first, receipt = workers.map(import_file, paths)
    assert first == IngestResult(created=1, errors=errors if failed_first else [])
    with closing(Store(target)) as reopened:
        (node,) = reopened.all_nodes()
        assert (node["title"], node["content"]) == ("Paste", "leaf")
        assert node["prov_source"] in (str(valid), str(interrupted))
        updated = node["prov_source"] == str(paths[1])
        retry = run_adapter(adapter, reopened, path=str(interrupted))
    assert (receipt.created, receipt.updated, receipt.skipped) == (0, int(updated), int(not updated))
    assert receipt.errors == ([] if failed_first else errors)
    assert retry == IngestResult(skipped=1, errors=errors)


@pytest.mark.parametrize("pending", [False, True])
def test_failed_csv_write_preserves_transaction_ownership(tmp_path, pending):
    template = Path(__file__).resolve().parents[1] / "examples" / "adapter-template"
    adapter = runpy.run_path(str(template / "kindex_adapter_csv.py"))["adapter"]
    path = tmp_path / "rows.csv"
    path.write_text("title,content\nPaste,leaf\nGrain,seed\n", encoding="utf-8")
    target = Config(data_dir=str(tmp_path / "target"))
    with closing(Store(target)) as store:
        assert run_adapter(adapter, store, IngestConfig(limit=1), path=str(path)).created == 1
        store.conn.execute(
            "CREATE TEMP TRIGGER reject_grain BEFORE INSERT ON nodes WHEN NEW.title = 'Grain' "
            "BEGIN SELECT RAISE(ABORT, 'rejected row'); END"
        )
        if pending:
            store.conn.execute("UPDATE nodes SET content = 'pending' WHERE title = 'Paste'")

        receipt = run_adapter(adapter, store, path=str(path))
        assert (receipt.created, receipt.updated, receipt.skipped) == (0, 0, 1)
        assert len(receipt.errors) == 1
        assert store.conn.in_transaction is pending
        assert store.peek_node("csv-paste")["content"] == ("pending" if pending else "leaf")
    with closing(Store(target)) as reopened:
        (node,) = reopened.all_nodes()
        assert (node["title"], node["content"]) == ("Paste", "leaf")


def test_copied_csv_template_reports_progress_on_each_attempt(tmp_path):
    template = Path(__file__).resolve().parents[1] / "examples" / "adapter-template"
    module = tmp_path / "catalog_reader.py"
    module.write_bytes((template / "kindex_adapter_csv.py").read_bytes())
    reader = runpy.run_path(str(module))["adapter"]
    target = Config(data_dir=str(tmp_path / "target"))
    path = tmp_path / "rows.csv"
    oversized = "x" * (csv.field_size_limit() + 1)
    path.write_text(f"title,content\nPaste,leaf\nPaste,leaf\nGrain,{oversized}\n", encoding="utf-8")

    for created, skipped in [(1, 1), (0, 2)]:
        with closing(Store(target)) as store:
            result = run_adapter(reader, store, path=str(path))
        with closing(Store(target)) as reopened:
            (node,) = reopened.all_nodes()
            assert (node["title"], node["content"]) == ("Paste", "leaf")
        assert (result.created, result.updated, result.skipped) == (created, 0, skipped)
        assert len(result.errors) == 1
        assert result.errors[0].startswith("csv: Error: field larger than field limit")


class CSVAdapter:
    """Import a report whose columns describe work done by another process."""

    meta = AdapterMeta(name="reports", description="Import job summaries")

    def is_available(self):
        return True

    def ingest(self, store, *, path, **kwargs):
        with path.open(newline="", encoding="utf-8") as stream:
            row = next(csv.DictReader(stream))
            created = int(row["created"])
            skipped = int(row["skipped"])
            failed = int(row["failed"])
            store.add_node(row["title"], extra=dict(created=created, skipped=skipped, failed=failed))
        return IngestResult(created=1)


@pytest.mark.parametrize("reported_created", [3, 0])
def test_csv_report_columns_are_not_import_progress(tmp_path, reported_created):
    path = tmp_path / "report.csv"
    path.write_text(
        f"title,created,skipped,failed\nBatch,{reported_created},2,\n", encoding="utf-8"
    )
    with closing(Store(Config(data_dir=str(tmp_path / "target")))) as store:
        result = run_adapter(CSVAdapter(), store, path=path)
        assert store.all_nodes() == []
    assert (result.created, result.updated, result.skipped) == (0, 0, 0)
    assert len(result.errors) == 1
    assert result.errors[0].startswith("reports: ValueError:")


@pytest.mark.parametrize("chained", [True, False, None], ids=["cause", "context", "suppressed"])
def test_csv_wrapped_parse_error_keeps_completed_rows(tmp_path, chained):
    template = Path(__file__).resolve().parents[1] / "examples" / "adapter-template"
    reader = runpy.run_path(str(template / "kindex_adapter_csv.py"))["CSVAdapter"]

    class Catalog(reader):
        meta = replace(reader.meta, name="catalog")

        def ingest(self, store, **kwargs):
            try:
                return super().ingest(store, **kwargs)
            except csv.Error as error:
                failure = ValueError(f"Invalid catalog: {error}")
                if chained:
                    raise failure from error
                if chained is None:
                    raise failure from None
                raise failure

    path = tmp_path / "catalog.csv"
    oversized = "x" * (csv.field_size_limit() + 1)
    path.write_text(f"title,content\nPaste,leaf\nPaste,leaf\nGrain,{oversized}\n", encoding="utf-8")
    config = Config(data_dir=str(tmp_path / "target"))
    for created, skipped in [(1, 1), (0, 2)]:
        with closing(Store(config)) as store:
            receipt = run_adapter(Catalog(), store, path=str(path))
        with closing(Store(config)) as reopened:
            assert [node["title"] for node in reopened.all_nodes()] == ["Paste"]
        assert (receipt.created, receipt.updated, receipt.skipped) == (created, 0, skipped)
        assert len(receipt.errors) == 1
        assert receipt.errors[0].startswith("catalog: ValueError: Invalid catalog: field larger")


def test_csv_receipt_through_an_instrumented_store(tmp_path):
    template = Path(__file__).resolve().parents[1] / "examples" / "adapter-template"
    reader = runpy.run_path(str(template / "kindex_adapter_csv.py"))["adapter"]
    operations = []

    class TrackedStore(Store):
        def get_node(self, node_id):
            operations.append("lookup")
            return super().get_node(node_id)

        def add_node(self, *args, **kwargs):
            operations.append("write")
            return super().add_node(*args, **kwargs)

    def trace_lookup(statement):
        # The collision-aware reader looks up both candidate IDs directly.
        # Observe that read as well as the older reader's get_node call.
        sql = " ".join(statement.upper().split())
        if sql.startswith("SELECT ") and "FROM NODES WHERE ID IN (" in sql and "'CSV-PASTE'" in sql:
            operations.append("lookup")

    path = tmp_path / "rows.csv"
    oversized = "x" * (csv.field_size_limit() + 1)
    path.write_text(f"title,content\nPaste,leaf\nPaste,leaf\nGrain,{oversized}\n", encoding="utf-8")
    with closing(TrackedStore(Config(data_dir=str(tmp_path / "target")))) as store:
        store.conn.set_trace_callback(trace_lookup)
        receipt = run_adapter(reader, store, path=str(path))
        assert [node["title"] for node in store.all_nodes()] == ["Paste"]
    assert operations == ["lookup", "write", "lookup"]
    assert (receipt.created, receipt.updated, receipt.skipped) == (1, 0, 1)
    assert len(receipt.errors) == 1
    assert "field larger than field limit" in receipt.errors[0]


def _import_parts(directory, reader, batches, *, count_changes=False):
    """Close the connection after each call and check the final persisted titles."""
    directory.mkdir()
    config = Config(data_dir=str(directory))
    totals = IngestResult()
    for index, batch in enumerate(batches):
        path = directory / f"part-{index}.csv"
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["title", "content"])
            writer.writerows(batch)
        with closing(Store(config)) as store:
            if count_changes:
                store.conn.execute("PRAGMA count_changes = ON")
            receipt = run_adapter(reader, store, path=str(path))
            if count_changes:
                assert store.conn.execute("PRAGMA count_changes").fetchone()[0] == 1
        totals.created += receipt.created
        totals.updated += receipt.updated
        totals.skipped += receipt.skipped
        totals.errors.extend(receipt.errors)
        totals.warnings.extend(receipt.warnings)
        if receipt.errors:
            break
    with closing(Store(config)) as reopened:
        return totals, sorted(node["title"] for node in reopened.all_nodes())


@pytest.mark.parametrize("seed", range(10))
def test_csv_matches_reopened_stages(tmp_path, seed):
    template = Path(__file__).resolve().parents[1] / "examples" / "adapter-template"
    reader = runpy.run_path(str(template / "kindex_adapter_csv.py"))["adapter"]
    valid = [("Paste", "leaf"), ("Stem", 'two, "parts"\nnext line'), ("Root", "sprout 🌱")]
    random.Random(seed).shuffle(valid)
    malformed = ("Grain", "x" * (csv.field_size_limit() + 1))
    for order, rows in enumerate((valid, valid[::-1])):
        prefix = [*rows, rows[0], rows[-1]]
        for first in (True, False):
            sequence = [malformed, *prefix] if first else [*prefix, malformed, ("Late", "seed")]
            completed = [] if first else prefix
            titles = {title for title, _ in completed}
            expected = IngestResult(
                created=len(titles), skipped=len(completed) - len(titles),
                errors=[f"csv: Error: field larger than field limit ({csv.field_size_limit()})"],
            )
            combined = _import_parts(tmp_path / f"single-{order}-{first}", reader, [sequence])
            staged = _import_parts(
                tmp_path / f"staged-{order}-{first}", reader, [[row] for row in sequence]
            )
            assert combined == staged == (expected, sorted(titles))


def test_csv_receipt_with_sqlite_change_counts(tmp_path):
    template = Path(__file__).resolve().parents[1] / "examples" / "adapter-template"
    reader = runpy.run_path(str(template / "kindex_adapter_csv.py"))["adapter"]
    rows = [("Paste", "leaf"), ("Paste", "leaf"), ("Grain", "x" * (csv.field_size_limit() + 1))]
    staged = _import_parts(tmp_path / "staged", reader, [[row] for row in rows], count_changes=True)
    combined = _import_parts(tmp_path / "combined", reader, [rows], count_changes=True)
    expected = IngestResult(
        created=1, skipped=1,
        errors=[f"csv: Error: field larger than field limit ({csv.field_size_limit()})"],
    )
    assert staged == (expected, ["Paste"])
    assert combined == staged


@pytest.mark.parametrize("reuse_first", [False, True], ids=["new-total", "first-receipt"])
def test_split_csv_keeps_totals_across_completed_files(tmp_path, reuse_first):
    template = Path(__file__).resolve().parents[1] / "examples" / "adapter-template"
    reader = runpy.run_path(str(template / "kindex_adapter_csv.py"))["CSVAdapter"]

    class SplitCSV(reader):
        def ingest(self, store, *, paths, **kwargs):
            if reuse_first:
                totals = super().ingest(store, path=str(paths[0]), **kwargs)
                paths = paths[1:]
            else:
                totals = IngestResult()
            for path in paths:
                result = super().ingest(store, path=str(path), **kwargs)
                totals.created += result.created
                totals.skipped += result.skipped
            return totals

    batches = [
        [("Paste", "leaf"), ("Paste", "leaf")],
        [("Root", "stem")],
        [("Paste", "leaf"), ("Grain", "x" * (csv.field_size_limit() + 1))],
    ]
    staged = _import_parts(tmp_path / "staged", reader(), batches)
    expected = IngestResult(
        created=2, skipped=2,
        errors=[f"csv: Error: field larger than field limit ({csv.field_size_limit()})"],
    )
    assert staged == (expected, ["Paste", "Root"])
    paths = sorted((tmp_path / "staged").glob("part-*.csv"))
    config = Config(data_dir=str(tmp_path / "combined"))
    with closing(Store(config)) as store:
        result = run_adapter(SplitCSV(), store, paths=paths)
    with closing(Store(config)) as reopened:
        assert sorted(node["title"] for node in reopened.all_nodes()) == staged[1]
    assert result == expected


def _committed_titles(store):
    """Read through a separate connection so pending writes cannot count."""
    with closing(sqlite3.connect(store.db_path.as_uri() + "?mode=ro", uri=True)) as db:
        return {title for (title,) in db.execute("SELECT title FROM nodes")}


def test_csv_skips_a_preexisting_title_from_another_source(tmp_path):
    template = Path(__file__).resolve().parents[1] / "examples" / "adapter-template"
    reader = runpy.run_path(str(template / "kindex_adapter_csv.py"))["adapter"]
    path = tmp_path / "rows.csv"
    oversized = "x" * (csv.field_size_limit() + 1)
    path.write_text(f"title,content\nPaste,leaf\nGrain,{oversized}\n", encoding="utf-8")
    with closing(Store(Config(data_dir=str(tmp_path / "target")))) as store:
        store.add_node("Paste", "original", node_id="csv-paste")
        receipt = run_adapter(reader, store, path=str(path))
        assert _committed_titles(store) == {"Paste"}
        assert store.peek_node("csv-paste")["content"] == "original"
    assert receipt == IngestResult(
        skipped=1, errors=[f"csv: Error: field larger than field limit ({csv.field_size_limit()})"]
    )


def test_csv_validation_before_writing_has_no_creations(tmp_path):
    class ValidatingCSV:
        meta = AdapterMeta(name="validate", description="Validate all rows before saving")

        def is_available(self):
            return True

        def ingest(self, store, *, path, **kwargs):
            result = IngestResult()
            pending = []
            with path.open(newline="", encoding="utf-8") as stream:
                for row in csv.DictReader(stream):
                    if not store.get_node(row["title"]):
                        pending.append(row)
                        result.created += 1
            for row in pending:
                store.add_node(row["title"], row["content"], node_id=row["title"])
            return result

    path = tmp_path / "validate.csv"
    oversized = "x" * (csv.field_size_limit() + 1)
    path.write_text(f"title,content\nPaste,leaf\nGrain,{oversized}\n", encoding="utf-8")
    with closing(Store(Config(data_dir=str(tmp_path / "target")))) as store:
        receipt = run_adapter(ValidatingCSV(), store, path=path)
        assert _committed_titles(store) == set()
    assert receipt == IngestResult(
        errors=[f"validate: Error: field larger than field limit ({csv.field_size_limit()})"]
    )


@pytest.mark.parametrize("count_changes", [False, True])
def test_partial_receipt_counts_only_finished_adds_and_updates(tmp_path, count_changes):
    class EditingCSV:
        meta = AdapterMeta(name="edit", description="Save validated rows")

        def is_available(self):
            return True

        def ingest(self, store, *, path, **kwargs):
            progress = IngestResult()
            with path.open(newline="", encoding="utf-8") as stream:
                for row in csv.DictReader(stream):
                    title = row["title"]
                    if store.get_node(title):
                        progress.updated += 1
                        store.update_node(title, content=str(int(row["value"])))
                    else:
                        progress.created += 1
                        store.add_node(title, str(int(row["value"])), node_id=title)
            return progress

    path = tmp_path / "numbers.csv"
    path.write_text("title,value\nPaste,1\nPaste,2\nRoot,3\nRoot,\n", encoding="utf-8")
    with closing(Store(Config(data_dir=str(tmp_path / "target")))) as store:
        if count_changes:
            store.conn.execute("PRAGMA count_changes = ON")
        receipt = run_adapter(EditingCSV(), store, path=path)
        assert _committed_titles(store) == {"Paste", "Root"}
        assert store.peek_node("Paste")["content"] == "2"
        assert store.peek_node("Root")["content"] == "3"
    assert (receipt.created, receipt.updated, receipt.skipped) == (2, 1, 0)
    assert len(receipt.errors) == 1
    assert receipt.errors[0].startswith("edit: ValueError: invalid literal for int")


@pytest.mark.parametrize("seed", range(10))
def test_csv_interrupted_batches_match_committed_titles(tmp_path, seed):
    template = Path(__file__).resolve().parents[1] / "examples" / "adapter-template"
    reader = runpy.run_path(str(template / "kindex_adapter_csv.py"))["CSVAdapter"]

    class CollectedCSV(reader):
        def ingest(self, store, *, paths, **kwargs):
            receipts = []
            for path in paths:
                receipts.append(super().ingest(store, path=str(path), **kwargs))
            return IngestResult(
                created=sum(r.created for r in receipts),
                skipped=sum(r.skipped for r in receipts),
            )

    titles = random.Random(seed).sample(["Paste", "Root", "Stem", "Bud"], 2)
    invalid = ("Grain", "x" * (csv.field_size_limit() + 1))
    paths = [tmp_path / "one.csv", tmp_path / "two.csv"]
    for order, (a, b) in enumerate((titles, titles[::-1])):
        for first in (False, True):
            prefix = [(a, "leaf"), (a, "leaf")]
            suffix = [(b, "stem"), (a, "leaf")]
            batches = ([invalid, *prefix], suffix) if first else (prefix, [*suffix, invalid])
            for path, rows in zip(paths, batches):
                with path.open("w", newline="", encoding="utf-8") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["title", "content"])
                    writer.writerows(rows)

            completed = [] if first else prefix + suffix
            expected = {title for title, _ in completed}
            error = f"csv: Error: field larger than field limit ({csv.field_size_limit()})"
            for staged in (True, False):
                target = tmp_path / f"{order}-{first}-{staged}"
                with closing(Store(Config(data_dir=str(target)))) as store:
                    assert store.all_nodes() == []
                    if staged:
                        parts = []
                        for path in paths:
                            part = run_adapter(reader(), store, path=str(path))
                            parts.append(part)
                            if part.errors:
                                break
                    else:
                        parts = [run_adapter(CollectedCSV(), store, paths=paths)]
                    assert _committed_titles(store) == expected
                assert sum(r.created for r in parts) == len(expected)
                assert sum(r.updated for r in parts) == 0
                assert sum(r.skipped for r in parts) == len(completed) - len(expected)
                assert [message for r in parts for message in r.errors] == [error]
