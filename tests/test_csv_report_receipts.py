"""CSV report fields describe jobs that ran before the import."""

import csv
from contextlib import closing

import pytest

from kindex.adapters.base import AdapterMeta, IngestResult
from kindex.adapters.pipeline import IngestConfig, run_adapter
from kindex.config import Config
from kindex.store import Store


class CSVAdapter:
    meta = AdapterMeta(name="reports", description="Import numbered job summaries")

    def is_available(self):
        return True

    def ingest(self, store, *, path, limit=None, **kwargs):
        imported = duplicates = 0
        with path.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            rows = enumerate(reader, start=1) if limit is None else zip(range(1, limit + 1), reader)
            for i, row in rows:
                node_id = f"report-{row['title']}-{i}"
                if store.get_node(node_id):
                    duplicates += 1
                    continue
                created = int(row["created"])
                skipped = int(row["skipped"])
                failed = int(row["failed"])
                store.add_node(
                    row["title"], node_id=node_id, prov_activity="csv-ingest",
                    extra={"created": created, "skipped": skipped, "failed": failed},
                )
                imported += 1
        return IngestResult(created=imported, skipped=duplicates)


@pytest.mark.parametrize("limit", [None, 1])
@pytest.mark.parametrize("check_references", [False, True])
def test_first_malformed_report_has_no_completed_rows(tmp_path, limit, check_references):
    class ValidatedReport(CSVAdapter):
        def ingest(self, store, **kwargs):
            if not store.get_node("project") or not store.get_node("job"):
                raise ValueError("Missing report references")
            return super().ingest(store, **kwargs)

    path = tmp_path / "report.csv"
    path.write_text("title,created,skipped,failed\nBatch,0,2,\n", encoding="utf-8")
    with closing(Store(Config(data_dir=str(tmp_path / "target")))) as store:
        if check_references:
            store.add_node("Project", node_id="project")
            store.add_node("Job", node_id="job")
        adapter = ValidatedReport() if check_references else CSVAdapter()
        receipt = run_adapter(adapter, store, IngestConfig(limit=limit), path=path)
        expected = {"Project", "Job"} if check_references else set()
        assert {node["title"] for node in store.all_nodes()} == expected
    assert (receipt.created, receipt.updated, receipt.skipped) == (0, 0, 0)
    assert len(receipt.errors) == 1
    assert receipt.errors[0].startswith("reports: ValueError: invalid literal for int")


@pytest.mark.parametrize("first_batch", [False, True], ids=["wrapper", "previous-batch"])
def test_report_column_cannot_count_an_earlier_write_twice(tmp_path, first_batch):
    class IndexedReport(CSVAdapter):
        def ingest(self, store, *, path, **kwargs):
            if first_batch:
                result = super().ingest(store, path=summary, **kwargs)
            else:
                store.add_node("Summary", prov_activity="csv-ingest")
                result = IngestResult(created=1)
            batch = super().ingest(store, path=path, **kwargs)
            result.created += batch.created
            result.skipped += batch.skipped
            return result

    summary = tmp_path / "summary.csv"
    summary.write_text("title,created,skipped,failed\nSummary,1,2,0\n", encoding="utf-8")
    path = tmp_path / "report.csv"
    path.write_text("title,created,skipped,failed\nBatch,1,0,\n", encoding="utf-8")
    with closing(Store(Config(data_dir=str(tmp_path / "target")))) as store:
        receipt = run_adapter(IndexedReport(), store, path=path)
        assert [node["title"] for node in store.all_nodes()] == ["Summary"]
    assert (receipt.created, receipt.updated, receipt.skipped) == (1, 0, 0)
    assert len(receipt.errors) == 1
    assert receipt.errors[0].startswith("reports: ValueError: invalid literal for int")
