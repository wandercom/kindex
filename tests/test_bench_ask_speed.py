import hashlib
import io
import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]), *sys.path]):
    from scripts import bench_ask_speed as bench


class TestAskSpeed(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.locomo = self.root / "input.json"

    def write_input(self, color, include_ten=False):
        conv = {
            "session_3": [{"speaker": "A", "text": color}],
            "session_1": [{"speaker": "A", "text": "green"}],
        }
        if include_ten:
            conv["session_10"] = [{"speaker": "A", "text": "blue"}]
            conv["session_3_date_time"] = "2025-01-03"
        qa = [{"question": "First color?"}, {"question": "Last color?"}]
        self.locomo.write_text(json.dumps([{"conversation": conv, "qa": qa}]))

    def test_numeric_digest_order_and_date_metadata(self):
        self.write_input("green", include_ten=True)
        out = self.root / "sessions"
        _, digest = bench.conversation_files(self.locomo, 0, out)
        files = sorted(out.iterdir())
        self.assertEqual([p.name for p in files], ["session_001.json", "session_003.json", "session_010.json"])
        records = [json.loads(p.read_text()) for p in files]
        self.assertEqual(records[1]["date"], "2025-01-03")
        expected = hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()
        self.assertEqual(digest, expected)

    def test_ingestion_order_across_four_digit_boundary(self):
        conv = {f"session_{n}": [{"speaker": "A", "text": "green"}] for n in (1, 999, 1000)}
        qa = [{"question": "First color?"}, {"question": "Last color?"}]
        self.locomo.write_text(json.dumps([{"conversation": conv, "qa": qa}]))
        out = self.root / "sessions"
        bench.conversation_files(self.locomo, 0, out)
        ids = [json.loads(p.read_text())["id"] for p in sorted(out.rglob("*.json"))]
        self.assertEqual(ids, ["session_1", "session_999", "session_1000"])

    def test_long_session_id_preserved_without_overlong_filenames(self):
        long_id = "session_" + "9" * 243
        conv = {key: [{"speaker": "A", "text": "green"}] for key in (long_id, "session_1")}
        qa = [{"question": "First color?"}, {"question": "Last color?"}]
        self.locomo.write_text(json.dumps([{"conversation": conv, "qa": qa}]))
        out = self.root / "sessions"
        questions, digest = bench.conversation_files(self.locomo, 0, out)
        records = [json.loads(p.read_text()) for p in sorted(out.glob("*.json"))]
        self.assertEqual([r["id"] for r in records], ["session_1", long_id])
        self.assertEqual(len(questions), 2)
        self.assertEqual(digest, hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest())

    def test_fractional_model_usage_per_question(self):
        self.check_fractional_usage({"calls": 0, "tokens_in": 0, "tokens_out": 0})

    def test_fractional_model_usage_after_digest(self):
        self.check_fractional_usage({"calls": 2, "tokens_in": 11, "tokens_out": 5})

    def check_fractional_usage(self, digest):
        self.write_input("red")

        def run_kin(src, args, env):
            if args[0] == "ingest":
                Path(args[args.index("--data-dir") + 1]).mkdir()
            return 0.1, subprocess.CompletedProcess(args, 0, "")

        def ask(src, args, env):
            answer = "green" if args[-1] == "First color?" else "showing search results"
            return 0.1, 0.2, answer, 0, ""

        argv = ["bench", "--old-src", ".", "--new-src", ".", "--locomo", str(self.locomo)]
        timings = json.dumps({"seconds": [0.1, 0.2], "chars": [10, 20]})
        totals = {"calls": 1, "tokens_in": 7, "tokens_out": 3}
        new_ledger = {k: totals[k] + digest[k] for k in totals}
        with (
            patch.object(sys, "argv", argv),
            patch.object(sys, "stdout", new_callable=io.StringIO) as output,
            patch.object(bench, "revision", return_value="test"),
            patch.object(bench, "kin", side_effect=run_kin),
            patch.object(bench, "kin_tty", side_effect=ask),
            patch.object(bench, "ledger_tokens", side_effect=[digest, totals, new_ledger]),
            patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 0, timings)),
        ):
            bench.main()

        report = json.loads(output.getvalue())
        self.assertEqual(report["digest_new"]["model"], digest)
        results = report["kin_ask"]
        for tree in ("old", "new"):
            with self.subTest(tree=tree):
                result = results[tree]
                self.assertEqual(result["answered"], 1)
                self.assertEqual([f["question"] for f in result["failed"]], ["Last color?"])
                self.assertEqual(result["model"], totals)
                self.assertTrue(all(type(v) is int for v in result["model"].values()))
                self.assertEqual(result["per_question"], {"calls": 0.5, "tokens_in": 3.5, "tokens_out": 1.5})

    def test_report_includes_session_after_gap(self):
        def ingest(src, args, env):
            self.assertIn("--limit", args)
            self.assertEqual(args[args.index("--limit") + 1], "0")
            directory = Path(args[args.index("--directory") + 1])
            files = sorted(directory.iterdir())
            self.assertEqual([p.name for p in files], ["session_001.json", "session_003.json"])
            self.assertEqual([json.loads(p.read_text())["id"] for p in files], ["session_1", "session_3"])
            Path(args[args.index("--data-dir") + 1]).mkdir()
            return 0.1, subprocess.CompletedProcess(args, 0)

        argv = ["bench", "--old-src", ".", "--new-src", ".", "--locomo", str(self.locomo), "--no-llm"]
        timings = json.dumps({"seconds": [0.1, 0.2], "chars": [10, 20]})
        digests = []
        for color in ("green", "red"):
            self.write_input(color)
            with (
                patch.object(sys, "argv", argv),
                patch.object(sys, "stdout", new_callable=io.StringIO) as output,
                patch.object(bench, "revision", return_value="test"),
                patch.object(bench, "kin", side_effect=ingest),
                patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 0, timings)),
            ):
                bench.main()
            workload = json.loads(output.getvalue())["workload"]
            self.assertEqual(workload["sessions"], 2)
            self.assertEqual(workload["questions"], 2)
            digests.append(workload["sha256"])
        self.assertNotEqual(*digests)

    def test_whitespace_only_final_session_is_excluded_from_workload(self):
        conv = {f"session_{n}": [{"speaker": "A", "text": "green"}] for n in range(1, 102, 2)}
        conv["session_101"][0]["text"] = "   "
        self.locomo.write_text(json.dumps([{"conversation": conv, "qa": [{"question": "Last color?"}]}]))
        out = self.root / "sessions"
        _, digest = bench.conversation_files(self.locomo, 0, out)
        records = [json.loads(p.read_text()) for p in sorted(out.iterdir())]
        self.assertEqual(len(records), 50)
        self.assertEqual([r["id"] for r in records], [f"session_{n}" for n in range(1, 100, 2)])
        self.assertEqual(digest, hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest())

    def test_all_sparse_sessions_reach_both_benchmark_stores(self):
        conv = {f"session_{n}": [{"speaker": "A", "text": f"Color {n}"}] for n in range(1, 102, 2)}
        qa = [{"question": "Last color?"}]
        self.locomo.write_text(json.dumps([{"conversation": conv, "qa": qa}]))
        src = str(Path(__file__).resolve().parents[1] / "src")
        argv = ["bench", "--old-src", src, "--new-src", src, "--locomo", str(self.locomo), "--no-llm"]

        # Inspect each copy where the MCP timing driver would open it, after real CLI ingestion.
        run = subprocess.run
        inspected = set()

        def inspect_store(cmd, **kwargs):
            if cmd[1:3] != ["-c", bench.MCP_DRIVER]:
                # Keep CLI project discovery outside the invoking Git worktree.
                return run(cmd, cwd=self.root, **kwargs)
            inspected.add(Path(cmd[3]).name)
            with closing(sqlite3.connect(Path(cmd[3]) / "kindex.db")) as db:
                rows = db.execute("SELECT extra FROM nodes")
                ids = {json.loads(row[0]).get("conversation_id") for row in rows}
            ids.discard(None)
            self.assertIn("session_101", ids)
            self.assertEqual(ids, set(conv))
            return subprocess.CompletedProcess(cmd, 0, json.dumps({"seconds": [0.1], "chars": [10]}))

        with (
            patch.object(sys, "argv", argv),
            patch.object(sys, "stdout", new_callable=io.StringIO) as output,
            patch.object(bench, "revision", return_value="test"),
            patch.object(tempfile, "tempdir", str(self.root)),
            patch.object(subprocess, "run", side_effect=inspect_store),
        ):
            bench.main()
        self.assertEqual(inspected, {"store-old", "store-new"})
        self.assertEqual(json.loads(output.getvalue())["workload"]["sessions"], len(conv))
