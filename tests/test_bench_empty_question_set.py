import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]), *sys.path]):
    from scripts import bench_ask_speed as bench


class TestQuestionSelection(unittest.TestCase):
    def setUp(self):
        self.calls = []

    def run_benchmark(self, qa, *options):
        item = {
            "conversation": {"session_1": [{"speaker": "Ink", "text": "Blue tiles."}]},
            "qa": qa,
        }

        def run_kin(src, args, env):
            self.calls.append(args[0])
            if args[0] == "ingest":
                Path(args[args.index("--data-dir") + 1]).mkdir()
            return 0.1, subprocess.CompletedProcess(args, 0, stdout="")

        def run_mcp(args, **kwargs):
            questions = json.loads(Path(args[-1]).read_text())
            self.calls.append(("MCP", questions))
            if not questions:
                return subprocess.CompletedProcess(args, 1, stderr="no warm-up question")
            timings = json.dumps({"seconds": [0.1] * len(questions), "chars": [10] * len(questions)})
            return subprocess.CompletedProcess(args, 0, stdout=timings)

        with tempfile.TemporaryDirectory() as tmp:
            locomo = Path(tmp) / "fixture.json"
            locomo.write_text(json.dumps([item]))
            argv = ["bench", "--old-src", ".", "--new-src", ".", "--locomo", str(locomo), *options]
            with (
                patch.object(sys, "argv", argv),
                patch.object(sys, "stdout", new_callable=io.StringIO) as output,
                patch.object(bench, "revision", return_value="test"),
                patch.object(bench, "kin", side_effect=run_kin),
                patch.object(bench, "kin_tty", side_effect=AssertionError("unexpected kin ask")),
                patch.object(bench, "ledger_tokens", return_value={}),
                patch.object(subprocess, "run", side_effect=run_mcp),
            ):
                bench.main()
        return json.loads(output.getvalue())

    def check_empty_selection(self, category, *options):
        with self.assertRaises(SystemExit) as error:
            self.run_benchmark([{"question": "Which tiles?", "category": category}], *options)
        self.assertEqual(self.calls, [])
        self.assertRegex(error.exception.code, r"(?i)^no questions\b")

    def test_all_questions_excluded(self):
        self.check_empty_selection(5)

    def test_zero_question_limit_without_llm(self):
        self.check_empty_selection(1, "--questions", "0", "--no-llm")

    def test_one_remaining_question_is_timed_for_both_trees(self):
        qa = [
            {"question": "Which roof?", "category": 5},
            {"question": "Which tiles?", "category": 1},
            {"question": "Which color?", "category": 1},
        ]
        report = self.run_benchmark(qa, "--questions", "1", "--no-llm")
        self.assertEqual(self.calls, ["ingest", ("MCP", ["Which tiles?"]), ("MCP", ["Which tiles?"])])
        for tree in ("old", "new"):
            self.assertEqual(report["mcp_ask"][tree]["seconds"]["n"], 1)
