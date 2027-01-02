#!/usr/bin/env python3
"""Times `kin ask`, MCP `ask`, conversation ingest and `kin digest`, for two
Kindex source trees on one LoCoMo conversation.

The conversation's sessions are written as conversation files and stored with
the new tree's `kin ingest conversations` (main has no equivalent); each tree
then works on its own copy of that store, and the new tree's copy is digested
first (`kin digest`, with its default settings), as it would be after a user
runs it once. MCP `ask` is timed in-process with no
model call (the new tool makes none unless answer=True). `kin ask` runs as a
command per question in a pseudo-terminal, as a user would run it, so its time
includes interpreter start-up and the provider's latency; the time to the
first printed text is reported too (a tree that streams shows it sooner). Search is
full-text only (no embedding provider is configured), the same for both.

  git worktree add ../kindex-main origin/main
  python scripts/bench_ask_speed.py --old-src ../kindex-main/src --new-src src \\
      --locomo locomo10.json --questions 20 --key-env OPENAI_API_KEY --out speed.json

The report gives the platform, the Python version, both trees' commits, the
workload's SHA-256, per-question timing distributions, and the model tokens
each side recorded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from fractions import Fraction
from pathlib import Path

MCP_DRIVER = r"""
import json, sys, time
from kindex.config import Config
from kindex.store import Store
import kindex.mcp_server as server
data_dir, questions = sys.argv[1], json.load(open(sys.argv[2]))
config = Config(data_dir=data_dir)
store = Store(config)
server._store, server._config = store, config
server.ask(questions[0])  # warm caches and imports
times, sizes = [], []
for question in questions:
    t0 = time.perf_counter()
    out = server.ask(question)
    times.append(time.perf_counter() - t0)
    sizes.append(len(out))
print(json.dumps({"seconds": times, "chars": sizes}))
"""


def summary(values: list[float], digits: int = 3) -> dict:
    values = sorted(values)
    n = len(values)
    p90 = values[min(n - 1, round(0.9 * (n - 1)))]
    mid = n // 2
    if n % 2:
        median = round(values[mid], digits)
    else:
        # A float midpoint can round onto a decimal tie before display rounding.
        midpoint = (Fraction(values[mid - 1]) + Fraction(values[mid])) / 2
        median = float(round(midpoint, digits))
    return {"n": n, "min": round(values[0], digits), "median": median,
            "p90": round(p90, digits), "max": round(values[-1], digits)}


def revision(src: Path) -> str:
    out = subprocess.run(["git", "-C", str(src), "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    return out.stdout.strip() or "unknown"


def conversation_files(locomo: Path, index: int, out: Path) -> tuple[list[dict], str]:
    item = json.loads(locomo.read_text())[index]
    conv = item["conversation"]
    out.mkdir(parents=True)
    written = []
    numbers = [match[1] for key in conv if (match := re.fullmatch(r"session_([1-9][0-9]*)", key))]
    # Canonical decimal strings sort numerically by length, then by digits.
    numbers.sort(key=lambda digits: (len(digits), digits))
    # Ingestion sorts filenames lexicographically. Use padded positions if
    # padded IDs would exceed the common 255-byte filename limit.
    width = max(3, len(numbers[-1])) if numbers else 3
    use_positions = width + len("session_.json") > 255
    if use_positions:
        width = max(3, len(str(len(numbers))))
    for position, n in enumerate(numbers, 1):
        record = {"id": f"session_{n}", "date": conv.get(f"session_{n}_date_time"),
                  "messages": [{"role": "user", "name": turn["speaker"], "content": turn["text"]}
                               for turn in conv[f"session_{n}"]]}
        # Ingestion stores no chunks when every message is blank.
        if not any(str(message["content"] or "").strip() for message in record["messages"]):
            continue
        suffix = str(position) if use_positions else n
        (out / f"session_{suffix.zfill(width)}.json").write_text(json.dumps(record))
        written.append(record)
    questions = [qa["question"] for qa in item["qa"] if qa.get("category") != 5]
    digest = hashlib.sha256(json.dumps(written, sort_keys=True).encode()).hexdigest()
    return questions, digest


def kin(src: Path, args: list[str], env: dict) -> tuple[float, subprocess.CompletedProcess]:
    env = {**env, "PYTHONPATH": str(src)}
    t0 = time.perf_counter()
    done = subprocess.run([sys.executable, "-m", "kindex.cli", *args], env=env, capture_output=True, text=True)
    return time.perf_counter() - t0, done


def kin_tty(src: Path, args: list[str], env: dict) -> tuple[float, float, str, int, str]:
    """`kin` run in a pseudo-terminal, as a person runs it: (seconds to the first
    printed text, seconds to the end, output, exit status, stderr). A tree that
    streams its answer shows text before it finishes."""
    import os as _os
    import pty
    import select

    master, slave = pty.openpty()
    err = tempfile.TemporaryFile()
    t0 = time.perf_counter()
    proc = subprocess.Popen([sys.executable, "-m", "kindex.cli", *args], env={**env, "PYTHONPATH": str(src)},
                            stdin=subprocess.DEVNULL, stdout=slave, stderr=err)
    _os.close(slave)
    first, chunks = None, []
    while True:
        ready, _, _ = select.select([master], [], [], 0.05)
        if ready:
            try:
                data = _os.read(master, 4096)
            except OSError:
                data = b""
            if not data:
                break
            chunks.append(data)
            if first is None and data.strip():
                first = time.perf_counter() - t0
        elif proc.poll() is not None:
            break
    proc.wait()
    _os.close(master)
    total = time.perf_counter() - t0
    err.seek(0)
    stderr = err.read().decode("utf-8", "replace")
    err.close()
    return ((first if first is not None else total), total, b"".join(chunks).decode("utf-8", "replace"),
            proc.returncode, stderr)


# What `kin ask` prints when it did not get an answer from the model.
FALLBACK_MARKERS = ("showing search results", "Answer failed", "No relevant knowledge found")


def ledger_tokens(data_dir: Path) -> dict:
    import yaml

    totals = {"calls": 0, "tokens_in": 0, "tokens_out": 0}
    path = data_dir / "budget.yaml"
    if not path.exists():
        return totals

    def walk(value):
        if isinstance(value, dict):
            if "tokens_in" in value:
                totals["calls"] += 1
                totals["tokens_in"] += int(value.get("tokens_in") or 0)
                totals["tokens_out"] += int(value.get("tokens_out") or 0)
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    walk(yaml.safe_load(path.read_text()))
    return totals


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--old-src", type=Path, required=True)
    ap.add_argument("--new-src", type=Path, required=True)
    ap.add_argument("--locomo", type=Path, required=True)
    ap.add_argument("--conversation", type=int, default=0)
    ap.add_argument("--questions", type=int, default=20)
    ap.add_argument("--model", default="gpt-6-luna")
    ap.add_argument("--key-env", default="OPENAI_API_KEY", help="environment variable holding the OpenAI key")
    ap.add_argument("--no-llm", action="store_true", help="skip `kin ask` and `kin digest`")
    ap.add_argument("--ask", default="{}", help="`ask:` settings for the new tree, as JSON (default: its defaults)")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    old, new = a.old_src.resolve(), a.new_src.resolve()
    report: dict = {
        "machine": {"system": platform.system(), "release": platform.release(), "machine": platform.machine(),
                    "cores": os.cpu_count(), "python": platform.python_version()},
        "commits": {"old": revision(old), "new": revision(new)},
    }
    with tempfile.TemporaryDirectory(prefix="kindex-speed-") as tmp:
        root = Path(tmp)
        questions, workload = conversation_files(a.locomo, a.conversation, root / "conversations")
        questions = questions[: a.questions]
        if not questions:
            raise SystemExit("no questions to benchmark after excluding category 5 and applying --questions")
        (root / "questions.json").write_text(json.dumps(questions))
        report["workload"] = {"locomo_conversation": a.conversation, "sha256": workload,
                              "sessions": len(list((root / "conversations").iterdir())),
                              "questions": len(questions),
                              "questions_sha256": hashlib.sha256(json.dumps(questions).encode()).hexdigest()}
        config = root / "kin.yaml"
        new_config = root / "kin-new.yaml"
        new_config.write_text(json.dumps({
            "llm": {"enabled": not a.no_llm, "provider": "openai", "model": a.model, "api_key_env": a.key_env},
            "budget": {"daily": 10000, "weekly": 10000, "monthly": 10000},
            "ask": json.loads(a.ask),
        }))
        report["ask_settings_new"] = json.loads(a.ask)
        config.write_text(json.dumps({
            "llm": {"enabled": not a.no_llm, "provider": "openai", "model": a.model, "api_key_env": a.key_env},
            # Kindex costs a model it has no price for at the highest known rate;
            # the cap must not cut the measurement short.
            "budget": {"daily": 10000, "weekly": 10000, "monthly": 10000},
        }))
        env = {k: v for k, v in os.environ.items() if not k.startswith("KIN")}
        env["HOME"] = str(root / "home")
        env["XDG_CONFIG_HOME"] = str(root / "home" / ".config")

        store = root / "store"
        seconds, done = kin(new, ["ingest", "conversations", "--limit", "0",
                                  "--directory", str(root / "conversations"),
                                  "--data-dir", str(store), "--config", str(config)], env)
        if done.returncode:
            raise SystemExit(f"ingest failed: {done.stderr[-2000:]}")
        report["ingest_new"] = {"seconds": round(seconds, 3)}
        copies = {}
        for name in ("old", "new"):
            copies[name] = root / f"store-{name}"
            shutil.copytree(store, copies[name])
        if not a.no_llm:
            seconds, done = kin(new, ["digest", "--data-dir", str(copies["new"]), "--config", str(new_config)], env)
            if done.returncode:
                raise SystemExit(f"digest failed: {done.stderr[-2000:]}")
            report["digest_new"] = {"seconds": round(seconds, 2), "output": done.stdout.strip()[-200:],
                                    "model": ledger_tokens(copies["new"])}
            digest_tokens = report["digest_new"]["model"]

        report["mcp_ask"] = {}
        for name, src in (("old", old), ("new", new)):
            done = subprocess.run([sys.executable, "-c", MCP_DRIVER, str(copies[name]), str(root / "questions.json")],
                                  env={**env, "PYTHONPATH": str(src)}, capture_output=True, text=True)
            if done.returncode:
                raise SystemExit(f"MCP ask ({name}) failed: {done.stderr[-2000:]}")
            measured = json.loads(done.stdout.strip().splitlines()[-1])
            report["mcp_ask"][name] = {"seconds": summary(measured["seconds"], 4),
                                       "output_chars": summary(measured["chars"], 0)}

        if not a.no_llm:
            report["kin_ask"] = {}
            # Alternate the trees per question so provider drift hits both alike.
            times: dict[str, list[float]] = {"old": [], "new": []}
            firsts: dict[str, list[float]] = {"old": [], "new": []}
            failed: dict[str, list[dict]] = {"old": [], "new": []}
            for question in questions:
                for name, src in (("old", old), ("new", new)):
                    first, seconds, out, code, stderr = kin_tty(
                        src, ["ask", "--data-dir", str(copies[name]), "--config",
                              str(new_config if name == "new" else config), "--", question], env)
                    # A failed command or a search-results fallback is not an answer: it is
                    # reported, not timed.
                    if code != 0 or not out.strip() or any(m in out + stderr for m in FALLBACK_MARKERS):
                        failed[name].append({"question": question, "exit": code, "stderr": stderr[-300:]})
                        continue
                    times[name].append(seconds)
                    firsts[name].append(first)
            for name in ("old", "new"):
                tokens = ledger_tokens(copies[name])
                if name == "new":  # the digest's calls are reported on their own
                    tokens = {k: tokens[k] - digest_tokens[k] for k in tokens}
                report["kin_ask"][name] = {"seconds": summary(times[name], 2) if times[name] else None,
                                           "first_text_seconds": summary(firsts[name], 2) if firsts[name] else None,
                                           "answered": len(times[name]), "failed": failed[name],
                                           "model": tokens,
                                           "per_question": {k: v / len(questions) for k, v in tokens.items()}}
    text = json.dumps(report, indent=2)
    print(text)
    if a.out:
        a.out.write_text(text + "\n")


if __name__ == "__main__":
    main()
