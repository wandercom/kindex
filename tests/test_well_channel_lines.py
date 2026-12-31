"""Exercise byte limits and well identity through the offline fixture's binary pipe."""

import asyncio
import json
import random
import subprocess
import sys
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "src/kindex/channel_fixture.py"
COMMAND = [sys.executable, "-E", str(SCRIPT)]
ADMIN = {"actor": "admin-a", "scope": "channel-a"}
EFFECTS = {"external": 0, "authorityGranted": False, "secretReads": 0}


def _create(identity, label):
    return dict(ADMIN, op="create", kind="topic", sourceRef="source-a",
                classification="restricted", label=label, id=identity)


def _payload(item, size=None):
    raw = json.dumps(item, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if size is not None:
        raw = raw[:-1].ljust(size - 1, b" ") + b"}"
        assert len(raw) == size
    return raw


def _session(seed):
    rng = random.Random(seed)
    lines, expected, wells = [], [], {}

    def send(item, status="ok", *, size=None, ending=b"\n"):
        lines.append(_payload(item, size) + ending)
        op = item["op"] if status != "invalid-input" else None
        records = []
        if status == "ok":
            if op == "create":
                fields = {k: v for k, v in item.items() if k not in ("actor", "op")}
                wells[item["id"]] = dict(fields, version=1, active=True)
            if op == "list":
                records = [wells[key] for key in sorted(wells)]
            else:
                records = [wells[item["id"]]]
        expected.append(dict(fixtureOnly=True, line=len(lines), op=op, status=status,
                             records=records, effects=EFFECTS))

    send(_create("well-high", "Round curb"), size=8192, ending=b"\r\n")
    send(_create("well-high", "Slate curb"), "conflict")
    # A different ID can share the label. Here the padded request comes second.
    send(_create("well-low", "Round curb"))
    send(_create("well-low", "Slate curb"), "conflict", size=8192, ending=b"\r\n")

    cases = [(n, ending, n <= 8192) for n in (8191, 8192, 8193)
             for ending in (b"\n", b"\r\n")]
    # Only the last CR belongs to CRLF. Other trailing whitespace counts.
    cases.extend([(8191, b"\r\r\n", True), (8192, b"\r\r\n", False),
                  (8192, b" \n", False), (32769, b"\r\n", False)])
    rng.shuffle(cases)
    for index, (size, ending, accepted) in enumerate(cases):
        identity = f"well-{index}"
        send(_create(identity, "Grès"), "ok" if accepted else "invalid-input",
             size=size, ending=ending)
        send(_create(identity, "Slate curb"), "conflict" if accepted else "ok")

    send(dict(ADMIN, op="list"))
    for identity in rng.sample(list(wells), len(wells)):
        send(dict(ADMIN, op="project", id=identity, destination="channel-a", screen="allow"))

    # Without LF a trailing CR is part of the payload, even at EOF.
    size, tail, status = [
        (8191, b"", "ok"), (8192, b"", "ok"), (8193, b"", "invalid-input"),
        (8191, b"\r", "ok"), (8192, b"\r", "invalid-input"),
    ][seed % 5]
    send(_create("well-last", "Grès"), status, size=size, ending=tail)
    return lines, expected


async def _staged(lines, options):
    proc = await asyncio.create_subprocess_exec(
        *COMMAND, stdin=subprocess.PIPE, stdout=subprocess.PIPE, **options,
    )
    replies = []
    try:
        for line in lines[:-1]:
            proc.stdin.write(line)
            await asyncio.wait_for(proc.stdin.drain(), timeout=2)
            reply = await asyncio.wait_for(proc.stdout.readline(), timeout=2)
            assert reply.endswith(b"\n")
            replies.append(reply)
        final, _ = await asyncio.wait_for(proc.communicate(lines[-1]), timeout=2)
        assert proc.returncode == 0
        return b"".join(replies) + final
    finally:
        if proc.returncode is None:
            proc.kill()
            await asyncio.wait_for(proc.wait(), timeout=2)


@pytest.mark.parametrize("seed", range(10))
def test_well_channel_lines(seed, tmp_path):
    options = {"cwd": tmp_path, "env": {"HOME": str(tmp_path)}}

    def batch(lines):
        return subprocess.run(COMMAND, input=b"".join(lines), stdout=subprocess.PIPE,
                              timeout=2, check=True, **options).stdout

    lines, expected = _session(seed)
    output = batch(lines)
    for raw, wanted in zip(output.splitlines(), expected, strict=True):
        reply = json.loads(raw)
        if wanted["op"] == "list":
            # Compare the complete well set independently of the built-in records.
            reply["records"] = [r for r in reply["records"] if r["id"].startswith("well-")]
        assert reply == wanted

    assert asyncio.run(_staged(lines, options)) == output
    for size, ending in [(8192, b"\n"), (8191, b"\r\n")]:
        control = _payload(_create("well-high", "Round curb"), size) + ending
        assert batch([control, *lines[1:]]) == output
