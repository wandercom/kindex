"""Exercise the source-only fixture with a request/reply pipe and batch input."""

import asyncio
import json
import random
import subprocess
import sys
import unittest
from pathlib import Path


# Ignore inherited PYTHONUNBUFFERED so the test exercises normal pipe buffering.
COMMAND = [sys.executable, "-E", str(Path(__file__).resolve().parents[1] / "src/kindex/channel_fixture.py")]


class ChannelPipeTest(unittest.IsolatedAsyncioTestCase):
    async def test_staged_matches_batch(self):
        for seed in range(10):
            with self.subTest(seed=seed):
                await self.check_session(random.Random(seed))

    async def check_session(self, rng):
        proc = await asyncio.create_subprocess_exec(
            *COMMAND, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        )
        requests = []
        replies = []

        async def request(op, **fields):
            item = {"actor": "admin-a", "op": op, "scope": "channel-a", **fields}
            requests.append(json.dumps(item).encode() + b"\n")
            proc.stdin.write(requests[-1])
            await asyncio.wait_for(proc.stdin.drain(), timeout=1)
            line = await asyncio.wait_for(proc.stdout.readline(), timeout=1)
            self.assertTrue(line.endswith(b"\n"))
            replies.append(line)
            result = json.loads(line)
            self.assertEqual(result["status"], "ok")
            return result["records"]

        try:
            row = rng.choice(await request("list"))
            label = f"Bird count {rng.randrange(1000)}"
            renamed, = await request(
                "rename", id=row["id"], expectedVersion=row["version"], label=label,
            )
            self.assertEqual(renamed["label"], label)
            self.assertEqual(renamed["version"], row["version"] + 1)
            await request("archive", id=row["id"], expectedVersion=renamed["version"])
            self.assertNotIn(row["id"], [r["id"] for r in await request("list")])
            proc.stdin.close()
            self.assertEqual(await asyncio.wait_for(proc.wait(), timeout=2), 0)
            self.assertEqual(await asyncio.wait_for(proc.stdout.read(), timeout=1), b"")
        finally:
            if proc.returncode is None:
                proc.kill()
                await asyncio.wait_for(proc.wait(), timeout=2)

        batch = subprocess.run(
            COMMAND, input=b"".join(requests), stdout=subprocess.PIPE, timeout=2, check=True,
        )
        self.assertEqual(b"".join(replies), batch.stdout)
