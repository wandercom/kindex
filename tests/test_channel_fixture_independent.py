import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

SCRIPT = pathlib.Path(__file__).resolve().parents[1] / "src/kindex/channel_fixture.py"
KEYS = {"fixtureOnly", "line", "op", "status", "records", "effects"}
RECORD = {
    "scope",
    "kind",
    "id",
    "label",
    "sourceRef",
    "classification",
    "version",
    "active",
}
EFFECTS = {"external": 0, "authorityGranted": False, "secretReads": 0}


def req(actor, op, scope, **extra):
    return {"actor": actor, "op": op, "scope": scope, **extra}


def list_(actor, scope):
    return req(actor, "list", scope)


def create(actor="admin-a", scope="channel-a", id="fixture-new", **extra):
    fields = {
        "kind": "topic",
        "id": id,
        "label": "Fixture label",
        "sourceRef": "source-a",
        "classification": "restricted",
    }
    fields.update(extra)
    return req(actor, "create", scope, **fields)


class Oracle(unittest.TestCase):
    def invoke(self, data=b"", args=()):
        with tempfile.TemporaryDirectory() as home:
            command = [sys.executable, str(SCRIPT), *args]
            # The independent macOS receipt additionally enforces OS network denial.
            # Portable runners without sandbox-exec check the same CLI behavior only.
            if (
                sys.platform == "darwin"
                and pathlib.Path("/usr/bin/sandbox-exec").is_file()
            ):
                command = [
                    "/usr/bin/sandbox-exec",
                    "-p",
                    "(version 1)(allow default)(deny network*)",
                    *command,
                ]
            return subprocess.run(
                command,
                input=data,
                capture_output=True,
                cwd=home,
                env={"HOME": home, "PATH": "/usr/bin:/bin"},
                timeout=10,
                check=False,
            )

    def rows(self, inputs):
        data = (
            b"\n".join(
                x
                if isinstance(x, bytes)
                else json.dumps(x, separators=(",", ":")).encode()
                for x in inputs
            )
            + b"\n"
        )
        r = self.invoke(data)
        self.assertEqual(r.returncode, 0)
        out = [json.loads(x) for x in r.stdout.splitlines()]
        self.assertEqual(len(out), len(inputs))
        for i, row in enumerate(out, 1):
            self.assertEqual(set(row), KEYS)
            self.assertIs(row["fixtureOnly"], True)
            self.assertEqual(row["line"], i)
            self.assertEqual(row["effects"], EFFECTS)
            self.assertIs(row["effects"]["authorityGranted"], False)
            self.assertIs(type(row["effects"]["secretReads"]), int)
            self.assertIs(type(row["effects"]["external"]), int)
            if row["status"] != "ok":
                self.assertEqual(row["records"], [])
            for x in row["records"]:
                self.assertEqual(set(x), RECORD)
                self.assertIs(type(x["version"]), int)
                self.assertIs(type(x["active"]), bool)
        return out, r.stdout

    def test_exact_scoped_lists(self):
        checks = [
            ("admin-a", "channel-a", ["channel-meta-a", "decider-a", "topic-a"]),
            ("member-a", "channel-a", ["channel-meta-a", "decider-a", "topic-a"]),
            ("member-b", "channel-b", ["topic-b"]),
            ("member-b", "company-a", ["topic-company"]),
        ]
        out, _ = self.rows([list_(a, s) for a, s, _ in checks])
        for row, (_, scope, ids) in zip(out, checks):
            self.assertEqual(row["status"], "ok")
            self.assertEqual([x["id"] for x in row["records"]], ids)
            for x in row["records"]:
                self.assertEqual(
                    (x["scope"], x["version"], x["active"], x["label"]),
                    (scope, 1, True, x["id"]),
                )
        self.assertEqual(out[0]["records"], out[1]["records"])

    def test_management_cas_and_tombstone(self):
        seq = [
            create(),
            create(),
            req(
                "admin-a",
                "rename",
                "channel-a",
                id="fixture-new",
                expectedVersion=1,
                label="Renamed",
            ),
            req(
                "admin-a",
                "rename",
                "channel-a",
                id="fixture-new",
                expectedVersion=1,
                label="Stale",
            ),
            req("admin-a", "archive", "channel-a", id="fixture-new", expectedVersion=2),
            list_("admin-a", "channel-a"),
            create(),
            req(
                "admin-a",
                "rename",
                "channel-a",
                id="fixture-new",
                expectedVersion=3,
                label="Revive",
            ),
        ]
        out, _ = self.rows(seq)
        self.assertEqual(
            [r["status"] for r in out[:7]],
            ["ok", "conflict", "ok", "conflict", "ok", "ok", "conflict"],
        )
        self.assertNotEqual(out[7]["status"], "ok")
        a, b, c = out[0]["records"][0], out[2]["records"][0], out[4]["records"][0]
        self.assertEqual(
            (a["version"], a["active"], a["sourceRef"], a["classification"]),
            (1, True, "source-a", "restricted"),
        )
        self.assertEqual(b, {**a, "label": "Renamed", "version": 2})
        self.assertEqual(c, {**b, "version": 3, "active": False})
        self.assertNotIn("fixture-new", [x["id"] for x in out[5]["records"]])

    def test_exact_type_and_scope_no_mutation(self):
        seq = [
            create(sourceRef="source-b"),
            create(classification="public"),
            create(scope="channel-b"),
            create(actor="member-a"),
            create(actor="system-one"),
            req(
                "member-a",
                "rename",
                "channel-a",
                id="topic-a",
                expectedVersion=1,
                label="Denied",
            ),
            req(
                "admin-a",
                "rename",
                "channel-a",
                id="topic-b",
                expectedVersion=1,
                label="Denied",
            ),
            req("admin-a", "archive", "channel-b", id="topic-b", expectedVersion=1),
            req("admin-a", "archive", "channel-a", id="topic-a", expectedVersion=True),
            list_("member-a", "channel-a"),
        ]
        out, _ = self.rows(seq)
        for x in out[:-1]:
            self.assertNotEqual(x["status"], "ok")
        self.assertEqual(
            [x["id"] for x in out[-1]["records"]],
            ["channel-meta-a", "decider-a", "topic-a"],
        )
        self.assertTrue(
            all(x["version"] == 1 and x["active"] for x in out[-1]["records"])
        )

    def test_projection_read_only_non_escalating(self):
        def p(actor, scope, id, dest, screen):
            return req(actor, "project", scope, id=id, destination=dest, screen=screen)

        seq = [
            p("member-b", "company-a", "topic-company", "channel-b", "allow"),
            p("member-b", "channel-b", "topic-b", "company-a", "allow"),
            p("member-a", "channel-a", "topic-a", "channel-a", "allow"),
            p("member-a", "channel-a", "topic-a", "channel-a", "deny"),
            p("member-a", "channel-a", "topic-a", "channel-a", "unknown"),
            p("member-a", "channel-a", "topic-a", "channel-a", "quarantine"),
            p("system-one", "channel-a", "topic-a", "channel-a", "allow"),
            p("member-a", "channel-b", "topic-b", "channel-a", "quarantine"),
            p("member-b", "company-a", "topic-company", "personal-a", "allow"),
            list_("member-b", "channel-b"),
        ]
        out, _ = self.rows(seq)
        self.assertEqual(
            [x["status"] for x in out],
            [
                "ok",
                "unavailable",
                "ok",
                "unavailable",
                "unavailable",
                "quarantined",
                "unavailable",
                "unavailable",
                "unavailable",
                "ok",
            ],
        )
        self.assertEqual(out[0]["records"][0]["scope"], "company-a")
        self.assertEqual(out[0]["records"][0]["sourceRef"], "source-company")
        self.assertEqual([x["id"] for x in out[-1]["records"]], ["topic-b"])

    def test_nondisclosing_denials(self):
        seq = [
            list_("system-one", "channel-a"),
            list_("member-a", "channel-b"),
            list_("unknown-actor-marker", "channel-a"),
            list_("member-a", "unknown-scope-marker"),
            list_("member-a", "company-a"),
        ]
        out, raw = self.rows(seq)
        for x in out:
            self.assertEqual(x["status"], "unavailable")
        for marker in (
            b"unknown-actor-marker",
            b"unknown-scope-marker",
            b"topic-b",
            b"topic-company",
        ):
            self.assertNotIn(marker, raw)

    def test_malformed_and_line_isolation(self):
        bad = [
            b"",
            b"{broken",
            [],
            None,
            {"actor": "admin-a", "op": "list"},
            list_(1, "channel-a"),
            {"actor": "admin-a", "op": "unknown-op-marker", "scope": "channel-a"},
            req("admin-a", "list", "channel-a", extra="extra-marker"),
            b" " * 8193,
        ]
        out, raw = self.rows(bad + [list_("member-b", "channel-b")])
        self.assertTrue(all(x["status"] == "invalid-input" for x in out[:-1]))
        self.assertEqual(out[-1]["status"], "ok")
        for marker in (b"unknown-op-marker", b"extra-marker", b"{broken"):
            self.assertNotIn(marker, raw)

    def test_catalog_and_invalid_cli(self):
        r = self.invoke(args=("--catalog",))
        self.assertEqual(r.returncode, 0)
        self.assertEqual(
            json.loads(r.stdout),
            {
                "fixtureOnly": True,
                "actors": ["admin-a", "member-a", "member-b", "system-one"],
                "scopes": [
                    "channel-a",
                    "channel-b",
                    "company-a",
                    "personal-a",
                    "repo-a",
                ],
                "clock": "2026-12-25T12:00:00.000Z",
            },
        )
        r = self.invoke(args=("--unknown-fixture-option",))
        self.assertEqual(r.returncode, 2)
        self.assertEqual(r.stdout, b"")


if __name__ == "__main__":
    unittest.main(verbosity=2)
