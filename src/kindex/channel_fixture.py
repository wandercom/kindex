"""Disposable metadata lifecycle and projection fixture.

This standalone reference never opens a Kindex graph, accesses a provider,
authenticates a principal or changes an actual membership/permission.
"""
from __future__ import annotations

import json
import re
import sys
from typing import Any

CLOCK = "2026-12-25T12:00:00.000Z"
MAX_LINE = 8192
MAX_RECORDS = 256
ACTORS = ["admin-a", "member-a", "member-b", "system-one"]
SCOPES = ["channel-a", "channel-b", "company-a", "personal-a", "repo-a"]
READ_SCOPES = {
    "admin-a": {"channel-a"},
    "member-a": {"channel-a"},
    "member-b": {"channel-b", "company-a"},
    "system-one": set(),
}
KINDS = {"channel", "topic", "decider"}
CLASSES = {"restricted", "company-shareable", "public"}
SCREENS = {"allow", "deny", "quarantine", "unknown"}
FIELDS = {
    "list": {"actor", "op", "scope"},
    "create": {"actor", "op", "scope", "kind", "id", "label", "sourceRef", "classification"},
    "rename": {"actor", "op", "scope", "id", "expectedVersion", "label"},
    "archive": {"actor", "op", "scope", "id", "expectedVersion"},
    "project": {"actor", "op", "scope", "id", "destination", "screen"},
}


def record(
    scope: str, kind: str, identity: str, source: str, classification: str = "restricted",
) -> dict[str, Any]:
    return {
        "scope": scope, "kind": kind, "id": identity, "label": identity,
        "sourceRef": source, "classification": classification, "version": 1, "active": True,
    }


def seed() -> dict[tuple[str, str], dict[str, Any]]:
    rows = [
        record("channel-a", "channel", "channel-meta-a", "source-a"),
        record("channel-a", "topic", "topic-a", "source-a"),
        record("channel-a", "decider", "decider-a", "source-a"),
        record("channel-b", "topic", "topic-b", "source-b"),
        record("company-a", "topic", "topic-company", "source-company", "public"),
    ]
    return {(row["scope"], row["id"]): row for row in rows}


def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("invalid fixture")
        result[key] = value
    return result


def response(
    line: int, op: str | None, status: str, rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "fixtureOnly": True, "line": line, "op": op, "status": status,
        "records": [row.copy() for row in rows] if rows else [],
        "effects": {"external": 0, "authorityGranted": False, "secretReads": 0},
    }


def valid_text(value: Any) -> bool:
    return (
        isinstance(value, str) and 0 < len(value) <= 128
        # JSON escapes can introduce lone surrogates after strict UTF-8 decoding.
        and all(
            ord(char) >= 32 and ord(char) != 127 and not 0xD800 <= ord(char) <= 0xDFFF
            for char in value
        )
    )


def evaluate(
    rows: dict[tuple[str, str], dict[str, Any]], line: int, raw: bytes,
) -> dict[str, Any]:
    op = None
    try:
        if not raw or len(raw) > MAX_LINE:
            raise ValueError("invalid fixture")
        item = json.loads(raw.decode("utf-8", "strict"), object_pairs_hook=unique_object)
        if not isinstance(item, dict):
            raise TypeError("invalid fixture")
        candidate = item.get("op")
        if isinstance(candidate, str) and candidate in FIELDS:
            op = candidate
        if op is None or set(item) != FIELDS[op]:
            raise ValueError("invalid fixture")
        if not all(
            valid_text(value) for key, value in item.items() if key != "expectedVersion"
        ):
            raise ValueError("invalid fixture")
        if "expectedVersion" in item and (
            type(item["expectedVersion"]) is not int or not 1 <= item["expectedVersion"] <= 256
        ):
            raise ValueError("invalid fixture")
        if "id" in item and re.fullmatch(r"[a-z0-9-]{1,64}", item["id"]) is None:
            raise ValueError("invalid fixture")
        if op == "create" and (item["kind"] not in KINDS or item["classification"] not in CLASSES):
            raise ValueError("invalid fixture")
        if op == "project" and item["screen"] not in SCREENS:
            raise ValueError("invalid fixture")
    except (TypeError, ValueError, UnicodeError, RecursionError):
        return response(line, op, "invalid-input")

    actor, scope = item["actor"], item["scope"]
    permitted = READ_SCOPES.get(actor, set())
    if scope not in permitted:
        return response(line, op, "unavailable")
    if op == "list":
        return response(line, op, "ok", [
            row for key, row in sorted(rows.items()) if key[0] == scope and row["active"]
        ])
    key = (scope, item["id"])
    prior = rows.get(key)

    if op == "project":
        destination = item["destination"]
        if not prior or not prior["active"] or destination not in permitted:
            return response(line, op, "unavailable")
        # Only publicly shareable Company-origin metadata may leave its source
        # as a read-only reference. No metadata operation creates membership.
        if scope != destination and not (
            scope == "company-a" and prior["classification"] == "public"
        ):
            return response(line, op, "unavailable")
        if item["screen"] == "quarantine":
            return response(line, op, "quarantined")
        if item["screen"] != "allow":
            return response(line, op, "unavailable")
        return response(line, op, "ok", [prior])

    if actor != "admin-a" or scope != "channel-a":
        return response(line, op, "unavailable")
    if op == "create":
        if item["sourceRef"] != "source-a" or item["classification"] != "restricted":
            return response(line, op, "unavailable")
        if prior is not None or len(rows) >= MAX_RECORDS:
            return response(line, op, "conflict")
        row = record(scope, item["kind"], item["id"], item["sourceRef"], item["classification"])
        row["label"] = item["label"]
    else:
        if prior is None or not prior["active"]:
            return response(line, op, "unavailable")
        if item["expectedVersion"] != prior["version"] or prior["version"] >= 256:
            return response(line, op, "conflict")
        row = {**prior, "version": prior["version"] + 1}
        if op == "rename":
            row["label"] = item["label"]
        else:
            row["active"] = False
    rows[key] = row
    return response(line, op, "ok", [row])


def main() -> int:
    if sys.argv[1:] == ["--catalog"]:
        print(json.dumps({
            "fixtureOnly": True, "actors": ACTORS, "scopes": SCOPES, "clock": CLOCK,
        }, separators=(",", ":")))
        return 0
    if sys.argv[1:]:
        return 2
    rows = seed()
    line = 0
    while True:
        data = sys.stdin.buffer.readline(MAX_LINE + 2)
        if not data:
            break
        line += 1
        if not data.endswith(b"\n") and len(data) > MAX_LINE:
            while data and not data.endswith(b"\n"):
                data = sys.stdin.buffer.readline(MAX_LINE + 2)
            result = response(line, None, "invalid-input")
        else:
            terminator = b"\r\n" if data.endswith(b"\r\n") else b"\n"
            result = evaluate(rows, line, data.removesuffix(terminator))
        print(json.dumps(result, separators=(",", ":")), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
