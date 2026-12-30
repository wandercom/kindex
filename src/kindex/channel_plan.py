"""Owner-local draft declarations; never a graph writer or authorization service."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import stat
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

SCOPES = ("personal", "repo", "company", "channel")
KINDS = ("channel", "topic", "decider")
CLASSES = ("restricted", "company-shareable", "public")
MAX_RECORDS = 256
MAX_VERSION = (1 << 53) - 1
MAX_BYTES = 262144
MANIFEST_NAME = "channel-plan.json"
LOCK_NAME = "channel-plan.lock"
FIELDS = {
    "scopeKind", "scopeId", "kind", "id", "label", "sourceRef",
    "classification", "version", "active",
}


class Refusal(ValueError):
    """Fixed draft-only refusal."""


class Parser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise Refusal("invalid draft request")


def require(predicate: bool) -> None:
    if not predicate:
        raise Refusal("invalid draft request")


def ident(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", value) is not None


def label(value: Any) -> bool:
    return (
        isinstance(value, str) and 0 < len(value) <= 128 and bool(value.strip())
        and all(32 <= ord(char) < 127 for char in value)
    )


def version(value: Any) -> bool:
    return type(value) is int and 1 <= value <= MAX_VERSION


def canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        require(key not in result)
        result[key] = value
    return result


def key(row: dict[str, Any]) -> tuple[str, str, str]:
    return (row["scopeKind"], row["scopeId"], row["id"])


def validate(manifest: Any) -> dict[str, Any]:
    require(isinstance(manifest, dict) and set(manifest) == {
        "schema", "status", "workspace", "generation", "records",
    })
    require(manifest["schema"] == "kindex-channel-plan/1" and manifest["status"] == "draft")
    require(ident(manifest["workspace"]) and version(manifest["generation"]))
    rows = manifest["records"]
    require(isinstance(rows, list) and len(rows) <= MAX_RECORDS)
    previous = None
    for row in rows:
        require(isinstance(row, dict) and set(row) == FIELDS)
        require(
            row["scopeKind"] in SCOPES and row["kind"] in KINDS and row["classification"] in CLASSES
            and all(ident(row[field]) for field in ("scopeId", "id", "sourceRef"))
            and label(row["label"]) and version(row["version"])
            and row["version"] <= manifest["generation"] and type(row["active"]) is bool
        )
        current = key(row)
        require(previous is None or previous < current)
        previous = current
    return manifest


def private_file(st: os.stat_result) -> bool:
    return (
        stat.S_ISREG(st.st_mode) and stat.S_IMODE(st.st_mode) == 0o600
        and st.st_uid == os.getuid() and st.st_nlink == 1
    )


def target(value: str) -> Path:
    path = Path(value)
    require(path.is_absolute() and path.name == MANIFEST_NAME)
    parent = path.parent
    require(parent.resolve(strict=True) == parent)
    st = parent.lstat()
    require(stat.S_ISDIR(st.st_mode) and st.st_uid == os.getuid() and stat.S_IMODE(st.st_mode) == 0o700)
    return path


def read(path: Path) -> dict[str, Any]:
    before = path.lstat()
    require(private_file(before) and 0 < before.st_size <= MAX_BYTES)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as stream:
        opened = os.fstat(stream.fileno())
        require(private_file(opened) and (opened.st_dev, opened.st_ino) == (before.st_dev, before.st_ino))
        data = stream.read(MAX_BYTES + 1)
        after = os.fstat(stream.fileno())
        require(len(data) <= MAX_BYTES and after.st_size == len(data))
        require((opened.st_mtime_ns, opened.st_size) == (after.st_mtime_ns, after.st_size))
    return validate(json.loads(data.decode("utf-8", "strict"), object_pairs_hook=unique_object))


@contextmanager
def locked(path: Path) -> Iterator[None]:
    lock = path.parent / LOCK_NAME
    flags = os.O_RDWR | os.O_NOFOLLOW
    try:
        fd = os.open(lock, flags)
    except FileNotFoundError:
        # Publish only a ready lock. A competing writer may win the name,
        # so cleanup must only ever unlink our temporary name.
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".channel-plan-lock-") as temp:
            candidate = os.fstat(temp.fileno())
            if stat.S_IMODE(candidate.st_mode) != 0o600:
                os.fchmod(temp.fileno(), 0o600)
            require(private_file(os.fstat(temp.fileno())))
            try:
                os.link(temp.name, lock)
            except FileExistsError:
                pass
        fd = os.open(lock, flags)
    try:
        require(private_file(os.fstat(fd)))
        fcntl.flock(fd, fcntl.LOCK_EX)
        opened = os.fstat(fd)
        current = lock.lstat()
        require(private_file(current) and (opened.st_dev, opened.st_ino) == (current.st_dev, current.st_ino))
        yield
    finally:
        os.close(fd)


def write(path: Path, manifest: dict[str, Any]) -> None:
    body = canonical(validate(manifest)) + b"\n"
    require(len(body) <= MAX_BYTES)
    fd, name = tempfile.mkstemp(prefix=".channel-plan-", dir=path.parent)
    temp = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            os.fchmod(stream.fileno(), 0o600)
            stream.write(body)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
        dir_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    finally:
        if temp.exists():
            temp.unlink()


def parser() -> Parser:
    p = Parser(description=__doc__)
    p.add_argument("--file", required=True)
    commands = p.add_subparsers(dest="command", required=True)
    init = commands.add_parser("init")
    init.add_argument("--workspace", required=True)
    listing = commands.add_parser("list")
    listing.add_argument("--include-archived", action="store_true")
    commands.add_parser("export")
    for name in ("create", "rename", "archive"):
        change = commands.add_parser(name)
        change.add_argument("--expected-generation", required=True, type=int)
        change.add_argument("--scope-kind", required=True, choices=SCOPES)
        change.add_argument("--scope-id", required=True)
        change.add_argument("--id", required=True)
        if name == "create":
            change.add_argument("--kind", required=True, choices=KINDS)
            change.add_argument("--source-ref", required=True)
            change.add_argument("--classification", required=True, choices=CLASSES)
        else:
            change.add_argument("--expected-version", required=True, type=int)
        if name != "archive":
            change.add_argument("--label", required=True)
    return p


def require_absent(path: Path) -> None:
    try:
        os.lstat(path)
    except FileNotFoundError:
        return
    raise Refusal("invalid draft request")


def mutate(path: Path, args: argparse.Namespace) -> dict[str, Any]:
    if args.command == "init":
        require(ident(args.workspace))
        require_absent(path)
    else:
        require(version(args.expected_generation) and ident(args.scope_id) and ident(args.id))
        if args.command != "archive":
            require(label(args.label))
        if args.command == "create":
            require(ident(args.source_ref))
        else:
            require(version(args.expected_version))
        # Deny malformed or unsafe files before introducing a writer lock.
        read(path)
    with locked(path):
        if args.command == "init":
            require_absent(path)
            manifest = {
                "schema": "kindex-channel-plan/1", "status": "draft",
                "workspace": args.workspace, "generation": 1, "records": [],
            }
        else:
            manifest = read(path)
            require(manifest["generation"] == args.expected_generation < MAX_VERSION)
            records = {key(row): row for row in manifest["records"]}
            identity = (args.scope_kind, args.scope_id, args.id)
            prior = records.get(identity)
            if args.command == "create":
                require(prior is None and len(records) < MAX_RECORDS)
                row = {
                    "scopeKind": args.scope_kind, "scopeId": args.scope_id,
                    "kind": args.kind, "id": args.id, "label": args.label,
                    "sourceRef": args.source_ref, "classification": args.classification,
                    "version": 1, "active": True,
                }
            else:
                require(prior is not None)
                assert prior is not None
                require(prior["active"] and prior["version"] == args.expected_version < MAX_VERSION)
                row = {**prior, "version": prior["version"] + 1}
                if args.command == "rename":
                    row["label"] = args.label
                else:
                    row["active"] = False
            records[identity] = row
            manifest["generation"] += 1
            manifest["records"] = [records[k] for k in sorted(records)]
        write(path, manifest)
    return manifest


def main() -> int:
    try:
        args = parser().parse_args()
        path = target(args.file)
        manifest = read(path) if args.command in ("list", "export") else mutate(path, args)
        digest = hashlib.sha256(canonical(manifest)).hexdigest()
        if args.command == "list" and not args.include_archived:
            manifest = {**manifest, "records": [row for row in manifest["records"] if row["active"]]}
        result = {
            "schema": "kindex-channel-plan-result/1", "status": "draft",
            "operation": args.command, "manifestDigest": digest, "manifest": manifest,
            "authority": "none", "graphEffects": 0, "externalEffects": 0,
        }
        print(json.dumps(result, separators=(",", ":")))
        return 0
    except (ValueError, OSError, TypeError, RecursionError):
        print("draft plan unavailable or invalid", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
