"""Read-only excerpts at exact byte limits, run by the CI test job's pytest step."""

import json
from contextlib import closing
from hashlib import sha256
from random import Random

import pytest

from kindex.config import Config, bound_root
from kindex.query_context import TrustedClientScope, open_query_store, prepare_query_context
from kindex.store import Store


def _span(body, literal):
    raw = literal.encode()
    start = body.encode().index(raw)
    return {"start_byte": start, "end_byte": start + len(raw), "sha256": sha256(raw).hexdigest()}


def _variable_bytes(body, literal):
    # The remainder of the escaped envelope costs the same for every span.
    return len(json.dumps([literal, _span(body, literal)], ensure_ascii=True))


def _check_document(path, title, description, excerpt, actions, *, smaller=None,
                    query="none", competing=False, former=None, backfill=None):
    project = str(path.parent.resolve())
    config = Config(data_dir=str(path), embedding={"provider": "none"}, llm={"enabled": False})
    config._project_path = path.parent
    with closing(Store(config, manage_project_storage=False)) as writer:
        node = writer.add_node(
            title, node_type="document", extra={"project_path": project}, queue_embedding=False,
            prov_when="2025-01-01T00:00:00Z",
            **({} if description is None else {"content": description}),
        )
        writer.verify_node(node, verified_by="fixture reviewer", prov_method="literal comparison",
                           verified_at="2025-01-02T00:00:00Z", valid_at="2025-01-01T00:00:00Z")

    body = description or ""
    source_hash = sha256(body.encode()).hexdigest()
    with closing(open_query_store(config)) as reader:
        def check(limit, literal, reason="budget"):
            # An omitted action and the literal action "none" must give the same baseline.
            first, second = [
                prepare_query_context(
                    reader, query=query, project_path=project, retrieval_max_bytes=limit,
                    client_scope=TrustedClientScope(mode="unscoped_only"),
                    evaluation_time="2030-01-02T12:00:00Z", **action,
                )
                for action in actions
            ]
            assert first == second
            result = first["retrieval"]
            candidate, = result["candidates"]
            assert candidate["node_id"] == node
            assert candidate["source_sha256"] == source_hash
            wire = result["text"].encode()
            assert len(wire) == result["utf8_bytes"] <= limit
            assert result["text_sha256"] == sha256(wire).hexdigest()
            if literal is None:
                assert first["status"] == "partial"
                assert wire == b"" and result["included"] == []
                omission, = result["omissions"]
                assert (omission["node_id"], omission["reason"]) == (node, reason)
                return

            assert wire, result["omissions"]
            if literal == body or (literal == excerpt and not competing):
                assert first["status"] == "prepared"
                assert result["omissions"] == []
            else:
                assert first["status"] == "partial"
                assert [item["reason"] for item in result["omissions"]] == ["budget"]
                if literal == backfill:
                    # Both earlier gap rules found the same oversized span.
                    assert result["omissions"][0]["count"] == 1
            entry, = json.loads(wire)["entries"]
            span = _span(body, literal)
            assert entry["text"] == literal
            assert entry["span"] == span
            assert {**entry["source"], "native_rank": entry["native_rank"]} == candidate
            assert result["included"] == [{
                **candidate, "evidence_id": None, "start_byte": span["start_byte"],
                "end_byte": span["end_byte"], "span_sha256": span["sha256"],
            }]
            return wire

        full = check(16384, body)
        whole = len(full)
        assert check(whole, body) == full
        if excerpt is None:
            check(whole - 1, None, "budget" if body else "no_literal_match")
            return
        check(whole - 1, excerpt)
        target = smaller or excerpt
        fixed = whole - _variable_bytes(body, body)
        fit = fixed + _variable_bytes(body, target)
        check(fit - 1, backfill)
        if backfill is not None:
            tight = fixed + _variable_bytes(body, backfill)
            assert len(check(tight, backfill)) == tight
            check(tight - 1, None)
        if former is not None:
            # A previously fitting tail must still yield its paragraph-local part.
            check(fixed + _variable_bytes(body, former), target)
        assert len(check(fit, target)) == fit
        return whole, fit


@pytest.mark.parametrize("seed", range(10))
def test_costume_paragraphs(tmp_path, seed):
    rng = Random(seed)
    actions = [{}, {"action": "none"}]
    separators = ["\u2028", "\u2029"]
    if seed % 2:
        actions.reverse()
        separators.reverse()

    with bound_root(tmp_path):
        sizes = []
        for separator in separators:
            body = "none" + separator * 2 + "x"
            sizes.append(_check_document(tmp_path / str(ord(separator)), "none", body, "none", actions))
        assert sizes[0] == sizes[1]
        whole, fit = sizes[0]
        assert fit == whole - 14

        other = ("\r", "\n", "\r\n", "\x85", "\u2028")[seed % 5]
        gap = "\u2029" + rng.choice(["", " \t", "\u00a0"]) + other
        reverse_gap = other + " \t" + "\u2029"
        prefix = "雪" * rng.randint(1, 12) + gap
        literal = '"none" café'
        tail = "fabric " * rng.randint(150, 300)
        _check_document(tmp_path / "mixed", '"none"', prefix + literal + reverse_gap + tail,
                        literal, actions)

        # Only the earlier Unicode whitespace rule reset the window after
        # the NBSP line. Test both old cuts, clipped at the gap after "none".
        lead = "é" * rng.randint(1, 8) + "\u2029\u2029"
        initial = "fold\n\u00a0\n"
        reset = len(initial.encode()) if seed % 2 else 0
        for name, head, cut in [("cut", lead, 768), ("spaced", initial + lead, 768 + reset)]:
            padded = "." * (cut - len(head.encode())) + "none"
            body = head + padded + "\u2029\u2029" + tail
            assert body.encode().index(b"none") == cut
            _check_document(tmp_path / name, "Wrap\n(none)", body, padded, actions, smaller="none")

        for name, description in [("missing", None), ("empty", ""), ("literal", "none"),
                                  ("single", "none\u2029x")]:
            _check_document(tmp_path / name, '"none"', description, None, actions)

        # The first U+2028 pair moves the paragraph start to byte 9. The
        # original cut at 768 must still stop at the next blank line and
        # compete by token overlap, then byte offset, with a later excerpt.
        query, suffix, competing = [
            ("none", "\u2029\u2029x", False),
            ("none", "\r\n\u2029x", False),
            ("none", "\n\nNONE\u2029\u2029x", True),
            ("none elm", "\n\nNONE ...\u2029\u2029x", True),
            ("none", "\n\nx", False),
        ][seed % 5]
        head = "abc\u2028\u2028"
        padded = "." * (768 - len(head.encode())) + query
        body = head + padded + suffix
        assert body.encode().index(query.encode()) == 768
        former = query + suffix if not suffix.startswith("\n\n") else None
        _check_document(tmp_path / "earlier", query, body, padded, actions,
                        smaller=query, query=query, competing=competing, former=former)

        # The paragraph cut at 775 splits the first "approved" but leaves
        # the second intact. Both windows score one, so byte 768 wins if it fits.
        repeated = "approved once, approved twice"
        body = "A\u2029\u2029" + "." * 761 + repeated
        assert body.encode()[768:797] == repeated.encode()
        whole, fit = _check_document(tmp_path / "repeated", "approved", body, repeated, actions,
                                     query="approved", backfill="d once, approved twice")
        # Escaping adds six bytes to the prefix and start_byte gains two digits.
        assert whole - fit == 772

        # Byte 773 is inside ß. Backing up to its UTF-8 boundary at 772
        # still splits the first word, even though both spellings fold alike.
        repeated = "Straße once, STRASSE twice"
        body = "A\u2029\n" + "." * 763 + repeated
        _check_document(tmp_path / "folded", "strasse", body, repeated, actions,
                        query="strasse", backfill="ße once, STRASSE twice")

        # With only one match the cut moves to the start of the word.
        # The earlier cut would merely prepend dots to that protected word.
        head = "A\u2029\u2029" + "." * (762 + seed % 6)
        _check_document(tmp_path / "protected", "approved", head + "approved once",
                        "approved once", actions, query="approved")
