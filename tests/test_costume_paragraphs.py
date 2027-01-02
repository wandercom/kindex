"""Read-only excerpts at exact byte limits, run by the CI test job's pytest step."""

import json
from contextlib import closing, contextmanager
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


def _escaped_json(value):
    # Scope paths and literals are both part of the markup-safe wire format.
    wire = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return wire.translate(str.maketrans({"<": r"\u003c", ">": r"\u003e", "&": r"\u0026"}))


def _variable_bytes(body, literal):
    # The remainder of the escaped envelope costs the same for every span.
    return len(_escaped_json([literal, _span(body, literal)]))


def _check_spans(body, result, literals):
    candidate, = result["candidates"]
    entries = json.loads(result["text"])["entries"]
    included = []
    for entry, literal in zip(entries, literals, strict=True):
        span = _span(body, literal)
        assert entry["text"] == literal
        assert entry["span"] == span
        assert {**entry["source"], "native_rank": entry["native_rank"]} == candidate
        included.append({
            **candidate, "evidence_id": None, "start_byte": span["start_byte"],
            "end_byte": span["end_byte"], "span_sha256": span["sha256"],
        })
    assert result["included"] == included


@contextmanager
def _document(path, title, description, actions, query):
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
        def retrieve(limit):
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
            return first

        yield node, retrieve


def _check_document(path, title, description, excerpt, actions, *, smaller=None,
                    query="none", competing=False, former=None, backfill=None):
    body = description or ""
    with _document(path, title, description, actions, query) as (node, retrieve):
        def check(limit, literal, reason="budget"):
            first = retrieve(limit)
            result = first["retrieval"]
            wire = result["text"].encode()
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
            _check_spans(body, result, [literal])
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


def _check_pair(path, body, query, actions, left, right, *, one_byte_short,
                competing=False, former=None, spare=False):
    with _document(path, query, body, actions, query) as (_, retrieve):
        full = retrieve(16384)["retrieval"]
        envelope = json.loads(full["text"])
        whole, = envelope["entries"]
        _check_spans(body, full, [body])
        assert retrieve(full["utf8_bytes"])["retrieval"] == full

        # Retain the source metadata, scope and warning for the exact two-entry cost.
        def pair(first, second):
            entries = [
                {**whole, "text": literal, "span": _span(body, literal)}
                for literal in (first, second)
            ]
            return _escaped_json({**envelope, "entries": entries})

        expected = pair(left, right)
        fit = len(expected.encode())
        assert fit < full["utf8_bytes"]
        exact = retrieve(fit)
        result = exact["retrieval"]
        assert result["text"] == expected
        if former is not None:
            previous = len(pair(*former).encode())
            assert fit < previous < full["utf8_bytes"]
            assert retrieve(previous) == exact
        if competing:
            assert exact["status"] == "partial"
            assert [item["reason"] for item in result["omissions"]] == ["budget"]
        else:
            assert exact["status"] == "prepared" and not result["omissions"]
        _check_spans(body, result, [left, right])
        short = retrieve(fit - 1)
        assert short["status"] == "partial"
        assert [item["reason"] for item in short["retrieval"]["omissions"]] == ["budget"]
        _check_spans(body, short["retrieval"], one_byte_short)
        if spare:
            # The project path affects which envelope fits a fixed budget.
            for limit in (4096, 5400, full["utf8_bytes"] - 1):
                response = retrieve(limit)
                if limit >= full["utf8_bytes"]:
                    assert response["retrieval"] == full
                elif limit >= fit:
                    assert response == exact
                elif limit >= short["retrieval"]["utf8_bytes"]:
                    assert response == short
                else:
                    assert response["status"] == "partial"
                    assert [o["reason"] for o in response["retrieval"]["omissions"]] == ["budget"]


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

        # Each side already scores. The cut at 775 must not trap part of the
        # matching word in the left entry and exclude its complete occurrence.
        left = "alpha beta".ljust(766, ".")
        right = "omega gamma"
        body = "A\u2029\u2029" + left + right + "\n\n" + tail * 2
        assert body.encode()[773:778] == b"omega"
        _check_pair(tmp_path / "adjacent", body, "alpha beta omega gamma",
                    actions, left, right, one_byte_short=[left, "ega gamma"])

        # Keep byte 775 as the cut for every mixed pair, in both orders.
        # Vary where it falls inside the matching word.
        gap = other + "\u2029" if seed % 2 else "\u2029" + other
        prefix = "A" * (7 - len(gap.encode())) + gap
        split = 1 + seed % 4
        left = "alpha beta".ljust(768 - split, ".")
        body = prefix + left + right + "\n\n" + tail * 2
        assert body.encode()[775 - split:780 - split] == b"omega"
        _check_pair(tmp_path / "mixed-adjacent", body, "alpha beta omega gamma",
                    actions, left, right, one_byte_short=[left, right[split:]])

        # A single U+2029 or one inside an existing blank line leaves the
        # U+2028 windows unchanged. Seven extra dots would displace beta.
        gap = ("\n\n", "\n\u2029\n", "\n\nx\u2029")[seed % 3]
        body = "A\u2028\u2028" + "." * 768 + "alpha\n\nbeta" + gap + tail
        _check_pair(tmp_path / "unchanged", body, "alpha beta",
                    actions, "alpha", "beta", one_byte_short=["alpha"])

        # A new blank line elsewhere must not promote that same padded cut.
        body += "\u2029" + other + "end"
        _check_pair(tmp_path / "distant", body, "alpha beta",
                    actions, "alpha", "beta", one_byte_short=["alpha"])

        # Both cuts are 768 raw bytes. Escaping the seven bytes before
        # alpha costs extra, displacing beta if an unrelated U+2029
        # break promotes the earlier cut.
        prefix = "A\u2028\u2028" + "." * 761
        middle = "alpha".ljust(761, ".")
        suffix = "\n\nbeta\n\n" + tail * 2 + "\u2029" + other + "end"
        padding = ("é.....", "<......", "..雪..", "\t......", "🌿...")[seed % 5]
        left = middle + "." * 7
        body = prefix + padding + left + suffix
        assert body.encode()[768:780] == (padding + "alpha").encode()
        _check_pair(tmp_path / "distant-wide", body, "alpha beta",
                    actions, left, "beta", one_byte_short=[left])

        # Move the escaped text past the earlier end. Now byte 768 wins.
        earlier = "." * 7 + middle
        body = prefix + earlier + padding + suffix
        assert body.encode()[768:1536] == earlier.encode()
        _check_pair(tmp_path / "distant-cheaper", body, "alpha beta",
                    actions, earlier, "beta", one_byte_short=[earlier])

        # The higher-scoring right cut starts at 1536. The cheaper alpha
        # window overlaps it, so the earlier, costlier one is still needed.
        earlier = "é....." + middle
        right = ".....gamma beta"
        body = prefix + earlier + right + "\n\n" + tail * 2 + "\u2029" + other + "end"
        assert body.encode()[1536:1551] == right.encode()
        _check_pair(tmp_path / "distant-overlap", body, "alpha gamma beta",
                    actions, earlier, right, one_byte_short=[right])

        # The old cut at 768 also scores one but recovers a whole first
        # occurrence. The prefix expands under casefold before the split S.
        repeated = "ß..Straße once, STRASSE twice"
        body = "A\u2028\n" + "." * 763 + repeated + "\u2029\u2029x"
        assert body.encode()[772:774] == b"St"
        _check_document(tmp_path / "recovered", "strasse", body, repeated, actions,
                        query="strasse", backfill="traße once, STRASSE twice")

        # A lone U+2029 must also leave the earlier NEL cut at 768 available
        # ahead of the shorter match that starts just before byte 785.
        note = "note mentions omega"
        body = "a" * 13 + "\x85\x85" + "." * 751 + note + "\n\nend\u2029x"
        assert body.encode().index(note.encode()) == 768
        _check_document(tmp_path / "nel", "omega", body, note, actions,
                        query="omega", smaller="omega")

        # Escaped markup past the former cutoff costs more than the removed
        # paragraph prefix. Try a split word, a fixed cut, and a cut inside 雪.
        width, phrase = [
            (766, "omega"), (768, "omega"), (767, "雪粉"),
            (766, "omega gamma"), (764, "Straße"),
        ][seed % 5]
        left = "alpha".ljust(width, ".")
        right = phrase + "." * (1536 - 7 - width - len(phrase.encode()))
        body = "A\u2029\u2029" + left + right + "<>&<a><x>\n\n" + tail * 2
        raw = body.encode()
        assert raw[1536:1539] == b"<>&"
        former = raw[:768].decode(), raw[768:1536].decode()
        query = "alpha " + phrase.casefold()
        if phrase == "omega gamma":
            # The two-hit right window wins first and can use the old cut at 768.
            _check_pair(tmp_path / "escaped", body, query, actions,
                        raw[7:768].decode(), former[1], one_byte_short=[former[1]], former=former)
        else:
            _check_pair(tmp_path / "escaped", body, query, actions,
                        left, right, one_byte_short=[left], competing=True, former=former)

        if seed in (0, 1):
            # Both matches precede the only U+2029 break. The cut at 1536
            # ends with just the first letter of the second match.
            left = "alpha " + "elm " * 187 + "birch "
            body = "A\u2028\u2028" + "oak " * 192 + left + "blueberry\n\n" + "oak " * 500
            body += ("\u2028" if seed == 0 else "\u2029") * 2 + "end"
            assert body.encode()[775:1544] == (left + "blueberry").encode()
            _check_pair(tmp_path / "blueberry", body, "alpha blueberry", actions,
                        left, "blueberry", one_byte_short=[left], spare=True)

        if seed in (2, 3):
            left, right = ("alpha", "beta") if seed == 2 else ("<alpha>", "beta & silk")
            body = left + "\n\n" + right + "\n\n" + tail * 2
            _check_pair(tmp_path / "a&b" / "markup", body, "alpha beta", actions,
                        left, right, one_byte_short=[left])

        if seed in (6, 7):
            # The padded first paragraph fits alone, but only the cut at
            # byte 768 leaves enough room for the second match.
            head = "A\u2029" + ("\u2029" if seed == 6 else "\r\n")
            padded = "." * (768 - len(head.encode())) + "none"
            body = head + padded + "\n\ngold\n\n" + tail * 2
            assert body.encode()[768:778] == b"none\n\ngold"
            _check_pair(tmp_path / "gold", body, "none gold", actions,
                        "none", "gold", one_byte_short=[padded])

        if seed in (4, 5, 8, 9):
            # A legacy cut covers alpha and beta but splits crown. It must
            # not displace two fitting windows in an unchanged paragraph.
            # Vary whether the shared edge also falls within beta.
            split = seed < 6
            left = "." * 761 + ("alpha b" if split else "alpha  ")
            right = ("eta" if split else "beta").ljust(760, ".") + "crown..."
            suffix = "\n\n" + tail * 2 + "\u2029" + other + "end"
            body = "A\u2028\u2028" + left + right + suffix
            assert body.encode()[7:1543] == (left + right).encode()
            assert body.encode()[1535:1540] == b"crown"
            _check_pair(tmp_path / "crown", body, "alpha beta crown", actions,
                        left, right, one_byte_short=[left if split else right], spare=True)

            if split:
                # Escaped markup makes each current window too expensive.
                # The isolated legacy match must still be available here.
                middle = "alpha  " + "beta".ljust(761, ".")
                body = "A\u2028\u2028" + "<" * 761 + middle + ">" * 7 + suffix
                assert body.encode()[768:1536] == middle.encode()
                query = "alpha beta"
                with _document(tmp_path / "reserve", query, body, actions, query) as (_, retrieve):
                    full = retrieve(16384)["retrieval"]
                    _check_spans(body, full, [body])
                    assert retrieve(full["utf8_bytes"])["retrieval"] == full
                    fixed = full["utf8_bytes"] - _variable_bytes(body, body)
                    fit = fixed + _variable_bytes(body, middle)
                    result = retrieve(fit)["retrieval"]
                    assert result["utf8_bytes"] == fit
                    _check_spans(body, result, [middle])
                    short = retrieve(fit - 1)["retrieval"]
                    assert not short["text"] and not short["included"]
                    assert [o["reason"] for o in short["omissions"]] == ["budget"]
            else:
                # Both legacy windows now match oak, but their shared edge
                # at byte 1536 still breaks the only occurrence of crown.
                right = "oak".ljust(759, ".") + "crown oak"
                body = "A\u2028\u2028" + left + right + suffix
                assert body.encode()[1534:1543] == b"crown oak"
                _check_pair(tmp_path / "repeated-oak", body, "alpha oak crown", actions,
                            left, right, one_byte_short=[right], spare=True)
