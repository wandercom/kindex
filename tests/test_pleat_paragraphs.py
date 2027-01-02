"""Folded figure notes must survive credential filtering."""

import json
import os
import random
import subprocess
import sys
from contextlib import ExitStack, closing
from http.cookies import SimpleCookie

import pytest
import yaml

from kindex.config import Config
from kindex.graph_transfer import export_record
from kindex.privacy import REDACTED, redact_text
from kindex.store import Store


@pytest.fixture
def notebooks(tmp_path):
    with ExitStack() as stack:
        books = []
        for name in ("first", "second"):
            store = stack.enter_context(closing(Store(Config(data_dir=str(tmp_path / name)))))
            notes = {label: f"{name} {label} folded inward" for label in ("disk", "rosette")}
            ids = {label: store.add_node(label, note) for label, note in notes.items()}
            books.append((store, ids, notes))
        yield books


def check_books(books):
    for store, ids, notes in books:
        for label, node_id in ids.items():
            assert store.get_node(node_id)["content"] == notes[label]
            assert store.get_node_by_title(label)["content"] == notes[label]
        for word in ("outward", "inward", "clockwise"):
            expected = {ids[label] for label, note in notes.items() if word in note.casefold()}
            assert {row["id"] for row in store.fts_search(word)} == expected
        visible = set(ids.values())
        records = [
            export_record(node, store.edges_from(node["id"]), visible, public=False)
            for node in store.all_nodes()
        ]
        assert {row["title"]: row["content"] for row in records} == notes


@pytest.mark.parametrize("label,note", [
    ("disk", "Cookie:\n\ndisk pleated outward"),
    ("disk", "Cookie:\n\n\u00a0disk pleated outward"),
    ("disk", "Cookie.\n\n\u00a0disk pleated outward"),
    ("disk", 'Cookie:\n\n"Outward":\n- "disk pleated along the rim"'),
    ("disk", 'Cookie.\n\n"Outward":\n- "disk pleated along the rim"'),
    ("rosette", "Cookie:\r\n\r\n  - 'rosette folded clockwise'"),
    ("disk", 'Cookie:\n\n"Outward":\n→ disk pleated along the rim'),
    ("disk", 'Cookie.\n\n"Outward":\n→ disk pleated along the rim'),
    ("rosette", "Cookie:\r\n\r\n'Clockwise':\r\n  ↳ rosette folded at the center"),
    ("rosette", "Cookie:\r\n\r\n'Clockwise':\r\n  ↳rosette folded at the center"),
    ("rosette", "Cookie:\r\n\r\n  [paper rosette] twisted clockwise [detail]"),
    ("rosette", "Cookie:\r\n\r\n'Clockwise':\r\n  • [rosette's center] twisted twice"),
    ("disk", "Cookie:\n\n  disk#2 pleated outward"),
    ("disk", 'Cookie:\n\n"Disk":\n> pleated outward'),
    ("disk", 'Cookie:\n\n"Disk":\n[pleated outward](#fold)'),
    ("rosette", "Cookie:\r\n\r\n'Rosette':\r\n> - [twisted clockwise](#fold)"),
    ("disk", 'Cookie.\n\n"Disk":\n> pleated outward'),
    ("rosette", "Cookie:\r\n\r\n'Rosette':\r\n  > > - twisted clockwise"),
    ("disk", 'Cookie:\n\n"Disk":\n- [x] pleated outward'),
    ("disk", 'Cookie:\n\n"Disk":\n- **pleated outward**'),
    ("rosette", "Cookie:\r\n\r\n'Rosette':\r\n> - [x] *twisted clockwise*"),
    ("rosette", "Cookie:\r\n\r\n'Rosette':\r\n  * [ ] twisted clockwise"),
    ("disk", 'Cookie:\n\n"Disk":\npleated outward'),
    ("disk", 'Cookie:\n\n"Disk":\n(pleated outward)'),
    ("rosette", "Cookie:\r\n\r\n'Rosette':\r\n  (twisted clockwise)"),
    ("rosette", "Cookie:\r\n\r\n'Rosette':\r\n  • twisted clockwise"),
    ("disk", "Cookie:\n\n'90s disk pleated outward"),
    ("disk", "Cookie:\n\n'Twas folded outward"),
    ("disk", 'Cookie:\n\n"Disk"\npleated outward'),
    ("disk", 'Cookie:\n\n"Disk"\n- pleated outward'),
    ("disk", 'Cookie:\n\n"Disk"\n— pleated outward'),
    ("disk", 'Cookie.\n\n"Disk"\n— pleated outward'),
    ("rosette", "Cookie:\r\n\r\n'Rosette'\r\n  • twisted clockwise"),
    ("rosette", "Cookie:\r\n\r\n'Rosette'\r\n  twisted clockwise"),
    ("disk", 'Cookie:\n\n"Disk"\u00a0pleated outward'),
    ("disk", 'Cookie:\n\n"disk" pleated outward'),
    ("disk", "Cookie:\n\n'Disk' (paper) pleated outward"),
    ("disk", 'Cookie:\n\n"Disk\npleated outward."'),
    ("rosette", "Cookie:\r\n\r\n'Rosette\r\n  twisted clockwise.'"),
    ("disk", 'Cookie:\n\n"Disk pleated outward."'),
    ("disk", 'Cookie:\n\n"Disk pleated outward\nalong the rim."'),
    ("rosette", "Cookie:\r\n\r\n'Rosette twisted clockwise\r\nat the center.'"),
    ("disk", 'Cookie:\n\n"Disk pleated outward at angle = 30 degrees."'),
    ("rosette", "Cookie:\n\n'Rosette twisted clockwise by angle=45 degrees.'"),
    ("rosette", "Cookie:\n\n'Rosette twisted clockwise'"),
    ("disk", 'Cookie:\n\n"disk": pleated outward'),
    ("disk", 'Cookie:\n\n"disk" — pleated outward'),
    ("disk", 'Cookie:\n\n"Disk"—outward.'),
    ("disk", 'Cookie:\n\n"Disk"→outward.'),
    ("disk", 'Cookie:\n\n"Disk"→"outward"'),
    ("rosette", "Cookie:\n\n'Rosette'→'clockwise'."),
    ("rosette", "Cookie:\n\n'Rosette'…clockwise."),
    ("rosette", "Cookie:\n\n'Rosette':clockwise."),
    ("disk", "Cookie:\n\n  disk pleated outward"),
    ("disk", "Cookie:\n\n  • disk pleated outward"),
    ("disk", "Cookie:\n\n  disk pleated outward at angle = 30 degrees"),
    ("disk", "  Cookie:\n\ndisk pleated outward"),
    ("rosette", "Cookie:\n\n'paper rosette' twisted clockwise"),
    ("disk", "Cookie.\n\ndisk pleated outward"),
    ("rosette", "Cookie:\r\n\r\nrosette twisted clockwise"),
    ("disk", "Cookie:\r\rdisk pleated outward"),
    ("disk", "Cookie.\r\rdisk pleated outward"),
    ("disk", 'Cookie:\n\n"Outward":\n- `disk` pleated along the rim'),
    ("disk", 'Cookie.\n\n"Outward":\n- `disk` pleated along the rim'),
    ("rosette", "Cookie:\r \r'Clockwise':\r- `rosette` folded at the center"),
    ("disk", "Cookie:\n\n- [x] disk pleated outward at angle = 30 degrees"),
    ("rosette", "Cookie:\r\n\r\n'Clockwise':\r\n  • ‘rosette folded at the center’"),
    ("rosette", "Cookie:\r\n\r\n'Clockwise':\r\n  - [rosette](fold.svg?side=back) twisted"),
    ("disk", 'Cookie:\n\n"Outward":\n- **[disk](figure.svg)** pleated along the rim'),
    ("rosette", "Cookie:\n\n  [clockwise](rosette.svg?view=top)"),
    ("disk", "Cookie:\n\n  [disk](figure.svg?view=top): pleated outward"),
    ("disk", "  Cookie:\n\n  Disk: pleated outward"),
    ("rosette", "  Cookie:\r\n\r\n  [Detail — rosette twisted clockwise]"),
    ("rosette", "Cookie:\n\n- rosette twisted clockwise"),
    ("rosette", "Cookie:\r\n\r\n  - - rosette twisted clockwise"),
    ("rosette", "Cookie:\n\n  [outer rise = 15%] rosette twisted clockwise"),
    ("rosette", 'Cookie:\r\n\r\n[Detail: "Paper rosette" twisted clockwise (rise = 15%)]'),
    ("rosette", 'Cookie:\n\n[Detail: rosette "B" twisted clockwise]'),
    ("rosette", "Cookie:\n\n  • **Rosette**: twisted clockwise"),
    ("rosette", "Cookie:\n\n  - **Rosette**: twisted clockwise (rise = 15%)"),
])
def test_one_edit(notebooks, label, note):
    store, ids, notes = notebooks[0]
    store.update_node(ids[label], content=note)
    notes[label] = note
    check_books(notebooks)


_CAPTIONS = [
    pytest.param("[Disk: pleated outward]", id="caption-single-word-label"),
    pytest.param("[Disk pleated outward, twice.]", id="caption-short-final-clause"),
    pytest.param("[Angle = 30°] disk pleated outward", id="measurement-single-word-label"),
    pytest.param('"Outward":\n- [disk pleated along the rim]', id="quoted-label-list-caption"),
    pytest.param("[diameter = 8 cm] disk pleated outward", id="measurement-with-unit"),
    pytest.param("[Angle = 30°] **disk** pleated outward", id="measurement-with-emphasis"),
    pytest.param("[Angle = 30°] — disk pleated outward", id="measurement-with-dash"),
    pytest.param("  > Observation: disk pleated outward.", id="indented-blockquote"),
    pytest.param('[Fig. 2: "Disk pleated outward"]', id="quoted-caption"),
    pytest.param("[Fig. 2: “Disk pleated outward”]", id="curly-quoted-caption"),
    pytest.param("[Fig. 2: disk pleated outward (angle = 30°)]", id="caption-measurement"),
    pytest.param('[Fig. 2: "Disk" pleated outward]', id="caption-quoted-name"),
    pytest.param("[Fig. 2: **Disk** pleated outward]", id="caption-emphasis"),
    pytest.param("  Disk: pleated outward", id="indented-label"),
    pytest.param("- Disk: pleated outward", id="list-label"),
    pytest.param("- **Disk**: pleated outward", id="list-emphasis"),
]


@pytest.mark.parametrize("heading,stored_heading", [
    ("Cookie:", "Cookie:"),
    ("Cookie.", "Cookie."),
    ("Cookie: session=paperfold; other=sample", f"Cookie: {REDACTED}"),
])
@pytest.mark.parametrize("paragraph", [
    "disk pleated outward",
    "[Fig. 2 — disk pleated outward]",
    "[Fig. 2: disk pleated outward]",
    "[Fig. 2, disk pleated outward]",
    *_CAPTIONS,
    pytest.param("  # Disk: pleated outward", id="indented-markdown-heading"),
    pytest.param("<https://example.invalid/disk.svg?view=top> disk pleated outward",
                 id="figure-autolink"),
    '[disk "A"] pleated outward [figure 2]',
    "  - [x] disk pleated outward: no cracks",
    "[fold angle = 30°] disk pleated outward",
    "[disk] pleated outward [figure 2]",
    "[disk's rim] pleated outward [figure 2]",
    '"Outward":\n- [disk] pleated along the rim',
    '"Outward":\n→disk pleated along the rim',
    "[disk](figure.svg?view=top) pleated outward",
    '"Outward":\n- “disk pleated along the rim”',
    '"Disk" (angle=30°) pleated outward',
    "_[disk](figure.svg?view=top)_ pleated outward",
])
def test_disk_title_lookup_after_edit(notebooks, heading, stored_heading, paragraph):
    store, ids, notes = notebooks[0]
    node = store.edit_node(ids["disk"], content=f"{heading}\n\n{paragraph}")
    notes["disk"] = f"{stored_heading}\n\n{paragraph}"
    check_books(notebooks)
    assert export_record(node, [], {ids["disk"]}, public=True)["content"] == notes["disk"]
    assert not store.fts_search("paperfold")


@pytest.mark.parametrize("seed", range(10))
def test_repeated_edits(notebooks, seed):
    rng = random.Random(seed)
    for _ in range(50):
        store, ids, notes = rng.choice(notebooks)
        label = rng.choice(list(ids))
        heading = rng.choice(("Cookie:", "Cookie.", "Cookie: session=sample; other=value"))
        direction = rng.choice(("outward", "inward", "clockwise"))
        paragraph = f"\n\n{label} pleated {direction}"
        store.update_node(ids[label], content=heading + paragraph)
        notes[label] = (f"Cookie: {REDACTED}" if "=" in heading else heading) + paragraph
        check_books(notebooks)


@pytest.mark.parametrize("header", ["Cookie", "Set-Cookie", "Authorization", "Proxy-Authorization"])
def test_header_value_is_still_redacted(header):
    text = f"{header}: sample=value; other=example\n\ndisk pleated outward"
    assert redact_text(text) == f"{header}: {REDACTED}\n\ndisk pleated outward"


@pytest.mark.parametrize("value", [
    '"paperfold"', '"sid=paperfold" extra text', "'sid' =paperfold", "'session id' =paperfold",
    '"sid = paperfold; other=sample"',
    "'90s' =paperfold", "'90s =paperfold", "'90s disk' =paperfold",
    "'session id=paperfold", "'session = paperfold",
    '"session id"\u00a0=paperfold',
    '"sid=paperfold"—outward.', '"paperfold—sample"',
    '"sid=paperfold"→outward.', '"paperfold→sample"', '"sid"=paperfold',
    r'"paper\"→sample"',
    '"sid"→"session=paperfold"', '"sid"→"sample" =paperfold',
])
def test_quoted_cookie_value_is_redacted(value):
    assert redact_text("Cookie:\n\n" + value) == "Cookie:\n\n" + REDACTED


def test_closed_cookie_pair_before_wrapped_text():
    paragraph = '\npleated outward."'
    text = 'Cookie:\n\n"sid=paperfold"' + paragraph
    assert redact_text(text) == "Cookie:\n\n" + REDACTED + paragraph


def test_cookie_quote_cannot_close_in_another_paragraph():
    paragraph = '\n  \ndisk pleated outward."'
    assert redact_text('Cookie:\n\n"paper fold' + paragraph) == "Cookie:\n\n" + REDACTED + paragraph


def test_indented_cookie_scalar_is_redacted():
    prefix = "Cookie:\n\n  "
    assert redact_text(prefix + "paperfold") == prefix + REDACTED


def check_cookie_edit(notebooks, text, expected):
    store, ids, notes = notebooks[0]
    store.update_node(ids["disk"], content=text, audience="public")
    notes["disk"] = expected
    check_books(notebooks)
    assert not store.fts_search("paperfold")
    node = store.get_node(ids["disk"])
    # Public export must also protect records written before filtering.
    for record in (node, dict(node, content=text)):
        assert export_record(record, [], {ids["disk"]}, public=True)["content"] == expected


@pytest.mark.parametrize("prefix,value", [
    ("\rCookie: ", "theme=light; sid=paperfold"),
    ("Cookie:\r", "paperfold"),
    ("Cookie:\r\n", "paperfold"),
    ("headers:\n  Cookie:\n\n    ", "- sid=paperfold"),
    ("headers:\n  Cookie:\n\n    ", '- "session id=paperfold"'),
    ("headers:\n  Cookie:\n\n    ", "- paperfold"),
    ("headers:\n  Cookie:\n\n    ", "- - paperfold # session cookie"),
    ("headers:\n  Cookie:\n\n  ", '- - - "sid=paperfold"'),
    ("headers:\n  Cookie:\n\n    ", "paperfold  # session cookie"),
    ("headers:\r\n  Cookie:\r\n\r\n    ", "- paperfold # session cookie"),
    ("headers:\n  Cookie:\n\n    ", "&shared sid=paperfold"),
    ("headers:\n  Cookie:\n\n    ", '[ "sid=paperfold" ]'),
    ("headers:\n  Cookie:\n\n    ", "[sid=paperfold] [other=sample]"),
    ("headers:\n  Cookie:\n\n    ", "[[paperfold], sample]"),
    ("headers:\n  Cookie:\n\n    ", "[paperfold, sample '24] # values"),
    ("headers:\n  Cookie:\n\n    ", "[paperfold, disk's rim] # values"),
    ("headers:\n  Cookie:\n\n    ", '["left] and [right", paperfold] # values'),
    ("headers:\n  Cookie:\n\n    ", "- !!str sid=paperfold"),
    ("headers:\n  Cookie:\n\n    ", "{ sid: paperfold }"),
    ("headers:\n  Cookie:\n\n    ", "sid: paperfold"),
    ("headers:\r\n  Cookie:\r\n  \r\n    ", '"session id": paperfold'),
    ("headers:\n  Cookie:\n\n    ", "- session: paperfold"),
    ("headers:\n  Cookie:\n\n    ", "- session: paperfold # session cookie"),
    ("headers:\n  Cookie:\n\n    ", 'session: "paper fold"'),
    ("headers:\n  Cookie:\n\n    ", "- session: sid = paperfold; other=sample"),
    ("headers:\n  Cookie:\n\n    ", "- session: saved cookie; sid=paperfold"),
    ("headers:\n  Cookie:\n\n    ", "- session: saved cookie, sid=paperfold"),
    ("headers:\n  Cookie:\n\n  ", "- session: paperfold"),
    ("headers:\n  Cookie:\n\n  ", '- "session:id": paperfold'),
    ("headers:\n  Cookie:\n\n    ", '- "session:id": paperfold'),
    ("Cookie:\r\n\r\n", '- "session id": paperfold'),
    ("Cookie:\n\n", "- paperfold"),
    ("headers:\n  Cookie:\n\n    ", "[paperfold sample]"),
    ("headers:\n  Cookie:\n\n    ", "[paper fold, paperfold]"),
    ("Cookie:\n\n", "[sid, paperfold]"),
    ("Cookie:\n\n", "[session id: paperfold]"),
    ("Cookie:\n\n", "[sid=paperfold] disk pleated outward"),
    ("Cookie:\n\n", "[sid = 4271] disk pleated outward"),
    ("Cookie:\n\n", "[Angle = 30°] sid=paperfold"),
    ("Cookie:\n\n", "[diameter = 8 cm] sid=paperfold"),
    ("Cookie:\n\n", "[Angle = 30°] **sid=paperfold**"),
    ("Cookie:\n\n", "[Angle = 30°] — sid=paperfold"),
    ("Cookie:\n\n  ", "> Session: sid=paperfold"),
    ("Cookie:\n\n", '[session id: "paperfold"]'),
    ("Cookie:\n\n", "[Fig. 2: “sid=paperfold”]"),
    ("Cookie:\n\n", '[Fig. 2: "sid=paperfold" pleated outward]'),
    ("Cookie:\n\n", "[Fig. 2: **sid=paperfold** pleated outward]"),
    ("Cookie:\n\n", "[Fig. 2: disk pleated outward (sid = paperfold)]"),
    ("Cookie:\n\n", "[Fig. 2: disk pleated outward (sid = 4271)]"),
    ("Cookie:\n\n", "- **Session**: sid=paperfold; theme=blue"),
    ("Cookie:\n\n", "[sid: paperfold]"),
    ("Cookie:\n\n", "[session id = paperfold] disk pleated outward"),
    ("Cookie:\n\n", "[session id = 4271] disk pleated outward"),
    ("Cookie:\n\n", "[fold angle = 30°] sid=paperfold"),
    ("Cookie:\n\n", "[sid=paperfold](figure.svg?view=top)"),
    ("Cookie:\n\n", "[sid](figure.svg?view=top) =paperfold"),
    ("Cookie:\n\n", "_[sid=paperfold](figure.svg?view=top)_"),
    ("Cookie:\n\n", "_[sid](figure.svg?view=top)_ =paperfold"),
    ("Cookie:\n\n", "<https://example.invalid/disk.svg?view=top> =paperfold"),
])
def test_cookie_values_stay_private(notebooks, prefix, value):
    check_cookie_edit(notebooks, prefix + value, prefix + REDACTED)


@pytest.mark.parametrize("separator", ["\n", "\n  ", "\n\n  ", "\r\n  \r\n\r\n    "])
def test_continued_cookie_is_redacted(notebooks, separator):
    prefix = "Cookie:" + separator
    paragraph = "\n\ndisk pleated outward"
    text = prefix + "session=paperfold; other=sample" + paragraph
    check_cookie_edit(notebooks, text, prefix + REDACTED + paragraph)


def test_nested_yaml_sequence(notebooks):
    prefix = "headers:\n  Cookie:\n\n    "
    text = prefix + "- - sid=paperfold; theme=blue"
    value = yaml.safe_load(text)["headers"]["Cookie"][0][0]
    assert SimpleCookie(value)["sid"].value == "paperfold"
    check_cookie_edit(notebooks, text, prefix + REDACTED)


@pytest.mark.parametrize("paragraph", _CAPTIONS)
def test_cli_edit_and_export_cookie_paragraphs(notebooks, paragraph):
    store, ids, notes = notebooks[0]
    store.update_node(ids["disk"], audience="public")
    check_books(notebooks)

    def cli(*args):
        return subprocess.run(
            [sys.executable, "-m", "kindex.cli", *args, "--data-dir", str(store.config.data_path),
             "--config", os.devnull],
            capture_output=True, text=True, check=True, timeout=10,
        ).stdout

    prefix = "headers:\n  Cookie:\n\n    "
    observation = "\n\nCookie:\n\n" + paragraph
    cli("edit", ids["disk"], "--content", prefix + "- - sid=paperfold; theme=blue" + observation)
    notes["disk"] = prefix + REDACTED + observation
    check_books(notebooks)
    assert not store.fts_search("paperfold")
    for audience in ("private", "public"):
        output = cli("export", "--audience", audience, "--format", "json")
        assert "paperfold" not in output
        records = {row["id"]: row["content"] for row in json.loads(output)}
        assert records[ids["disk"]] == notes["disk"]


@pytest.mark.parametrize("prefix,suffix", [
    ('headers: {Cookie:\n\n"', '"}'),
    ("headers: { Cookie:\n\n", "}"),
    ("Cookie:\n\n", ""),
    ("  Cookie:\n\n  ", ""),
])
def test_cookie_pair_after_blank_line(notebooks, prefix, suffix):
    text = prefix + "sid=paperfold" + suffix
    check_cookie_edit(notebooks, text, prefix + REDACTED + suffix)


@pytest.mark.parametrize("paragraph,expected", [
    ('"session id=paperfold"', REDACTED),
    ("'session id = paperfold'", REDACTED),
    ('"sid=paperfold"\n→ disk pleated along the rim', f"{REDACTED}\n→ disk pleated along the rim"),
    ('"sid=paperfold"\n→disk pleated along the rim', f"{REDACTED}\n→disk pleated along the rim"),
    ('"sid=paperfold":\n- [disk pleated along the rim]', f"{REDACTED}\n- [disk pleated along the rim]"),
    ('  "paperfold":\n  - [disk pleated along the rim]', f"  {REDACTED}\n  - [disk pleated along the rim]"),
    ('"Outward":\n→disk pleated, password=paperfold',
     f'"Outward":\n→disk pleated, password={REDACTED}'),
    ("[disk] pleated outward, password=paperfold [figure 2]",
     f"[disk] pleated outward, password={REDACTED} [figure 2]"),
    ("[fold angle = 30°] disk pleated outward, password=paperfold",
     f"[fold angle = 30°] disk pleated outward, password={REDACTED}"),
    ("  > Observation: disk pleated outward, password=paperfold",
     f"  > Observation: disk pleated outward, password={REDACTED}"),
    ("- **Disk**: pleated outward, password=paperfold",
     f"- **Disk**: pleated outward, password={REDACTED}"),
    ('"Outward":\n- [disk] pleated along the rim, password=paperfold',
     f'"Outward":\n- [disk] pleated along the rim, password={REDACTED}'),
    ("[disk](figure.svg?token=paperfold&view=top) pleated outward",
     f"[disk](figure.svg?token={REDACTED}&view=top) pleated outward"),
    ("<https://example.invalid/disk.svg?token=paperfold&view=top> disk pleated outward",
     f"<https://example.invalid/disk.svg?token={REDACTED}&view=top> disk pleated outward"),
    ("  ## Disk: pleated outward, password=paperfold",
     f"  ## Disk: pleated outward, password={REDACTED}"),
    ("_[disk](figure.svg?token=paperfold&view=top)_ pleated outward",
     f"_[disk](figure.svg?token={REDACTED}&view=top)_ pleated outward"),
    ('"Disk" (angle=30°) pleated outward, password=paperfold',
     f'"Disk" (angle=30°) pleated outward, password={REDACTED}'),
    ('"Outward":\n- “disk pleated along the rim” password=paperfold',
     f'"Outward":\n- “disk pleated along the rim” password={REDACTED}'),
    ('"Outward":\n→ disk pleated, password=paperfold', f'"Outward":\n→ disk pleated, password={REDACTED}'),
    ("'Twas folded outward at angle=30 degrees.", "'Twas folded outward at angle=30 degrees."),
])
def test_cookie_paragraph_assignments(notebooks, paragraph, expected):
    prefix = "Cookie:\n\n"
    check_cookie_edit(notebooks, prefix + paragraph, prefix + expected)


@pytest.mark.parametrize("name", ["disk's", "'fold'-id"])
def test_apostrophes_in_cookie_name(notebooks, name):
    cookie = SimpleCookie()
    cookie[name] = "paperfold"
    prefix = "Cookie:\n\n"
    check_cookie_edit(notebooks, prefix + cookie[name].OutputString(), prefix + REDACTED)


@pytest.mark.parametrize("name", ["-", "+", "*", "#"])
def test_cookie_name_with_space_before_equals(notebooks, name):
    value = f"{name} =light; sid=paperfold"
    cookie = SimpleCookie(value)
    assert cookie[name].value == "light"
    assert cookie["sid"].value == "paperfold"
    prefix = "Cookie:\n\n"
    check_cookie_edit(notebooks, prefix + value, prefix + REDACTED)
