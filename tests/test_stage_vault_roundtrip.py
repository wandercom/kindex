"""Offline notebook edits checked against independent note and link records."""

import math
import multiprocessing
import os
import random
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from threading import Event
from typing import NamedTuple
from unittest.mock import patch

import pytest

from kindex.config import Config
from kindex.models import Edge, SkillNode, TopicNode
from kindex.vault import Vault, parse_frontmatter


class Note(NamedTuple):
    description: str
    body: str
    excerpt: str


def save(vault, slug, note):
    node = vault.topics.get(slug)
    if node is None:
        node = TopicNode(slug=slug, topic=f"id-{slug}", title="Notebook")
        vault.topics[slug] = node
    node.description, node.body, node.excerpt = note
    vault.save_topic(node)


def check(vault, notes, links):
    for view in (vault, Vault(vault.config).load()):
        assert view.all_slugs() == sorted(notes)
        for slug, note in notes.items():
            node = view.topics[slug]
            assert (node.slug, node.topic, node.title) == (slug, f"id-{slug}", "Notebook")
            assert node.description == note.description
            assert node.body == note.body
            assert node.excerpt == note.excerpt
            outgoing = sorted((t, w, r) for (s, t), (w, r) in links.items() if s == slug)
            incoming = sorted((s, t, w, r) for (s, t), (w, r) in links.items() if t == slug)
            for edges in (node.connects_to, view.edges_from(slug)):
                assert sorted((e.target, e.weight, e.reason) for e in edges) == outgoing
            assert sorted(
                (s, e.target, e.weight, e.reason) for s, e in view.edges_to(slug)
            ) == incoming


@pytest.mark.parametrize("description", [
    "up--down", "up\nhold--down", "up---down", "up\nhold---down", "up\x85hold---down",
])
def test_description(tmp_vault, description):
    note = Note(description, "First\n---\nSecond", "Second")
    save(tmp_vault, "a", note)
    check(tmp_vault, {"a": note}, {})


def test_imported_next_line_description(tmp_vault):
    path = tmp_vault.config.topics_dir / "a.md"
    path.write_text(
        '---\ntopic: id-a\ntitle: Notebook\ndescription: "up\\Nhold---down"\n'
        'excerpt: Second\n---\nFirst\n---\nSecond\n',
        encoding="utf-8",
    )
    notes = {"a": Note("up\x85hold---down", "First\n---\nSecond", "Second")}
    check(tmp_vault.load(), notes, {})
    tmp_vault.save_topic(tmp_vault.topics["a"])
    check(tmp_vault, notes, {})


def interrupted_link(vault, source, target):
    with patch("kindex.vault.os.replace", side_effect=OSError("interrupted")) as replace:
        with pytest.raises(OSError, match="interrupted"):
            vault.add_edge(source, target, 0.9, "interrupted edit")
        replace.assert_called_once()


@pytest.mark.parametrize("action", ["save", "interrupt", "interrupt_update"])
def test_split_backlink(tmp_vault, action):
    original = Note("whole", "First\nSecond", "First")
    save(tmp_vault, "a", original)
    check(tmp_vault, {"a": original}, {})
    first, second = original.body.splitlines()
    notes = {"a": Note("left", first, first), "b": Note("right", second, second)}
    for slug, note in notes.items():
        save(tmp_vault, slug, note)
    links = {}
    check(tmp_vault, notes, links)
    if action != "interrupt":
        tmp_vault.add_edge("a", "b", 0.6, "split")
        links["a", "b"] = (0.6, "split")
        check(tmp_vault, notes, links)
    if action != "save":
        interrupted_link(tmp_vault, "a", "b")
        check(tmp_vault, notes, links)


@pytest.mark.parametrize("second_action", ["edge", "edit", "reload"])
def test_overlapping_edge_saves(tmp_vault, monkeypatch, second_action):
    notes = {s: Note(s, f"Page {s}", s) for s in "abc"}
    for slug, note in notes.items():
        save(tmp_vault, slug, note)
    links = {("a", "b"): (0.6, "first")}
    saving_first = Event()
    resume_first = Event()
    lock = tmp_vault._write_lock
    write = tmp_vault._atomic_write

    class ObservedLock:
        def __enter__(self):
            if not lock.acquire(blocking=False):
                resume_first.set()
                lock.acquire()

        def __exit__(self, *exc):
            lock.release()

    def pause_first(path, content):
        # For reload, expose the replaced file before add_edge publishes
        # its indexes. For competing writes, pause before replacement.
        if second_action == "reload":
            write(path, content)
        if not saving_first.is_set():
            saving_first.set()
            assert resume_first.wait(5), "second operation neither blocked nor finished"
        if second_action != "reload":
            write(path, content)

    def add_second():
        if second_action == "reload":
            tmp_vault.load()
        elif second_action == "edge":
            links["a", "c"] = (0.7, "second")
            tmp_vault.add_edge("a", "c", *links["a", "c"])
        else:
            notes["a"] = Note("revised", "New page", "New")
            save(tmp_vault, "a", notes["a"])
        # An unlocked operation finishes before the first writer resumes.
        resume_first.set()

    monkeypatch.setattr(tmp_vault, "_write_lock", ObservedLock())
    monkeypatch.setattr(tmp_vault, "_atomic_write", pause_first)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(tmp_vault.add_edge, "a", "b", *links["a", "b"])
        assert saving_first.wait(5)
        second = pool.submit(add_second)
        first.result()
        second.result()
    check(tmp_vault, notes, links)
    if second_action == "reload":
        links["a", "b"] = (0.7, "retry")
        tmp_vault.add_edge("a", "b", *links["a", "b"])
        check(tmp_vault, notes, links)


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4, 5, 6, 7, 8, 15])
def test_notebook_history(tmp_vault, seed):
    rng = random.Random(seed)
    vault = tmp_vault
    notes = {s: Note(s, f"Page {s}", s) for s in "abc"}
    links = {}
    for slug, note in notes.items():
        save(vault, slug, note)
    check(vault, notes, links)

    for step in range(50):
        source, target = rng.sample(list(notes), 2)
        action = rng.choice(["edit", "link", "interrupt", "reload"])
        if action == "edit":
            description = rng.choice(["plain", "up---down", "up\nhold---down"])
            excerpt = f"Line {step}"
            notes[source] = Note(description, f"  {source}\n---\n{excerpt}\n", excerpt)
            save(vault, source, notes[source])
        elif action == "link":
            link = (rng.choice([0.3, 0.7]), f"revision {step}")
            vault.add_edge(source, target, *link)
            links[source, target] = link
        elif action == "interrupt":
            interrupted_link(vault, source, target)
        else:
            vault = Vault(vault.config).load()
        check(vault, notes, links)


@pytest.mark.parametrize("text", ["---title: Page\n---\nBody", "---\ntitle: Page\n---Body"])
def test_partial_boundary_is_plain_text(tmp_vault, text):
    path = tmp_vault.config.topics_dir / "page.md"
    path.write_text(text, encoding="utf-8")
    page = tmp_vault.load().topics["page"]
    assert not page.has_frontmatter
    assert page.body == text


def test_commented_opening(tmp_vault):
    notes = {s: Note(s, f"Page {s}", s) for s in "ab"}
    for slug, note in notes.items():
        save(tmp_vault, slug, note)
    tmp_vault.add_edge("a", "b", 0.6, "split")
    path = tmp_vault.topics["a"].path
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace("---", "--- # legacy note", 1), encoding="utf-8")
    check(tmp_vault.load(), notes, {("a", "b"): (0.6, "split")})


@pytest.mark.parametrize("value", ['"up---down"', "- item", "false", "null"])
def test_non_mapping_is_plain_text(tmp_vault, value):
    text = f"---\n{value}\n---\nBody\n"
    path = tmp_vault.config.topics_dir / "page.md"
    path.write_text(text, encoding="utf-8")
    page = tmp_vault.load().topics["page"]
    assert not page.has_frontmatter
    assert page.body == text


@pytest.mark.parametrize("header", ["", "# draft\n", "  \n  # draft\n\n"])
def test_empty_frontmatter_excludes_fences(tmp_vault, header):
    path = tmp_vault.config.topics_dir / "page.md"
    path.write_text(f"---\n{header}---\nBody\n", encoding="utf-8")
    page = tmp_vault.load().topics["page"]
    assert not page.has_frontmatter
    assert page.body == "Body"


def test_interrupted_update_keeps_zero_weight(tmp_vault):
    notes = {s: Note(s, f"Page {s}", s) for s in "ab"}
    for slug, note in notes.items():
        save(tmp_vault, slug, note)
    links = {("a", "b"): (0.0, "split")}
    tmp_vault.add_edge("a", "b", *links["a", "b"])
    check(tmp_vault, notes, links)
    interrupted_link(tmp_vault, "a", "b")
    check(tmp_vault, notes, links)


def test_zero_weight_skill_link(tmp_vault):
    save(tmp_vault, "a", Note("page", "First", "First"))
    tmp_vault.skills["b"] = SkillNode(slug="b", skill="drawing")
    tmp_vault.add_edge("b", "a", 0.0, "practice")
    for view in (tmp_vault, Vault(tmp_vault.config).load()):
        edge, = view.edges_from("b")
        assert (edge.target, edge.weight, edge.reason) == ("a", 0.0, "practice")
        assert view.edges_to("a") == [("b", edge)]


@pytest.mark.parametrize("committed", [False, True])
@pytest.mark.parametrize("update", [False, True])
@pytest.mark.parametrize("error", [
    KeyboardInterrupt, TimeoutError, InterruptedError, OSError, RuntimeError, SystemExit,
])
def test_interrupt_at_replace(tmp_vault, committed, update, error):
    notes = {s: Note(s, f"Page {s}", s) for s in "ab"}
    for slug, note in notes.items():
        save(tmp_vault, slug, note)
    links = {}
    if update:
        links["a", "b"] = (0.3, "original")
        tmp_vault.add_edge("a", "b", *links["a", "b"])
    check(tmp_vault, notes, links)
    source = tmp_vault.topics["a"]
    replace = os.replace

    def interrupt(src, dst):
        if committed:
            replace(src, dst)
        raise error

    with patch("kindex.vault.os.replace", interrupt), pytest.raises(error):
        tmp_vault.add_edge("a", "b", 0.6, "split")
    if committed:
        links["a", "b"] = (0.6, "split")
    check(tmp_vault, notes, links)
    assert not list(tmp_vault.config.tmp_dir.glob("*.md"))
    tmp_vault.save_topic(source)
    check(tmp_vault, notes, links)


@pytest.mark.parametrize("interrupt", [False, True])
def test_edge_from_stale_view(tmp_vault, interrupt):
    notes = {s: Note(s, f"Page {s}", s) for s in "abc"}
    for slug, note in notes.items():
        save(tmp_vault, slug, note)
    stale = Vault(tmp_vault.config).load()
    assert stale._write_lock is tmp_vault._write_lock
    source = stale.topics["a"]
    notes["a"] = Note("up\nhold---down", "New page", "New")
    save(tmp_vault, "a", notes["a"])
    links = {("a", "b"): (0.6, "first")}
    tmp_vault.add_edge("a", "b", *links["a", "b"])
    check(tmp_vault, notes, links)

    if interrupt:
        interrupted_link(stale, "a", "c")
    else:
        links["a", "c"] = (0.7, "second")
        stale.add_edge("a", "c", *links["a", "c"])
    check(stale, notes, links)
    assert stale.topics["a"] is source


@pytest.mark.parametrize("action", ["success", "saved", "failure", "during", "after_replace"])
def test_edge_preserves_pending_edits(tmp_vault, action):
    notes = {s: Note(s, f"Page {s}", s) for s in "ab"}
    for slug, note in notes.items():
        save(tmp_vault, slug, note)
    source = tmp_vault.topics["a"]
    draft = Note("draft", "Edited page", "Edited")
    links = {}
    replace = os.replace

    def edit():
        source.description, source.body, source.excerpt = draft

    def interrupt(src, dst):
        if action == "after_replace":
            replace(src, dst)
        if action in ("during", "after_replace"):
            edit()
        raise OSError("interrupted")

    if action in ("success", "saved", "failure"):
        edit()
    if action == "saved":
        tmp_vault.save_topic(source)
    if action in ("success", "saved"):
        tmp_vault.add_edge("a", "b", 0.6, "split")
        notes["a"] = draft
    else:
        with patch("kindex.vault.os.replace", interrupt), pytest.raises(OSError):
            tmp_vault.add_edge("a", "b", 0.6, "split")
    if action in ("success", "saved", "after_replace"):
        links["a", "b"] = (0.6, "split")
    assert tmp_vault.topics["a"] is source
    assert (source.description, source.body, source.excerpt) == draft
    check(Vault(tmp_vault.config).load(), notes, links)
    tmp_vault.save_topic(source)
    check(tmp_vault, {**notes, "a": draft}, links)


def test_stale_view_merges_pending_fields(tmp_vault):
    notes = {s: Note(s, f"Page {s}", s) for s in "abc"}
    for slug, note in notes.items():
        save(tmp_vault, slug, note)
    stale = Vault(tmp_vault.config).load()
    stale.topics["a"].body = "Local page"
    stale.topics["a"].description = "Local draft"
    save(tmp_vault, "a", Note("a", "Page a", "Remote excerpt"))
    tmp_vault.add_edge("a", "b", 0.6, "first")
    stale.add_edge("a", "c", 0.7, "second")
    notes["a"] = Note("Local draft", "Local page", "Remote excerpt")
    check(stale, notes, {("a", "b"): (0.6, "first"), ("a", "c"): (0.7, "second")})


@pytest.mark.parametrize("other_writer", [False, True])
def test_pending_edge_reason_survives_new_link(tmp_vault, other_writer):
    notes = {s: Note(s, f"Page {s}", s) for s in "abc"}
    for slug, note in notes.items():
        save(tmp_vault, slug, note)
    tmp_vault.add_edge("a", "b", 0.3, "original")
    tmp_vault.topics["a"].edge_to("b").reason = "revised"
    if other_writer:
        Vault(tmp_vault.config).load().add_edge("a", "b", 0.8, "original")
    tmp_vault.add_edge("a", "c", 0.7, "second")
    check(tmp_vault, notes, {
        ("a", "b"): (0.8 if other_writer else 0.3, "revised"),
        ("a", "c"): (0.7, "second"),
    })


@pytest.mark.parametrize("action", ["clear", "replace", "other_writer", "interrupt"])
def test_pending_link_removal(tmp_vault, action):
    notes = {s: Note(s, f"Page {s}", s) for s in "abcd"}
    for slug, note in notes.items():
        save(tmp_vault, slug, note)
    tmp_vault.add_edge("a", "b", 0.3, "original")
    tmp_vault.topics["a"].connects_to.clear()
    if action == "interrupt":
        interrupted_link(tmp_vault, "a", "c")
        check(tmp_vault, notes, {("a", "b"): (0.3, "original")})
        return

    links = {("a", "c"): (0.7, "second")}
    if action == "replace":
        tmp_vault.topics["a"].connects_to.append(Edge(target="d", weight=0.5, reason="local"))
        links["a", "d"] = (0.5, "local")
    if action == "other_writer":
        Vault(tmp_vault.config).load().add_edge("a", "d", 0.4, "remote")
        links["a", "d"] = (0.4, "remote")
    tmp_vault.add_edge("a", "c", 0.7, "second")
    check(tmp_vault, notes, links)


def test_source_moved_during_replace(tmp_vault):
    notes = {s: Note(s, f"Page {s}", s) for s in "abc"}
    for slug, note in notes.items():
        save(tmp_vault, slug, note)
    tmp_vault.add_edge("a", "b", 0.3, "original")
    tmp_vault.add_edge("c", "b", 0.4, "unaffected")

    def move_source(src, dst):
        dst.rename(dst.with_suffix(".bak"))
        raise OSError("source moved")

    with patch("kindex.vault.os.replace", move_source), pytest.raises(OSError, match="source moved"):
        tmp_vault.add_edge("a", "c", 0.7, "second")
    del notes["a"]
    check(tmp_vault, notes, {("c", "b"): (0.4, "unaffected")})
    assert tmp_vault.edges_from("a") == []


@pytest.mark.parametrize("edited", [0, 1])
@pytest.mark.parametrize("other_writer", [False, True])
def test_parallel_links_keep_independent_edits(tmp_vault, edited, other_writer):
    for slug in "abcd":
        save(tmp_vault, slug, Note(slug, "Page", slug))
    node = tmp_vault.topics["a"]
    node.connects_to = [
        Edge(target="b", weight=0.2, reason="first"),
        Edge(target="b", weight=0.4, reason="second"),
    ]
    tmp_vault.save_topic(node)
    vault = Vault(tmp_vault.config).load()
    vault.topics["a"].connects_to[edited].reason = "revised"
    if other_writer:
        Vault(tmp_vault.config).load().add_edge("a", "d", 0.8, "remote")
    vault.add_edge("a", "c", 0.7, "new")

    expected = [(0.2, "revised" if edited == 0 else "first"),
                (0.4, "revised" if edited == 1 else "second")]
    for view in (vault, Vault(vault.config).load()):
        for edges in (view.topics["a"].connects_to, view.edges_from("a")):
            assert [(e.weight, e.reason) for e in edges if e.target == "b"] == expected
            assert [e.target for e in edges] == (["b", "b", "d", "c"] if other_writer
                                                 else ["b", "b", "c"])
        assert [(s, e.weight, e.reason) for s, e in view.edges_to("b")] == [
            ("a", weight, reason) for weight, reason in expected
        ]


@pytest.mark.parametrize("drafts, expected", [
    ([(0.4, "local")], [(0.4, "saved"), (0.4, "local")]),
    ([(0.2, "saved")], [(0.4, "saved"), (0.2, "saved")]),
    ([(0.4, "saved")], [(0.4, "saved")]),
    ([(0.2, "local"), (0.4, "saved"), (0.4, "saved")],
     [(0.4, "saved"), (0.2, "local"), (0.4, "saved")]),
], ids=["different-reason", "different-weight", "identical", "overlapping-repeats"])
def test_parallel_link_additions_from_two_views(tmp_vault, drafts, expected):
    for slug in "abc":
        save(tmp_vault, slug, Note(slug, "Page", slug))
    other = Vault(tmp_vault.config).load()
    tmp_vault.topics["a"].connects_to.extend(
        Edge(target="b", weight=w, reason=r) for w, r in drafts
    )
    other.add_edge("a", "b", 0.4, "saved")
    tmp_vault.add_edge("a", "c", 0.7, "new")

    parallel = [Edge(target="b", weight=w, reason=r) for w, r in expected]
    added = Edge(target="c", weight=0.7, reason="new")
    for view in (tmp_vault, Vault(tmp_vault.config).load()):
        assert view.topics["a"].connects_to == [*parallel, added]
        assert view.edges_from("a") == [*parallel, added]
        assert view.edges_to("b") == [("a", edge) for edge in parallel]
        assert view.edges_to("c") == [("a", added)]


@pytest.mark.parametrize("edit", ["append", "remove", "revise", "other_writer"])
def test_interruption_indexes_only_saved_links(tmp_vault, edit):
    notes = {s: Note(s, f"Page {s}", s) for s in "abc"}
    for slug, note in notes.items():
        save(tmp_vault, slug, note)
    draft = tmp_vault.topics["c"].connects_to
    edge = Edge(target="b", weight=0.4, reason="saved")
    if edit == "append":
        draft.append(edge)
        expected = []
    else:
        writer = Vault(tmp_vault.config).load() if edit == "other_writer" else tmp_vault
        writer.add_edge("c", "b", edge.weight, edge.reason)
        expected = [edge]
        if edit == "remove":
            draft.clear()
        elif edit == "revise":
            draft[0].reason = "draft"

    pending = [item.model_copy() for item in draft]
    interrupted_link(tmp_vault, "a", "b")
    assert tmp_vault.topics["c"].connects_to == pending
    for view in (tmp_vault, Vault(tmp_vault.config).load()):
        assert view.edges_from("a") == []
        assert view.edges_from("c") == expected
        assert view.edges_to("b") == [("c", item) for item in expected]

    tmp_vault.add_edge("c", "b", 0.7, "published")
    check(tmp_vault, notes, {("c", "b"): (0.7, "published")})


@pytest.mark.parametrize("body", ["First\r\nSecond", "First\r", "First\rSecond\r\n"])
def test_body_line_endings(tmp_vault, body):
    note = Note("lines", body, "First")
    save(tmp_vault, "a", note)
    check(tmp_vault, {"a": note}, {})


@pytest.mark.parametrize("committed", [False, True])
def test_direct_save_interrupted(tmp_vault, committed):
    notes = {s: Note(s, f"Page {s}", s) for s in "ab"}
    for slug, note in notes.items():
        save(tmp_vault, slug, note)
    source = tmp_vault.topics["a"]
    source.connects_to.append(Edge(target="b", weight=0.6, reason="split"))
    replace = os.replace

    def interrupt(src, dst):
        if committed:
            replace(src, dst)
        raise KeyboardInterrupt

    with patch("kindex.vault.os.replace", interrupt), pytest.raises(KeyboardInterrupt):
        tmp_vault.save_topic(source)
    links = {("a", "b"): (0.6, "split")}
    if committed:
        check(tmp_vault, notes, links)
    else:
        assert not tmp_vault.edges_from("a")
        assert not tmp_vault.edges_to("b")
        check(Vault(tmp_vault.config).load(), notes, {})
    tmp_vault.save_topic(source)
    check(tmp_vault, notes, links)


@pytest.mark.parametrize("closing", ["\n", "\r\n"])
def test_import_closing_line_ending(tmp_vault, closing):
    path = tmp_vault.config.topics_dir / "a.md"
    path.write_bytes(
        b"---\ntopic: id-a\ntitle: Notebook\ndescription: up---down\nexcerpt: First\n---"
        + closing.encode() + b"First\n---\nSecond\n"
    )
    check(tmp_vault.load(), {"a": Note("up---down", "First\n---\nSecond", "First")}, {})


@pytest.mark.parametrize("committed", [False, True])
@pytest.mark.parametrize("field", ["title:", "date_filed: 2025-02-29"])
def test_recovery_with_unfinished_draft(tmp_vault, committed, field):
    notes = {s: Note(s, f"Page {s}", s) for s in "abc"}
    for slug, note in notes.items():
        save(tmp_vault, slug, note)
    links = {("c", "b"): (0.4, "other")}
    Vault(tmp_vault.config).load().add_edge("c", "b", *links["c", "b"])
    draft = tmp_vault.config.topics_dir / "draft.md"
    content = f"---\n{field}\n---\n"
    draft.write_text(content, encoding="utf-8")
    replace = os.replace

    def interrupt(src, dst):
        if committed:
            replace(src, dst)
        raise OSError("interrupted")

    with patch("kindex.vault.os.replace", interrupt), pytest.raises(OSError, match="interrupted"):
        tmp_vault.add_edge("a", "b", 0.6, "split")
    if committed:
        links["a", "b"] = (0.6, "split")
    assert draft.read_text(encoding="utf-8") == content
    if field.startswith("date_filed"):
        assert Vault(tmp_vault.config).load().topics["draft"].body == content
    draft.rename(draft.with_suffix(".txt"))
    fresh = Vault(tmp_vault.config).load()
    check(fresh, notes, links)
    for slug in notes:
        assert tmp_vault.edges_from(slug) == fresh.edges_from(slug)
        assert sorted(tmp_vault.edges_to(slug)) == sorted(fresh.edges_to(slug))


@pytest.mark.parametrize("remove_locally", [False, True])
@pytest.mark.parametrize("removed", [0, 1])
def test_parallel_link_edit_survives_removal(tmp_vault, remove_locally, removed):
    for slug in "abc":
        save(tmp_vault, slug, Note(slug, "Page", slug))
    node = tmp_vault.topics["a"]
    node.connects_to = [
        Edge(target="b", weight=0.2, reason="first"),
        Edge(target="b", weight=0.4, reason="second"),
    ]
    tmp_vault.save_topic(node)
    local = Vault(tmp_vault.config).load()
    remote = Vault(tmp_vault.config).load()
    deleting, editing = (local, remote) if remove_locally else (remote, local)
    deleting.topics["a"].connects_to.pop(removed)
    editing.topics["a"].connects_to[1 - removed].reason = "revised"
    remote.save_topic(remote.topics["a"])
    local.add_edge("a", "c", 0.7, "new")

    survivor = Edge(target="b", weight=0.4 if removed == 0 else 0.2, reason="revised")
    added = Edge(target="c", weight=0.7, reason="new")
    for view in (local, Vault(local.config).load()):
        assert view.topics["a"].connects_to == [survivor, added]
        assert view.edges_from("a") == [survivor, added]
        assert view.edges_to("b") == [("a", survivor)]
        assert view.edges_to("c") == [("a", added)]


@pytest.mark.parametrize("interrupted", [False, True])
def test_revert_after_replacement(tmp_vault, interrupted):
    notes = {s: Note(s, f"Page {s}", s) for s in "abc"}
    for slug, note in notes.items():
        save(tmp_vault, slug, note)
    source = tmp_vault.topics["a"]
    original = notes["a"]
    notes["a"] = Note("updated", "Updated page", "updated excerpt")
    source.connects_to.append(Edge(target="b", weight=0.6, reason="split"))
    replace = os.replace

    def interrupt(src, dst):
        replace(src, dst)
        raise KeyboardInterrupt

    if interrupted:
        with patch("kindex.vault.os.replace", interrupt), pytest.raises(KeyboardInterrupt):
            save(tmp_vault, "a", notes["a"])
    else:
        save(tmp_vault, "a", notes["a"])
    check(tmp_vault, notes, {("a", "b"): (0.6, "split")})

    notes["a"] = original
    source.description, source.body, source.excerpt = original
    source.connects_to.clear()
    tmp_vault.add_edge("a", "c", 0.4, "replacement")
    check(tmp_vault, notes, {("a", "c"): (0.4, "replacement")})


def test_complete_tags_and_indented_delimiter_round_trip(tmp_vault):
    path = tmp_vault.config.topics_dir / "a.md"
    path.write_text(
        "---\ntopic: id-a\ntitle: Notebook\ndescription: |-\n  up\n  ---\n  down\n"
        "approved: !!bool true\ndate_filed: !!timestamp 2025-01-31\n"
        "count: !!int 3\nrate: !!float 0.5\nexcerpt: First\n---\nFirst\n---\nSecond\n",
        encoding="utf-8",
    )
    notes = {"a": Note("up\n---\ndown", "First\n---\nSecond", "First")}
    check(tmp_vault.load(), notes, {})
    tmp_vault.save_topic(tmp_vault.topics["a"])
    check(tmp_vault, notes, {})
    for view in (tmp_vault, Vault(tmp_vault.config).load()):
        node = view.topics["a"]
        assert node.approved is True
        assert node.date_filed.isoformat() == "2025-01-31"
        assert (node.count, node.rate) == (3, 0.5)


@pytest.mark.parametrize("field", [
    "approved: !!bool", "date_filed: !!timestamp 2025-", "count: !!int", "rate: !!float",
])
@pytest.mark.parametrize("committed", [False, True])
def test_unfinished_yaml_tag_during_recovery(tmp_vault, field, committed):
    for slug in "ab":
        save(tmp_vault, slug, Note(slug, "Page", slug))
    draft = tmp_vault.config.topics_dir / "draft.md"
    text = f"---\n{field}\n---\nIn progress\n"
    draft.write_text(text, encoding="utf-8")
    replace = os.replace
    interruption = OSError("interrupted")

    def interrupt(src, dst):
        if committed:
            replace(src, dst)
        raise interruption

    with patch("kindex.vault.os.replace", interrupt), pytest.raises(OSError) as raised:
        tmp_vault.add_edge("a", "b", 0.6, "split")
    assert raised.value is interruption
    fresh = Vault(tmp_vault.config).load()
    assert fresh.topics["draft"].body == draft.read_text(encoding="utf-8") == text
    expected = [Edge(target="b", weight=0.6, reason="split")] if committed else []
    for view in (tmp_vault, fresh):
        assert view.topics["a"].connects_to == view.edges_from("a") == expected
        assert view.edges_to("b") == [("a", edge) for edge in expected]


@pytest.mark.parametrize("before, after", [(0.4, None), (0.4, 0.8), (None, 0.8)])
def test_retry_respects_other_writers_skill_links(tmp_vault, before, after):
    for slug in "abc":
        save(tmp_vault, slug, Note(slug, "Page", slug))

    def save_skill(weight):
        edges = [] if weight is None else [Edge(target="b", weight=weight, reason="skill")]
        tmp_vault.save_skill(SkillNode(slug="a", skill="drawing", connects_to=edges))

    if before is not None:
        save_skill(before)
    stale = Vault(tmp_vault.config).load()
    save_skill(after)
    skill_links = [] if after is None else [Edge(target="b", weight=after, reason="skill")]
    topic_link = Edge(target="c", weight=0.6, reason="split")

    interrupted_link(stale, "a", "c")
    for view in (stale, Vault(tmp_vault.config).load()):
        assert view.edges_from("a") == skill_links
        assert view.edges_to("b") == [("a", edge) for edge in skill_links]
        assert view.edges_to("c") == []

    stale.add_edge("a", "c", 0.6, "split")
    for view in (stale, Vault(tmp_vault.config).load()):
        assert view.edges_from("a") == [topic_link, *skill_links]
        assert view.edges_to("b") == [("a", edge) for edge in skill_links]
        assert view.edges_to("c") == [("a", topic_link)]


def test_skill_body_edit_keeps_shared_slug_link_order(tmp_vault):
    from kindex.graph import build_nx

    for slug in "ab":
        save(tmp_vault, slug, Note(slug, "Page", slug))
    topic = Edge(target="b", weight=0.3, reason="topic")
    skill = Edge(target="b", weight=0.7, reason="skill")
    tmp_vault.add_edge("a", "b", topic.weight, topic.reason)
    tmp_vault.save_skill(SkillNode(slug="a", skill="drawing", connects_to=[skill]))
    vault = Vault(tmp_vault.config).load()
    assert build_nx(vault)["a"]["b"]["weight"] == 0.7
    vault.skills["a"].body = "Updated practice notes"
    vault.save_skill(vault.skills["a"])

    for view in (vault, Vault(vault.config).load()):
        assert view.skills["a"].body == "Updated practice notes"
        assert build_nx(view)["a"]["b"]["weight"] == 0.7
        assert view.edges_from("a") == [topic, skill]
        assert view.edges_to("b") == [("a", topic), ("a", skill)]


def test_shared_slug_retry_keeps_backlinks_in_load_order(tmp_vault):
    for slug in "abc":
        save(tmp_vault, slug, Note(slug, "Page", slug))
    topic = Edge(target="b", weight=0.3, reason="topic")
    skill = Edge(target="b", weight=0.7, reason="skill")
    other = Edge(target="b", weight=0.5, reason="other")
    tmp_vault.add_edge("a", "b", topic.weight, topic.reason)
    tmp_vault.save_skill(SkillNode(slug="a", skill="drawing", connects_to=[skill]))
    tmp_vault.add_edge("c", "b", other.weight, other.reason)
    incoming = [("a", topic), ("c", other), ("a", skill)]
    assert tmp_vault.edges_to("b") == incoming
    tmp_vault.load()
    tmp_vault.skills["a"].body = "Updated practice notes"
    tmp_vault.save_skill(tmp_vault.skills["a"])
    assert tmp_vault.edges_to("b") == incoming

    interrupted_link(tmp_vault, "a", "b")
    assert tmp_vault.edges_to("b") == incoming
    tmp_vault.add_edge("a", "b", 0.6, "retry")
    updated = Edge(target="b", weight=0.6, reason="retry")
    for view in (tmp_vault, Vault(tmp_vault.config).load()):
        assert view.edges_from("a") == [updated, skill]
        assert view.edges_to("b") == [("a", updated), ("c", other), ("a", skill)]


@pytest.mark.parametrize("kind", ["topic", "skill"])
def test_explicit_path_supplies_link_source(tmp_vault, kind):
    save(tmp_vault, "b", Note("right", "Second", "Second"))
    if kind == "topic":
        node = TopicNode(topic="id-a", path=tmp_vault.config.topics_dir / "part.a.md")
        tmp_vault.topics["part.a"] = node
        tmp_vault.save_topic(node)
    else:
        node = SkillNode(skill="id-a", path=tmp_vault.config.skills_dir / "part.a.md")
        tmp_vault.skills["part.a"] = node
        tmp_vault.save_skill(node)
    tmp_vault.add_edge("part.a", "b", 0.6, "split")
    link = Edge(target="b", weight=0.6, reason="split")
    for view in (tmp_vault, Vault(tmp_vault.config).load()):
        assert view.edges_from("part.a") == [link]
        assert view.edges_to("b") == [("part.a", link)]
        assert view.edges_from("") == []
        assert view.get("part.a").slug == "part.a"


@pytest.mark.parametrize("committed", [False, True])
def test_recovery_without_directory_listing(tmp_vault, committed):
    for slug in "abc":
        save(tmp_vault, slug, Note(slug, "Page", slug))
    tmp_vault.add_edge("a", "b", 0.6, "original")
    tmp_vault.add_edge("c", "b", 0.2, "previous")
    # A readable file may differ from both the last load and a local edit.
    Vault(tmp_vault.config).load().add_edge("c", "b", 0.4, "other writer")
    tmp_vault.topics["c"].edge_to("b").reason = "pending"
    replace = os.replace
    interruption = PermissionError("replacement interrupted")

    def interrupt(src, dst):
        if committed:
            replace(src, dst)
        raise interruption

    # A searchable directory can deny enumeration while allowing reads by name.
    with (patch("os.scandir", side_effect=PermissionError),
          patch("os.listdir", side_effect=PermissionError),
          patch("kindex.vault.os.replace", interrupt), pytest.raises(PermissionError) as raised):
        tmp_vault.add_edge("a", "b", 0.8, "revised")
    assert raised.value is interruption
    assert tmp_vault.topics["c"].edge_to("b").reason == "pending"
    source = Edge(target="b", weight=0.8 if committed else 0.6,
                  reason="revised" if committed else "original")
    other = Edge(target="b", weight=0.4, reason="other writer")
    for view in (tmp_vault, Vault(tmp_vault.config).load()):
        assert view.edges_from("a") == [source]
        assert view.edges_from("c") == [other]
        assert view.edges_to("b") == [("a", source), ("c", other)]


@pytest.mark.parametrize("description, expected", [
    ("Recipe\nCookie: oatmeal---raisin", "Recipe\nCookie: [REDACTED]"),
    ("Recipe\nSet-Cookie: peach---jam", "Recipe\nSet-Cookie: [REDACTED]"),
    ("Recipe\nFilling: crème---brûlée", "Recipe\nFilling: crème---brûlée"),
])
def test_redaction_keeps_description_framing(tmp_vault, description, expected):
    notes = {s: Note(s, f"Page {s}", s) for s in "ab"}
    for slug, note in notes.items():
        save(tmp_vault, slug, note)
    tmp_vault.add_edge("a", "b", 0.6, "split")
    notes["a"] = Note(expected, "  First\n---\n桃\n", "桃")
    save(tmp_vault, "a", notes["a"]._replace(description=description))
    if description != expected:
        text = tmp_vault.topics["a"].path.read_text(encoding="utf-8")
        assert description.split(": ")[1] not in text
    assert Vault(tmp_vault.config).load().topics["a"].topic == "id-a"
    check(tmp_vault, notes, {("a", "b"): (0.6, "split")})


@pytest.mark.parametrize("write", ["draft", "add", "update"])
def test_masked_reason_in_both_indexes(tmp_vault, write):
    notes = {s: Note(s, f"Page {s}", s) for s in "abc"}
    for slug, note in notes.items():
        save(tmp_vault, slug, note)
    reason = "recipe password=oatmeal---raisin"
    if write == "draft":
        draft = tmp_vault.topics["a"].model_copy(deep=True)
        draft.connects_to.append(Edge(target="b", weight=0.6, reason=reason))
        tmp_vault.save_topic(draft)
    else:
        if write == "update":
            tmp_vault.add_edge("a", "b", 0.2, "original")
            original = tmp_vault.topics["a"].edge_to("b")
        tmp_vault.add_edge("a", "b", 0.6, reason)
    assert "oatmeal---raisin" not in tmp_vault.topics["a"].path.read_text(encoding="utf-8")
    saved = Edge(target="b", weight=0.6, reason="recipe password=[REDACTED]")
    assert tmp_vault.edges_from("a") == [saved]
    assert tmp_vault.edges_to("b") == [("a", saved)]
    links = {("a", "b"): (0.6, "recipe password=[REDACTED]")}
    check(tmp_vault, notes, links)
    if write == "update":
        assert original == saved
    tmp_vault.add_edge("a", "c", 0.4, "next")
    check(tmp_vault, notes, {**links, ("a", "c"): (0.4, "next")})


@pytest.mark.parametrize("committed", [False, True])
def test_interrupted_masked_draft_then_retry(tmp_vault, committed):
    notes = {s: Note(s, f"Page {s}", s) for s in "abc"}
    for slug, note in notes.items():
        save(tmp_vault, slug, note)
    draft = tmp_vault.topics["a"].model_copy(deep=True)
    draft.description = "Recipe\nCookie: apple---pie"
    draft.body = "Cookie: apple---pie\n---\nSecond"
    draft.details = {"cookie": "apple---pie", "caption": "Fruit"}
    draft.connects_to.append(Edge(target="b", weight=0.6, reason="password=apple---pie"))
    replace = os.replace

    def interrupt(src, dst):
        if committed:
            replace(src, dst)
        raise InterruptedError

    with patch("kindex.vault.os.replace", interrupt), pytest.raises(InterruptedError):
        tmp_vault.save_topic(draft)
    links = {}
    if committed:
        notes["a"] = Note("Recipe\nCookie: [REDACTED]", "Cookie: [REDACTED]\n---\nSecond", "a")
        links["a", "b"] = (0.6, "password=[REDACTED]")
    check(tmp_vault, notes, links)
    tmp_vault.add_edge("a", "c", 0.4, "next")
    check(tmp_vault, notes, {**links, ("a", "c"): (0.4, "next")})
    assert "apple---pie" not in draft.path.read_text(encoding="utf-8")
    if committed:
        for view in (tmp_vault, Vault(tmp_vault.config).load()):
            assert view.topics["a"].details == {"cookie": "[REDACTED]", "caption": "Fruit"}


def test_masked_draft_preserves_pending_link(tmp_vault):
    notes = {s: Note(s, f"Page {s}", s) for s in "abcd"}
    for slug, note in notes.items():
        save(tmp_vault, slug, note)
    registered = tmp_vault.topics["a"]
    draft = registered.model_copy(deep=True)
    registered.connects_to.append(Edge(target="c", weight=0.3, reason="pending"))
    draft.connects_to.append(Edge(target="b", weight=0.6, reason="password=pear---tart"))
    tmp_vault.save_topic(draft)
    saved = Edge(target="b", weight=0.6, reason="password=[REDACTED]")
    assert tmp_vault.edges_from("a") == [saved]
    assert tmp_vault.edges_to("b") == [("a", saved)]
    assert not tmp_vault.edges_to("c")
    tmp_vault.add_edge("a", "d", 0.4, "next")
    check(tmp_vault, notes, {
        ("a", "b"): (0.6, "password=[REDACTED]"),
        ("a", "c"): (0.3, "pending"),
        ("a", "d"): (0.4, "next"),
    })


def test_masking_preserves_prefixed_yaml_assignments(tmp_vault):
    node = TopicNode(
        slug="a", topic="id-a", description="up---down",
        recipe_password="apple---pie", tasting_note="password=pear---tart\nMore---text",
        notes=[{"sample_secret": "pear---tart", "review_token": "page-1"}],
    )
    tmp_vault.save_topic(node)
    text = node.path.read_text(encoding="utf-8")
    assert "apple---pie" not in text
    assert "pear---tart" not in text
    for saved in (node, Vault(tmp_vault.config).load().topics["a"]):
        assert saved.description == "up---down"
        assert saved.recipe_password == "[REDACTED]"
        assert saved.tasting_note == "password=[REDACTED]\nMore---text"
        assert saved.notes == [{"sample_secret": "[REDACTED]", "review_token": "page-1"}]


@pytest.mark.parametrize("destination", ["inbox/a.md", "topics/a.txt", "topics/archive/a.md"])
@pytest.mark.parametrize("outcome", ["save", "before", "after"])
def test_same_stem_copy_is_not_a_topic_edit(tmp_vault, destination, outcome):
    notes = {s: Note(s, f"Page {s}", s) for s in "abc"}
    for slug, note in notes.items():
        save(tmp_vault, slug, note)
    links = {("a", "b"): (0.6, "original")}
    tmp_vault.add_edge("a", "b", *links["a", "b"])
    original = tmp_vault.topics["a"]
    copy = original.model_copy(deep=True)
    copy.path = tmp_vault.data_path / destination
    copy.path.parent.mkdir(exist_ok=True)
    tmp_vault.save_topic(copy)
    check(tmp_vault, notes, links)

    revised = Note("copy only", "New page", "New")
    copy.description, copy.body, copy.excerpt = revised
    copy.connects_to = [Edge(target="c", weight=0.2, reason="copy")]
    replace = os.replace

    def interrupt(src, dst):
        if outcome == "after":
            replace(src, dst)
        raise InterruptedError

    if outcome == "save":
        tmp_vault.save_topic(copy)
    else:
        with patch("kindex.vault.os.replace", interrupt), pytest.raises(InterruptedError):
            tmp_vault.save_topic(copy)
    meta, body = parse_frontmatter(copy.path)
    expected = notes["a"] if outcome == "before" else revised
    assert (meta["description"], body, meta["excerpt"]) == expected
    assert meta["connects_to"][0]["target"] == ("b" if outcome == "before" else "c")
    assert tmp_vault.get("a") is original
    check(tmp_vault, notes, links)
    tmp_vault.add_edge("a", "c", 0.7, "next")
    check(tmp_vault, notes, {**links, ("a", "c"): (0.7, "next")})


@pytest.mark.parametrize("committed", [False, True])
def test_interrupted_markdown_rename_keeps_source_resolvable(tmp_vault, committed):
    for slug in "abc":
        save(tmp_vault, slug, Note(slug, f"Page {slug}", slug))
    tmp_vault.add_edge("a", "b", 0.6, "original")
    renamed = tmp_vault.config.topics_dir / "part.a.md"
    replace = os.replace

    def interrupt(src, dst):
        if committed:
            replace(src, dst)
        dst.rename(renamed)
        raise OSError("renamed")

    with patch("kindex.vault.os.replace", interrupt), pytest.raises(OSError, match="renamed"):
        tmp_vault.add_edge("a", "c", 0.7, "new")
    original = Edge(target="b", weight=0.6, reason="original")
    added = Edge(target="c", weight=0.7, reason="new")
    for view in (tmp_vault, Vault(tmp_vault.config).load()):
        assert view.all_slugs() == ["b", "c", "part.a"]
        assert view.get("a") is None
        assert view.edges_from("a") == []
        node = view.get("part.a")
        assert (node.slug, node.topic, node.path) == ("part.a", "id-a", renamed)
        assert (node.description, node.body, node.excerpt) == ("a", "Page a", "a")
        assert node.connects_to == view.edges_from("part.a") == (
            [original, added] if committed else [original]
        )
        assert view.edges_to("b") == [("part.a", original)]
        assert view.edges_to("c") == ([("part.a", added)] if committed else [])

    tmp_vault.add_edge("part.a", "c", 0.8, "retry")
    retry = Edge(target="c", weight=0.8, reason="retry")
    for view in (tmp_vault, Vault(tmp_vault.config).load()):
        assert view.get("part.a").connects_to == view.edges_from("part.a") == [original, retry]
        assert view.edges_to("c") == [("part.a", retry)]


@pytest.mark.parametrize("pending_body", [False, True])
def test_body_edit_keeps_another_writers_recovered_link(tmp_vault, pending_body):
    notes = {s: Note(s, f"Page {s}", s) for s in "abc"}
    for slug, note in notes.items():
        save(tmp_vault, slug, note)
    source = tmp_vault.topics["c"]
    revised = "New page c"
    if pending_body:
        source.body = revised
    other = Vault(tmp_vault.config).load()
    other.add_edge("c", "b", 0.4, "other writer")
    interrupted_link(tmp_vault, "a", "b")
    edge = Edge(target="b", weight=0.4, reason="other writer")
    assert tmp_vault.edges_from("c") == [edge]
    assert tmp_vault.edges_to("b") == [("c", edge)]
    assert tmp_vault.get("c") is source
    assert source.connects_to == [edge]
    if pending_body:
        assert source.body == revised
    else:
        source.body = revised
    tmp_vault.save_topic(source)
    notes["c"] = notes["c"]._replace(body=revised)
    check(tmp_vault, notes, {("c", "b"): (0.4, "other writer")})


@pytest.mark.parametrize("action", ["add", "change", "remove"])
def test_recovery_imports_disk_edits_before_next_body_save(tmp_vault, action):
    notes = {s: Note(s, f"Page {s}", s) for s in "abc"}
    for slug, note in notes.items():
        save(tmp_vault, slug, note)
    source = tmp_vault.topics["c"]
    if action != "add":
        tmp_vault.add_edge("c", "b", 0.3, "old")

    # A Markdown editor can replace a file without going through any Vault.
    links = {}
    header = ""
    if action != "remove":
        header = "connects_to:\n  - {target: b, weight: 0.4, reason: revised}\n"
        links["c", "b"] = (0.4, "revised")
    source.path.write_text(
        "---\ntopic: id-c\ntitle: Notebook\ndescription: up---down\nexcerpt: New\n"
        f"{header}---\nNew page\n",
        encoding="utf-8",
    )
    interrupted_link(tmp_vault, "a", "b")
    notes["c"] = Note("up---down", "New page", "New")
    assert tmp_vault.topics["c"] is source
    check(tmp_vault, notes, links)
    notes["c"] = notes["c"]._replace(body="Local revision")
    source.body = notes["c"].body
    tmp_vault.save_topic(source)
    check(tmp_vault, notes, links)


def test_clean_views_follow_only_their_own_directory(tmp_vault):
    from kindex.config import Config

    separate = Vault(Config(data_dir=str(tmp_vault.data_path / "second")))
    separate.ensure_dirs()
    notes = {s: Note(s, f"Page {s}", s) for s in "ab"}
    for vault in (tmp_vault, separate):
        for slug, note in notes.items():
            save(vault, slug, note)
    reader = Vault(tmp_vault.config).load()
    source = reader.topics["a"]
    tmp_vault.add_edge("a", "b", 0.4, "published")
    assert reader.topics["a"] is source
    check(reader, notes, {("a", "b"): (0.4, "published")})
    check(separate, notes, {})
    source.edge_to("b").reason = "unpublished"
    check(tmp_vault, notes, {("a", "b"): (0.4, "published")})


def test_skill_copy_does_not_publish_shared_slug_links(tmp_vault):
    for slug in "abc":
        save(tmp_vault, slug, Note(slug, f"Page {slug}", slug))
    topic = Edge(target="b", weight=0.4, reason="topic")
    skill = Edge(target="c", weight=0.6, reason="skill")
    tmp_vault.add_edge("a", "b", topic.weight, topic.reason)
    tmp_vault.save_skill(SkillNode(slug="a", skill="drawing", connects_to=[skill]))
    tmp_vault.load()
    copy = tmp_vault.skills["a"].model_copy(deep=True)
    copy.path = tmp_vault.data_path / "a.md"
    copy.connects_to.clear()
    tmp_vault.save_skill(copy)
    assert parse_frontmatter(copy.path)[0]["connects_to"] == []
    for view in (tmp_vault, Vault(tmp_vault.config).load()):
        assert view.skills["a"].connects_to == [skill]
        assert view.topics["a"].connects_to == [topic]
        assert view.edges_from("a") == [topic, skill]
        assert view.edges_to("b") == [("a", topic)]
        assert view.edges_to("c") == [("a", skill)]


def test_interruption_reading_sibling_after_replace(tmp_vault):
    notes = {s: Note(s, f"Page {s}", s) for s in "ab"}
    for slug, note in notes.items():
        save(tmp_vault, slug, note)
    sibling = tmp_vault.config.skills_dir / "a.md"

    def interrupt(path):
        if path == sibling:
            raise KeyboardInterrupt
        return parse_frontmatter(path)

    with patch("kindex.vault.parse_frontmatter", interrupt), pytest.raises(KeyboardInterrupt):
        tmp_vault.add_edge("a", "b", 0.6, "split")
    check(tmp_vault, notes, {("a", "b"): (0.6, "split")})


@pytest.mark.parametrize("write", ["save", "edge"])
def test_ordered_yaml_metadata_survives_write(tmp_vault, write):
    notes = {
        "a": Note("up\nhold---down", "First\n---\nSecond", "First"),
        "b": Note("right", "Second", "Second"),
    }
    save(tmp_vault, "b", notes["b"])
    path = tmp_vault.config.topics_dir / "a.md"
    path.write_text(
        "---\ntopic: id-a\ntitle: Notebook\ndescription: |-\n  up\n  hold---down\n"
        "excerpt: First\nsections: !!omap\n  - last: 2\n  - first: [up---down, down]\n"
        "connects_to: [{target: b, weight: 0.6, reason: split}]\n---\nFirst\n---\nSecond\n",
        encoding="utf-8",
    )
    sections = [("last", 2), ("first", ["up---down", "down"])]
    links = {("a", "b"): (0.6, "split")}
    check(tmp_vault.load(), notes, links)
    assert tmp_vault.topics["a"].sections == sections

    if write == "save":
        tmp_vault.save_topic(tmp_vault.topics["a"])
    else:
        links["a", "b"] = (0.8, "revised")
        tmp_vault.add_edge("a", "b", *links["a", "b"])
    check(tmp_vault, notes, links)
    assert tmp_vault.topics["a"].sections == sections
    assert parse_frontmatter(path)[0]["sections"] == sections


def test_ordered_yaml_with_collection_key(tmp_vault):
    path = tmp_vault.config.topics_dir / "a.md"
    path.write_text(
        "---\ntopic: id-a\ntitle: Notebook\ndescription: up---down\nexcerpt: First\n"
        "index: !!omap [{[north, south]: First}]\n---\nFirst\n",
        encoding="utf-8",
    )
    node = tmp_vault.load().topics["a"]
    assert node.index == [(["north", "south"], "First")]
    tmp_vault.save_topic(node)
    check(tmp_vault, {"a": Note("up---down", "First", "First")}, {})
    assert parse_frontmatter(path)[0]["index"] == [(["north", "south"], "First")]


def test_ordered_yaml_uses_the_same_field_masking_as_plain_mappings(tmp_vault):
    path = tmp_vault.config.topics_dir / "a.md"
    path.write_text(
        "---\ntopic: id-a\ntitle: Notebook\ndescription: up---down\nexcerpt: First\n"
        "recipe: !!omap [{cookie: apple---pie}, {sample_secret: pear---tart}, {fruit: plum}]\n"
        "---\nFirst\n",
        encoding="utf-8",
    )
    node = tmp_vault.load().topics["a"]
    tmp_vault.save_topic(node)
    expected = [("cookie", "[REDACTED]"), ("sample_secret", "[REDACTED]"), ("fruit", "plum")]
    assert node.recipe == parse_frontmatter(path)[0]["recipe"] == expected
    check(tmp_vault, {"a": Note("up---down", "First", "First")}, {})


@pytest.mark.parametrize("outcome", ["before", "after", "publication", "success"])
def test_pending_body_in_another_view_keeps_committed_edge(tmp_vault, outcome):
    notes = {s: Note(s, f"Page {s}", s) for s in "ab"}
    for slug, note in notes.items():
        save(tmp_vault, slug, note)
    reader = Vault(tmp_vault.config).load()
    draft = reader.topics["a"]
    draft.body = "Unpublished page"
    replace = os.replace

    def interrupt(src, dst):
        if outcome == "after":
            replace(src, dst)
        raise InterruptedError("interrupted")

    if outcome == "success":
        tmp_vault.add_edge("a", "b", 0.6, "split")
    elif outcome == "publication":
        # The file was replaced, but index publication still needs the
        # sibling skill's links before it can notify the second view.
        with (patch.object(tmp_vault, "_saved_links", side_effect=InterruptedError),
              pytest.raises(InterruptedError)):
            tmp_vault.add_edge("a", "b", 0.6, "split")
    else:
        with patch("kindex.vault.os.replace", interrupt), pytest.raises(InterruptedError):
            tmp_vault.add_edge("a", "b", 0.6, "split")

    links = {} if outcome == "before" else {("a", "b"): (0.6, "split")}
    check(tmp_vault, notes, links)
    assert reader.topics["a"] is draft
    assert draft.body == "Unpublished page"
    assert draft.connects_to == reader.edges_from("a") == tmp_vault.edges_from("a")
    assert reader.edges_to("b") == tmp_vault.edges_to("b")
    reader.save_topic(draft)
    notes["a"] = notes["a"]._replace(body="Unpublished page")
    check(reader, notes, links)
    check(tmp_vault, notes, links)


@pytest.mark.parametrize("direction", ["from", "to"])
def test_retargeted_lookup_cannot_break_interrupted_save(tmp_vault, direction):
    notes = {s: Note(s, f"Page {s}", s) for s in "abc"}
    for slug, note in notes.items():
        save(tmp_vault, slug, note)
    tmp_vault.add_edge("a", "b", 0.6, "split")
    edge = tmp_vault.edges_from("a")[0] if direction == "from" else tmp_vault.edges_to("b")[0][1]
    edge.target = "c"
    replace = os.replace
    interruption = InterruptedError("interrupted after replacement")

    def interrupt(src, dst):
        replace(src, dst)
        raise interruption

    with patch("kindex.vault.os.replace", interrupt), pytest.raises(InterruptedError) as raised:
        tmp_vault.add_edge("a", "c", 0.7, "next")
    assert raised.value is interruption
    check(tmp_vault, notes, {("a", "b"): (0.6, "split"), ("a", "c"): (0.7, "next")})


@pytest.mark.parametrize("destination", ["First.md", "renamed.md", "first.txt", None])
@pytest.mark.parametrize("committed", [False, True])
def test_open_views_follow_source_move_or_removal(tmp_vault, destination, committed):
    for slug in ("first", "b", "c"):
        save(tmp_vault, slug, Note(slug, f"Page {slug}", slug))
    old = Edge(target="b", weight=0.4, reason="original")
    new = Edge(target="c", weight=0.6, reason="split")
    tmp_vault.add_edge("first", "b", old.weight, old.reason)
    reader = Vault(tmp_vault.config).load()
    moved = tmp_vault.config.topics_dir / destination if destination else None
    replace = os.replace

    def interrupt(src, dst):
        if committed:
            replace(src, dst)
        if moved is None:
            dst.unlink()
        else:
            dst.rename(moved)
        raise InterruptedError("moved")

    with patch("kindex.vault.os.replace", interrupt), pytest.raises(InterruptedError, match="moved"):
        tmp_vault.add_edge("first", "c", new.weight, new.reason)

    # A case-only rename can leave the old spelling readable, even though
    # the directory and a fresh load contain just the new spelling.
    present = moved is not None and moved.suffix == ".md"
    for view in (tmp_vault, reader, Vault(tmp_vault.config).load()):
        assert view.edges_to("b") == ([(moved.stem, old)] if present else [])
        assert view.edges_to("c") == ([(moved.stem, new)] if present and committed else [])
        assert view.get("first") is None
        assert view.edges_from("first") == []
        assert view.all_slugs() == sorted(["b", "c", moved.stem] if present else ["b", "c"])
        if present:
            node = view.topics[moved.stem]
            assert (node.slug, node.path, node.topic) == (moved.stem, moved, "id-first")
            assert (node.description, node.body, node.excerpt) == ("first", "Page first", "first")
            assert node.connects_to == view.edges_from(moved.stem) == (
                [old, new] if committed else [old]
            )


def test_retry_after_case_rename_keeps_original_skill_separate(tmp_vault):
    for slug in ("first", "b"):
        save(tmp_vault, slug, Note(slug, f"Page {slug}", slug))
    skill = Edge(target="b", weight=0.4, reason="skill")
    tmp_vault.save_skill(SkillNode(slug="first", connects_to=[skill]))
    reader = Vault(tmp_vault.config).load()

    def interrupt(src, dst):
        dst.rename(dst.with_name("First.md"))
        raise InterruptedError("renamed topic")

    with patch("kindex.vault.os.replace", interrupt), pytest.raises(InterruptedError):
        tmp_vault.add_edge("first", "b", 0.6, "split")
    retry = Edge(target="b", weight=0.7, reason="retry")
    reader.add_edge("First", "b", retry.weight, retry.reason)
    for view in (tmp_vault, reader, Vault(tmp_vault.config).load()):
        assert view.edges_from("first") == [skill]
        assert view.edges_from("First") == [retry]
        assert view.edges_to("b") == [("First", retry), ("first", skill)]


@pytest.mark.parametrize("outcome", ["before", "after", "success"])
def test_view_open_before_split_sees_new_source(tmp_vault, outcome):
    save(tmp_vault, "a", Note("whole", "First\nSecond", "First"))
    reader = Vault(tmp_vault.config).load()
    notes = {"a": Note("left", "First", "First"), "b": Note("right", "Second", "Second")}
    for slug, note in notes.items():
        save(tmp_vault, slug, note)
    replace = os.replace

    def interrupt(src, dst):
        if outcome == "after":
            replace(src, dst)
        raise InterruptedError("split")

    if outcome == "success":
        tmp_vault.add_edge("b", "a", 0.6, "split")
    else:
        with patch("kindex.vault.os.replace", interrupt), pytest.raises(InterruptedError):
            tmp_vault.add_edge("b", "a", 0.6, "split")
    links = {} if outcome == "before" else {("b", "a"): (0.6, "split")}
    check(tmp_vault, notes, links)
    check(reader, notes, links)


@pytest.mark.parametrize("pending_body", [False, True])
def test_other_view_body_save_keeps_recovered_markdown_link(tmp_vault, pending_body):
    notes = {s: Note(s, f"Page {s}", s) for s in "abc"}
    for slug, note in notes.items():
        save(tmp_vault, slug, note)
    reader = Vault(tmp_vault.config).load()
    draft = reader.topics["c"]
    if pending_body:
        draft.body = "Local revision"
    draft.path.write_text(
        "---\ntopic: id-c\ntitle: Notebook\ndescription: up---down\nexcerpt: New\n"
        "connects_to: [{target: b, weight: 0.4, reason: editor}]\n---\nNew page\n",
        encoding="utf-8",
    )
    interrupted_link(tmp_vault, "a", "b")
    notes["c"] = Note("up---down", "New page", "New")
    links = {("c", "b"): (0.4, "editor")}
    check(tmp_vault, notes, links)
    assert reader.topics["c"] is draft
    assert draft.body == ("Local revision" if pending_body else "New page")
    assert draft.connects_to == reader.edges_from("c") == tmp_vault.edges_from("c")
    assert reader.edges_to("b") == tmp_vault.edges_to("b")
    if pending_body:
        # Both writers changed the body. Accept the editor's version on
        # this draft before applying the local revision to the new page.
        with pytest.raises(ValueError, match="conflict.*c.md"):
            reader.save_topic(draft)
        assert draft.body == "Local revision"
        check(tmp_vault, notes, links)
        draft.body = notes["c"].body
        reader.save_topic(draft)
        check(reader, notes, links)
    draft.body = "Local revision"
    reader.save_topic(draft)
    notes["c"] = notes["c"]._replace(body=draft.body)
    check(reader, notes, links)
    check(tmp_vault, notes, links)


@pytest.mark.parametrize("selection", ["config", "symlink"])
def test_reloaded_view_writes_only_to_selected_notebook(tmp_path, selection):
    from kindex.config import Config

    first, second = (Vault(Config(data_dir=str(tmp_path / name))) for name in ("one", "two"))
    notes = {s: Note(s, f"Page {s}", s) for s in "ab"}
    for vault, weight in ((first, 0.2), (second, 0.8)):
        vault.ensure_dirs()
        for slug, note in notes.items():
            save(vault, slug, note)
        vault.add_edge("a", "b", weight, "original")

    selected = tmp_path / "selected"
    if selection == "symlink":
        selected.symlink_to(first.data_path, target_is_directory=True)
        reader = Vault(Config(data_dir=str(selected))).load()
        selected.unlink()
        selected.symlink_to(second.data_path, target_is_directory=True)
    else:
        reader = Vault(first.config.model_copy()).load()
        reader.config.data_dir = second.config.data_dir
    reader.load()
    interrupted_link(first, "a", "b")
    reader.add_edge("a", "b", 0.9, "revised")
    check(first, notes, {("a", "b"): (0.2, "original")})
    for view in (second, reader):
        assert view.topics["a"].path == second.config.topics_dir / "a.md"
        check(view, notes, {("a", "b"): (0.9, "revised")})


@pytest.mark.parametrize("obstruction", [False, True])
def test_directory_move_during_replace(tmp_vault, obstruction):
    for slug in "ab":
        save(tmp_vault, slug, Note(slug, "Page", slug))
    tmp_vault.add_edge("a", "b", 0.4, "original")
    skill = Edge(target="b", weight=0.2, reason="skill")
    tmp_vault.save_skill(SkillNode(slug="a", connects_to=[skill]))
    reader = Vault(tmp_vault.config).load()
    replace = os.replace

    def move_then_replace(src, dst):
        dst.parent.rename(dst.parent.with_name("moved"))
        if obstruction:
            dst.parent.write_text("Moving", encoding="utf-8")
        replace(src, dst)

    error = NotADirectoryError if obstruction else FileNotFoundError
    with patch("kindex.vault.os.replace", move_then_replace), pytest.raises(error):
        tmp_vault.add_edge("a", "b", 0.7, "revised")
    for view in (tmp_vault, reader, Vault(tmp_vault.config).load()):
        assert view.topics == {}
        assert view.get("a") is view.skills["a"]
        assert view.edges_from("a") == [skill]
        assert view.edges_to("b") == [("a", skill)]


@pytest.mark.parametrize("writer", ["editor", "vault"])
@pytest.mark.parametrize("interrupted_source", ["a", "c"])
def test_pending_parallel_link_order_survives_recovery(tmp_vault, writer, interrupted_source):
    for slug in "abc":
        save(tmp_vault, slug, Note(slug, "Page", slug))
    source = tmp_vault.topics["a"]
    first = Edge(target="b", weight=0.2, reason="first")
    second = Edge(target="b", weight=0.4, reason="second")
    other = Edge(target="c", weight=0.6, reason="other")
    source.connects_to = [first.model_copy(), second.model_copy()]
    tmp_vault.save_topic(source)
    source.connects_to.reverse()
    if writer == "editor":
        source.path.write_text(
            "---\ntopic: id-a\nconnects_to:\n"
            "- {target: b, weight: 0.2, reason: first}\n"
            "- {target: b, weight: 0.4, reason: second}\n"
            "- {target: c, weight: 0.6, reason: other}\n---\nPage\n", encoding="utf-8",
        )
    else:
        Vault(tmp_vault.config).load().add_edge("a", "c", other.weight, other.reason)
    interrupted_link(tmp_vault, interrupted_source, "b")
    assert tmp_vault.edges_from("a") == [first, second, other]
    assert tmp_vault.edges_to("b") == [("a", first), ("a", second)]
    assert source.edge_to("b") == second

    revised = Edge(target="b", weight=0.9, reason="revised")
    tmp_vault.add_edge("a", "b", revised.weight, revised.reason)
    for view in (tmp_vault, Vault(tmp_vault.config).load()):
        assert view.topics["a"].connects_to == view.edges_from("a") == [revised, first, other]
        assert view.edges_to("b") == [("a", revised), ("a", first)]
        assert view.edges_to("c") == [("a", other)]


@pytest.mark.parametrize("number", [1, 2])
def test_retry_preserves_editor_yaml_types(tmp_vault, number):
    save(tmp_vault, "b", Note("right", "Second", "Second"))
    path = tmp_vault.config.topics_dir / "a.md"
    text = "---\ntopic: id-a\nflag: true\noptions: {flags: [true]}\n---\nFirst\n"
    path.write_text(text, encoding="utf-8")
    reader = Vault(tmp_vault.config).load()
    tmp_vault.load()
    path.write_text(text.replace("true", str(number)), encoding="utf-8")
    interrupted_link(tmp_vault, "a", "b")
    tmp_vault.add_edge("a", "b", 0.6, "retry")
    for view in (tmp_vault, reader, Vault(tmp_vault.config).load()):
        source = view.topics["a"]
        for value in (source.flag, source.options["flags"][0]):
            assert type(value) is int and value == number
        assert view.edges_to("b") == [("a", Edge(target="b", weight=0.6, reason="retry"))]


@pytest.mark.parametrize("alias", ["symlink", "hardlink"])
def test_retry_updates_only_aliases_following_replacement(tmp_vault, alias):
    for slug in "ab":
        save(tmp_vault, slug, Note(slug, "Page", slug))
    original = Edge(target="b", weight=0.4, reason="original")
    revised = Edge(target="b", weight=0.7, reason="retry")
    tmp_vault.add_edge("a", "b", original.weight, original.reason)
    source = tmp_vault.topics["a"].path
    alternate = source.with_name("alias.md")
    if alias == "symlink":
        alternate.symlink_to(source.name)
    else:
        alternate.hardlink_to(source)
    reader = Vault(tmp_vault.config).load()
    interrupted_link(tmp_vault, "a", "b")
    tmp_vault.add_edge("a", "b", revised.weight, revised.reason)
    expected = revised if alias == "symlink" else original
    for view in (tmp_vault, reader, Vault(tmp_vault.config).load()):
        assert view.topics["alias"].path == alternate
        assert view.topics["alias"].connects_to == view.edges_from("alias") == [expected]
        assert view.edges_from("a") == [revised]
        assert view.edges_to("b") == [("a", revised), ("alias", expected)]


@pytest.mark.parametrize("outcome", ["before", "after", "success"])
def test_resolved_topic_symlink_keeps_indexed_name(tmp_vault, outcome):
    notes = {s: Note(s, f"Page {s}", s) for s in "ab"}
    for slug, note in notes.items():
        save(tmp_vault, slug, note)
    alias = tmp_vault.topics["a"].path
    backing = tmp_vault.data_path / "backing.md"
    alias.rename(backing)
    alias.symlink_to(backing)
    source = tmp_vault.load().topics["a"]
    reader = Vault(tmp_vault.config).load()
    # A client can normalize the editable path before following the link.
    source.path = source.path.resolve()
    replace = os.replace

    def interrupt(src, dst):
        if outcome == "after":
            replace(src, dst)
        raise InterruptedError("split")

    if outcome == "success":
        tmp_vault.add_edge("a", "b", 0.6, "split")
    else:
        with patch("kindex.vault.os.replace", interrupt), pytest.raises(InterruptedError):
            tmp_vault.add_edge("a", "b", 0.6, "split")

    links = {} if outcome == "before" else {("a", "b"): (0.6, "split")}
    assert alias.is_symlink()
    for view in (tmp_vault, reader):
        check(view, notes, links)
    tmp_vault.add_edge("a", "b", 0.7, "retry")
    assert alias.is_symlink()
    assert parse_frontmatter(backing)[0]["connects_to"] == [
        {"target": "b", "weight": 0.7, "reason": "retry"}
    ]
    for view in (tmp_vault, reader):
        check(view, notes, {("a", "b"): (0.7, "retry")})


@pytest.mark.parametrize("action", ["copy", "reuse", "register", "other_view"])
def test_split_using_second_filename_keeps_source_independent(tmp_vault, action):
    notes = {"a": Note("left", "First", "First"), "b": Note("right", "Second", "Second")}
    save(tmp_vault, "a", notes["a"])
    source = tmp_vault.load().topics["a"]
    other = Vault(tmp_vault.config).load()
    writer = other if action == "other_view" else tmp_vault
    draft = source.model_copy(deep=True) if action == "copy" else source
    draft.path = source.path.with_name("b.md")
    draft.topic = "id-b"
    draft.description, draft.body, draft.excerpt = notes["b"]
    if action == "register":
        draft.slug = "b"
        tmp_vault.topics["b"] = draft
    writer.save_topic(draft)
    check(tmp_vault, notes, {})
    replace = os.replace

    def interrupt(src, dst):
        replace(src, dst)
        raise InterruptedError("after split")

    with patch("kindex.vault.os.replace", interrupt), pytest.raises(InterruptedError):
        tmp_vault.add_edge("a", "b", 0.6, "split")
    assert tmp_vault.topics["a"] is not tmp_vault.topics["b"]
    for view in (tmp_vault, other):
        check(view, notes, {("a", "b"): (0.6, "split")})


@pytest.mark.parametrize("committed", [False, True])
def test_switching_notebooks_during_replace_cannot_redirect_a_reader(tmp_path, committed):
    from kindex.config import Config

    first, second = (Vault(Config(data_dir=str(tmp_path / name))) for name in ("one", "two"))
    notes = {s: Note(s, f"Page {s}", s) for s in "ab"}
    other = {s: Note(s, f"Other {s}", s) for s in "ab"}
    for vault, pages in ((first, notes), (second, other)):
        vault.ensure_dirs()
        for slug, note in pages.items():
            save(vault, slug, note)
    second.add_edge("a", "b", 0.2, "other")
    untouched = second.topics["a"].path.read_bytes()
    selected = tmp_path / "selected"
    selected.symlink_to(first.data_path, target_is_directory=True)
    writer = Vault(Config(data_dir=str(selected))).load()
    replace = os.replace

    def switch(src, dst):
        if committed:
            replace(src, dst)
        selected.unlink()
        selected.symlink_to(second.data_path, target_is_directory=True)
        raise InterruptedError("switched")

    with patch("kindex.vault.os.replace", switch), pytest.raises(InterruptedError, match="switched"):
        writer.add_edge("a", "b", 0.6, "split")

    # A subsequent save by a reader with a fixed data_dir must stay there.
    notes["a"] = notes["a"]._replace(body="Local revision")
    first.topics["a"].body = notes["a"].body
    first.save_topic(first.topics["a"])
    assert second.topics["a"].path.read_bytes() == untouched
    check(first, notes, {("a", "b"): (0.6, "split")} if committed else {})
    assert writer.topics["a"].path == first.config.topics_dir / "a.md"
    assert writer.edges_from("a") == first.edges_from("a")
    assert writer.edges_to("b") == first.edges_to("b")
    for view in (second, writer.load()):
        check(view, other, {("a", "b"): (0.2, "other")})


@pytest.mark.parametrize("committed", [False, True])
def test_recursive_yaml_alias_during_recovery(tmp_vault, committed):
    notes = {s: Note(s, f"Page {s}", s) for s in "abc"}
    for slug, note in notes.items():
        save(tmp_vault, slug, note)
    path = tmp_vault.topics["c"].path
    text = path.read_text(encoding="utf-8").replace(
        "---\n", "---\ndetails: &loop {self: *loop, flag: true}\nitems: &items [*items]\n", 1
    )
    path.write_text(text, encoding="utf-8")
    tmp_vault.load()
    reader = Vault(tmp_vault.config).load()
    # Recovery must still notice a change after the recursive reference.
    path.write_text(text.replace("flag: true", "flag: 1"), encoding="utf-8")
    replace = os.replace
    interruption = InterruptedError("interrupted")

    def interrupt(src, dst):
        if committed:
            replace(src, dst)
        raise interruption

    with patch("kindex.vault.os.replace", interrupt), pytest.raises(InterruptedError) as raised:
        tmp_vault.add_edge("a", "b", 0.6, "split")
    assert raised.value is interruption
    for view in (tmp_vault, reader):
        check(view, notes, {("a", "b"): (0.6, "split")} if committed else {})
        details = view.topics["c"].details
        assert details["self"] is details
        assert type(details["flag"]) is int and details["flag"] == 1
        items = view.topics["c"].items
        assert items[0] is items


@pytest.mark.parametrize("write", ["save", "edge"])
@pytest.mark.parametrize("recursive", [False, True])
def test_yaml_aliases_survive_write(tmp_vault, write, recursive):
    path = tmp_vault.config.topics_dir / "a.md"
    references = "self: *details, " if recursive else ""
    path.write_text(
        "---\ntopic: id-a\ntitle: Notebook\ndescription: up---down\nexcerpt: First\n"
        f"details: &details {{{references}label: First}}\ncopy_of_details: *details\n"
        + ("items: &items [*items]\n" if recursive else "")
        + "---\nFirst\n",
        encoding="utf-8",
    )
    notes = {"a": Note("up---down", "First", "First"), "b": Note("right", "Second", "Second")}
    save(tmp_vault, "b", notes["b"])
    source = tmp_vault.load().topics["a"]
    reader = Vault(tmp_vault.config).load()
    assert source.details is source.copy_of_details
    source.details["label"] = "Revised"
    links = {}
    if write == "save":
        tmp_vault.save_topic(source)
    else:
        links["a", "b"] = (0.6, "split")
        tmp_vault.add_edge("a", "b", *links["a", "b"])

    check(tmp_vault, notes, links)
    for view in (tmp_vault, reader, Vault(tmp_vault.config).load()):
        node = view.topics["a"]
        assert node.details["label"] == "Revised"
        assert node.copy_of_details is node.details
        if recursive:
            assert node.details["self"] is node.details
            assert node.items[0] is node.items
        node.copy_of_details["label"] = "Next"
        assert node.details["label"] == "Next"


@pytest.mark.parametrize("shared", [False, True])
def test_editor_changes_only_yaml_aliases(tmp_vault, shared):
    path = tmp_vault.config.topics_dir / "a.md"

    def edit(share):
        second = "*first" if share else "{label: First}"
        path.write_text(
            f"---\ntopic: id-a\nfirst: &first {{label: First}}\nsecond: {second}\n---\nPage\n",
            encoding="utf-8",
        )

    save(tmp_vault, "b", Note("right", "Second", "Second"))
    edit(not shared)
    tmp_vault.load()
    reader = Vault(tmp_vault.config).load()
    edit(shared)
    tmp_vault.add_edge("a", "b", 0.6, "split")
    edge = Edge(target="b", weight=0.6, reason="split")
    for view in (tmp_vault, reader, Vault(tmp_vault.config).load()):
        node = view.topics["a"]
        assert (node.first is node.second) is shared
        assert node.first == node.second == {"label": "First"}
        assert view.edges_from("a") == [edge]
        assert view.edges_to("b") == [("a", edge)]


def test_redaction_follows_recursive_and_shared_yaml_fields(tmp_vault):
    path = tmp_vault.config.topics_dir / "a.md"
    path.write_text(
        "---\ntopic: id-a\ndetails: &loop {self: *loop, label: First, sample_secret: pear}\n"
        "alternate: *loop\nitems: &items [plum, *items]\ncredentials: *items\n---\nPage\n",
        encoding="utf-8",
    )
    source = tmp_vault.load().topics["a"]
    reader = Vault(tmp_vault.config).load()
    tmp_vault.save_topic(source)
    text = path.read_text(encoding="utf-8")
    assert "pear" not in text and "plum" not in text
    for view in (tmp_vault, reader, Vault(tmp_vault.config).load()):
        node = view.topics["a"]
        assert node.details is node.alternate is node.details["self"]
        assert node.details["label"] == "First"
        assert node.details["sample_secret"] == "[REDACTED]"
        assert node.items is node.credentials is node.items[1]
        assert node.items[0] == "[REDACTED]"


@pytest.mark.parametrize("write", ["save", "edge"])
def test_unchanged_nan_weight_is_not_an_edit(tmp_vault, write):
    path = tmp_vault.config.topics_dir / "a.md"
    path.write_text("---\ntopic: id-a\nweight: .nan\n---\nFirst\n", encoding="utf-8")
    save(tmp_vault, "b", Note("right", "Second", "Second"))
    source = tmp_vault.load().topics["a"]
    source.body = "Revised"
    if write == "save":
        tmp_vault.save_topic(source)
    else:
        tmp_vault.add_edge("a", "b", 0.6, "split")
    links = [Edge(target="b", weight=0.6, reason="split")] if write == "edge" else []
    for view in (tmp_vault, Vault(tmp_vault.config).load()):
        assert math.isnan(view.topics["a"].weight)
        assert view.topics["a"].body == "Revised"
        assert view.edges_from("a") == links
        assert view.edges_to("b") == [("a", edge) for edge in links]


@pytest.mark.parametrize("registered", [False, True])
@pytest.mark.parametrize("copy", ["shallow", "list", "deep"])
@pytest.mark.parametrize("update", [False, True])
def test_split_copy_keeps_its_own_links(tmp_vault, copy, update, registered):
    notes = {s: Note(s, f"Page {s}", s) for s in "abc"}
    for slug in ("a", "c"):
        save(tmp_vault, slug, notes[slug])
    links = {}
    if update:
        links["a", "c"] = links["b", "c"] = (0.2, "original")
        tmp_vault.add_edge("a", "c", *links["a", "c"])
    source = tmp_vault.topics["a"]
    split = source.model_copy(deep=True) if copy == "deep" else source.model_copy()
    if copy == "list":
        split.connects_to = list(source.connects_to)
    split.path = source.path.with_name("b.md")
    split.slug, split.topic = "b", "id-b"
    split.description, split.body, split.excerpt = notes["b"]
    if registered:
        save(tmp_vault, "b", Note("blank", "", ""))
        tmp_vault.topics["b"] = split
    tmp_vault.save_topic(split)
    check(tmp_vault, notes, links)

    target = "c" if update else "b"
    links["a", target] = (0.6, "split")
    tmp_vault.add_edge("a", target, *links["a", target])
    check(tmp_vault, notes, links)
    notes["b"] = notes["b"]._replace(body="Edited split")
    split.body = notes["b"].body
    tmp_vault.save_topic(split)
    check(tmp_vault, notes, links)


def test_shallow_copy_into_another_notebook(tmp_vault):
    from kindex.config import Config

    other = Vault(Config(data_dir=str(tmp_vault.data_path / "other")))
    other.ensure_dirs()
    notes = {s: Note(s, f"Page {s}", s) for s in "ab"}
    for slug, note in notes.items():
        save(tmp_vault, slug, note)
        other.save_topic(tmp_vault.topics[slug].model_copy(update={"path": None}))

    tmp_vault.add_edge("a", "b", 0.6, "split")
    draft = other.topics["a"]
    revised = notes["a"]._replace(body="Local revision")
    draft.body = revised.body
    other.save_topic(draft)
    check(other, {**notes, "a": revised}, {})
    check(tmp_vault, notes, {("a", "b"): (0.6, "split")})


@pytest.mark.parametrize("rename_first", [False, True])
def test_case_variant_save_matches_directory_entries(tmp_vault, rename_first):
    save(tmp_vault, "note", Note("old", "First", "First"))
    save(tmp_vault, "b", Note("target", "Second", "Second"))
    tmp_vault.add_edge("note", "b", 0.6, "old")
    reader = Vault(tmp_vault.config).load()
    original = tmp_vault.topics["note"].path
    destination = original.with_name("Note.md")
    if rename_first:
        # Exercise the replacement on case-sensitive filesystems too.
        original.rename(destination)
    replaces_original = destination.exists()
    revised = Note("new", "Replacement", "New")
    save(tmp_vault, "Note", revised)

    names = {path.stem for path in original.parent.glob("*.md")}
    assert len(names) == (2 if replaces_original else 3)
    old = Edge(target="b", weight=0.6, reason="old")
    for view in (tmp_vault, reader, Vault(tmp_vault.config).load()):
        assert set(view.topics) == names
        assert view.edges_to("b") == ([] if replaces_original else [("note", old)])
        assert view.edges_from("note") == ([] if replaces_original else [old])
        assert view.edges_from("Note") == []
        slug = "Note" if "Note" in names else "note"
        replacement = view.topics[slug]
        assert (replacement.slug, replacement.topic) == (slug, "id-Note")
        assert (replacement.description, replacement.body, replacement.excerpt) == revised
        assert replacement.connects_to == []


def _competing_writer(directory, edit_note, notes, links, channel):
    """Load the old page while the first process is ready to replace it."""
    from kindex import budget
    from kindex.config import Config

    vault = Vault(Config(data_dir=str(directory))).load()
    lock = budget._lock_file

    def observe_lock(fd):
        # Release the first writer only on real contention. An unlocked
        # implementation finishes the second write before the first resumes.
        if budget.fcntl is not None:
            with pytest.raises(BlockingIOError):
                budget.fcntl.flock(fd, budget.fcntl.LOCK_EX | budget.fcntl.LOCK_NB)
        else:
            with pytest.raises(OSError):
                budget.msvcrt.locking(fd, budget.msvcrt.LK_NBLCK, 1)
        channel.send("blocked")
        lock(fd)

    with channel, patch.object(budget, "_lock_file", observe_lock):
        if edit_note:
            save(vault, "a", notes["a"])
        else:
            vault.add_edge("a", "b", *links["a", "b"])
        channel.send("saved")
        check(vault, notes, links)


@pytest.mark.parametrize("first", ["note", "edge"])
def test_process_writers_merge_under_one_lock(tmp_vault, first):
    save(tmp_vault, "a", Note("left", "First", "First"))
    save(tmp_vault, "b", Note("right", "Second", "Second"))
    notes = {"a": Note("up\nhold---down", "New page", "New"),
             "b": Note("right", "Second", "Second")}
    links = {("a", "b"): (0.6, "split")}
    context = multiprocessing.get_context("spawn")
    reader, sender = context.Pipe(duplex=False)
    peer = context.Process(
        target=_competing_writer, args=(tmp_vault.data_path, first == "edge", notes, links, sender)
    )
    write = tmp_vault._atomic_write
    events = []

    def staged(path, content):
        peer.start()
        sender.close()
        assert reader.poll(10), "second writer neither blocked nor finished"
        events.append(reader.recv())
        write(path, content)

    try:
        with patch.object(tmp_vault, "_atomic_write", staged):
            if first == "note":
                save(tmp_vault, "a", notes["a"])
            else:
                tmp_vault.add_edge("a", "b", *links["a", "b"])
    finally:
        if peer.pid is not None:
            peer.join(10)
            if peer.is_alive():
                peer.terminate()
                peer.join()
        reader.close()
        sender.close()
    check(tmp_vault.load(), notes, links)
    assert peer.exitcode == 0
    assert events == ["blocked"]


@pytest.mark.parametrize("operation", ["edge", "save", "copy", "recovery"])
def test_divergent_note_edit_requires_resolution(tmp_vault, operation):
    notes = {slug: Note(slug, f"Page {slug}", slug) for slug in "abc"}
    for slug, note in notes.items():
        save(tmp_vault, slug, note)
    other = Vault(tmp_vault.config).load()
    draft = tmp_vault.topics["a"]
    if operation == "copy":
        draft = draft.model_copy(deep=True)
    draft.description = "Unpublished revision"
    notes["a"] = Note("up---down", "Revised page", "Revised")
    save(other, "a", notes["a"])
    links = {("a", "b"): (0.6, "published")}
    other.add_edge("a", "b", *links["a", "b"])
    original = draft.path.read_bytes()
    if operation == "recovery":
        interrupted_link(tmp_vault, "b", "c")

    for _ in range(2):
        with pytest.raises(ValueError, match="conflict.*a.md"):
            if operation == "edge":
                tmp_vault.add_edge("a", "c", 0.7, "split")
            else:
                tmp_vault.save_topic(draft)
        assert draft.path.read_bytes() == original
        assert draft.description == "Unpublished revision"
        assert tmp_vault.edges_from("a") == other.edges_from("a")
        for slug in notes:
            assert tmp_vault.edges_to(slug) == other.edges_to(slug)
        check(other, notes, links)

    tmp_vault.load()
    links["a", "c"] = (0.7, "split")
    tmp_vault.add_edge("a", "c", *links["a", "c"])
    check(tmp_vault, notes, links)
    check(other, notes, links)


@pytest.mark.parametrize("copy", [False, True])
def test_save_merges_independent_edit_from_older_draft(tmp_vault, copy):
    notes = {slug: Note(slug, f"Page {slug}", slug) for slug in "ab"}
    for slug, note in notes.items():
        save(tmp_vault, slug, note)
    other = Vault(tmp_vault.config).load()
    draft = tmp_vault.topics["a"].model_copy(deep=copy)
    draft.excerpt = "Local excerpt"
    notes["a"] = Note("up---down", "Revised page", "a")
    save(other, "a", notes["a"])
    links = {("a", "b"): (0.6, "published")}
    other.add_edge("a", "b", *links["a", "b"])

    tmp_vault.save_topic(draft)
    notes["a"] = notes["a"]._replace(excerpt="Local excerpt")
    check(tmp_vault, notes, links)
    check(other, notes, links)
    assert "_vault_base" not in parse_frontmatter(draft.path)[0]
    assert "Page a" not in draft.path.read_text(encoding="utf-8")


@pytest.mark.parametrize("edit", ["reason", "weight", "remove_here", "remove_elsewhere"])
def test_divergent_link_edits_do_not_overwrite_each_other(tmp_vault, edit):
    notes = {slug: Note(slug, f"Page {slug}", slug) for slug in "abc"}
    for slug, note in notes.items():
        save(tmp_vault, slug, note)
    tmp_vault.add_edge("a", "b", 0.2, "original")
    other = Vault(tmp_vault.config).load()
    draft = tmp_vault.topics["a"]
    if edit == "remove_here":
        draft.connects_to.clear()
    elif edit == "weight":
        draft.edge_to("b").weight = 0.5
    else:
        draft.edge_to("b").reason = "draft"
    pending = [link.model_copy() for link in draft.connects_to]
    links = {}
    if edit == "remove_elsewhere":
        other.topics["a"].connects_to.clear()
        other.save_topic(other.topics["a"])
    else:
        links["a", "b"] = (0.8, "published")
        other.add_edge("a", "b", *links["a", "b"])

    with pytest.raises(ValueError, match="conflict.*a.md"):
        tmp_vault.add_edge("a", "c", 0.7, "split")
    assert draft.connects_to == pending
    assert tmp_vault.edges_from("a") == other.edges_from("a")
    assert tmp_vault.edges_to("b") == other.edges_to("b")
    assert tmp_vault.edges_to("c") == []
    check(other, notes, links)


@pytest.mark.parametrize("action", ["edge", "save"])
def test_removed_page_is_not_recreated_by_stale_writer(tmp_vault, action):
    for slug in "ab":
        save(tmp_vault, slug, Note(slug, f"Page {slug}", slug))
    tmp_vault.add_edge("a", "b", 0.6, "original")
    other = Vault(tmp_vault.config).load()
    source = tmp_vault.topics["a"]
    source.path.rename(source.path.with_suffix(".bak"))
    with pytest.raises(FileNotFoundError):
        if action == "edge":
            tmp_vault.add_edge("a", "b", 0.7, "revised")
        else:
            tmp_vault.save_topic(source)
    assert not source.path.exists()
    for view in (tmp_vault, other):
        assert view.edges_from("a") == []
        check(view, {"b": Note("b", "Page b", "b")}, {})


@pytest.mark.parametrize("conflict", [False, True])
def test_skill_save_rechecks_the_file_before_writing(tmp_vault, conflict):
    save(tmp_vault, "b", Note("right", "Second", "Second"))
    source = SkillNode(slug="a", skill="drawing", body="Original")
    tmp_vault.save_skill(source)
    source.body = "Local"
    body = "Remote" if conflict else "Original"
    source.path.write_text(
        "---\nskill: drawing\nlevel: expert\n"
        f"connects_to: [{{target: b, reason: practice}}]\n---\n{body}\n", encoding="utf-8",
    )
    if conflict:
        with pytest.raises(ValueError, match="conflict.*a.md"):
            tmp_vault.save_skill(source)
    else:
        tmp_vault.save_skill(source)
    assert source.body == "Local"
    fresh = Vault(tmp_vault.config).load()
    assert fresh.skills["a"].body == ("Remote" if conflict else "Local")
    expected = Edge(target="b", reason="practice")
    for view in (tmp_vault, fresh):
        assert view.skills["a"].level == "expert"
        assert view.skills["a"].connects_to == view.edges_from("a") == [expected]
        assert view.edges_to("b") == [("a", expected)]


@pytest.mark.parametrize("writer", ["view", "editor"])
def test_two_splits_choose_the_same_new_filename(tmp_vault, writer):
    notes = {"a": Note("left", "First", "First"), "b": Note("right", "Second", "Second")}
    save(tmp_vault, "a", notes["a"])
    draft = TopicNode(slug="b", topic="id-b", title="Notebook", description="draft", body="Third")
    tmp_vault.topics["b"] = draft
    path = tmp_vault.config.topics_dir / "b.md"
    if writer == "view":
        save(Vault(tmp_vault.config).load(), "b", notes["b"])
    else:
        path.write_text(
            "---\ntopic: id-b\ntitle: Notebook\ndescription: right\nexcerpt: Second\n"
            "---\nSecond\n", encoding="utf-8",
        )

    with pytest.raises(ValueError, match="conflict.*b.md"):
        tmp_vault.add_edge("b", "a", 0.6, "unpublished split")
    assert (draft.description, draft.body) == ("draft", "Third")
    assert tmp_vault.edges_from("b") == tmp_vault.edges_to("a") == []
    check(tmp_vault.load(), notes, {})


def test_missing_edge_source_does_not_initialize_a_notebook(tmp_path):
    from kindex.config import Config

    directory = tmp_path / "absent"
    vault = Vault(Config(data_dir=str(directory))).load()
    with pytest.raises(KeyError, match="not found"):
        vault.add_edge("a", "b", 0.6, "split")
    assert not directory.exists()


@pytest.mark.parametrize("before, after", [
    ("\n", "\n"), ("\r", "\n"), ("\n", "\r"), ("\r", "\r"), ("\r\n", "\r\n"),
])
def test_import_mixed_fence_endings(tmp_vault, before, after):
    notes = {"a": Note("left", "First\n---\nSecond", "First"), "b": Note("right", "End", "End")}
    save(tmp_vault, "b", notes["b"])
    path = tmp_vault.config.topics_dir / "a.md"
    path.write_bytes((
        "---\ntopic: id-a\ntitle: Notebook\ndescription: left\nexcerpt: First\n"
        "connects_to: [{target: b, weight: 0.6, reason: split}]"
        f"{before}---{after}First{after}---\nSecond{after}"
    ).encode())
    links = {("a", "b"): (0.6, "split")}
    check(tmp_vault.load(), notes, links)
    tmp_vault.save_topic(tmp_vault.topics["a"])
    check(tmp_vault, notes, links)


@pytest.mark.parametrize("replacement", [
    Note("left", "First", "First"), Note("left", "", "First"), Note("revised", "First", "First"),
], ids=["unchanged", "clear-body", "change-description"])
def test_fresh_vault_replaces_complete_topic(tmp_vault, replacement):
    for note in (Note("left", "First", "First"), replacement):
        page = TopicNode(slug="a", topic="id-a", title="Notebook", **note._asdict())
        writer = Vault(tmp_vault.config)
        writer.save_topic(page)
        check(writer, {"a": note}, {})
        check(tmp_vault, {"a": note}, {})


def test_full_export_can_clear_links_after_writing_another_page(tmp_vault):
    notes = {s: Note(s, f"Page {s}", s) for s in "ab"}
    for slug, note in notes.items():
        save(tmp_vault, slug, note)
    tmp_vault.add_edge("a", "b", 0.6, "split")
    writer = Vault(tmp_vault.config)
    notes["c"] = Note("next", "Third", "Third")
    save(writer, "c", notes["c"])
    writer.save_topic(TopicNode(
        slug="a", topic="id-a", title="Notebook", connects_to=[], **notes["a"]._asdict(),
    ))
    check(writer, notes, {})
    check(tmp_vault, notes, {})


@pytest.mark.parametrize("prior_read", ["absent", "copied"])
def test_complete_save_still_checks_prior_reads(tmp_vault, prior_read):
    path = tmp_vault.config.topics_dir / "a.md"
    if prior_read == "absent":
        # load() already observed that the proposed split didn't exist.
        writer = tmp_vault
        draft = TopicNode(slug="a", topic="id-a", title="Notebook")
    else:
        save(tmp_vault, "a", Note("left", "First", "First"))
        writer = Vault(tmp_vault.config)
        draft = tmp_vault.topics["a"].model_copy(deep=True)
    draft.body = "Unpublished"
    path.write_text(
        "---\ntopic: id-a\ntitle: Notebook\ndescription: left\nexcerpt: First\n---\nPublished\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="conflict.*a.md"):
        writer.save_topic(draft)
    assert draft.body == "Unpublished"
    check(writer, {"a": Note("left", "Published", "First")}, {})


@pytest.mark.parametrize("outcome", ["before", "after", "success"])
@pytest.mark.parametrize("mode", ["saved", "unsaved", "shared-edge", "direct"])
def test_registered_split_across_notebooks(tmp_vault, mode, outcome):
    from kindex.config import Config

    other = Vault(Config(data_dir=str(tmp_vault.data_path / "second")))
    other.ensure_dirs()
    notes = {s: Note(s, f"Page {s}", s) for s in "ab"}
    links = {("a", "b"): (0.2, "original")} if mode == "shared-edge" else {}
    for vault in (tmp_vault, other):
        for slug, note in notes.items():
            save(vault, slug, note)
        if links:
            vault.add_edge("a", "b", *links["a", "b"])

    original = tmp_vault.topics["a"]
    split = original.model_copy(update={"path": other.topics["a"].path})
    if links:
        split.connects_to = list(original.connects_to)
    other.topics["a"] = split
    if mode in ("saved", "shared-edge"):
        other.save_topic(split)
    writer = other if mode == "direct" else Vault(other.config).load()
    replace = os.replace

    def interrupt(src, dst):
        if outcome == "after":
            replace(src, dst)
        raise InterruptedError("split")

    if outcome == "success":
        writer.add_edge("a", "b", 0.6, "split")
    else:
        with patch("kindex.vault.os.replace", interrupt), pytest.raises(InterruptedError):
            writer.add_edge("a", "b", 0.6, "split")
    expected = links if outcome == "before" else {("a", "b"): (0.6, "split")}
    check(writer, notes, expected)
    check(other, notes, expected)
    check(tmp_vault, notes, links)
    revised = notes["a"]._replace(body="Local revision")
    original.body = revised.body
    tmp_vault.save_topic(original)
    check(tmp_vault, {**notes, "a": revised}, links)
    check(other, notes, expected)


@pytest.mark.parametrize("outcome", ["before", "after", "success"])
@pytest.mark.parametrize("change", ["suffix", "moved", "moved_suffix", "hardlink", "symlink"])
def test_changed_write_path_after_load(tmp_vault, change, outcome):
    notes = {"a": Note("up---down", "First", "First"), "b": Note("right", "Second", "Second")}
    for slug, note in notes.items():
        save(tmp_vault, slug, note)
    reader = Vault(tmp_vault.config).load()
    source = tmp_vault.topics["a"]
    indexed = source.path
    if change in ("moved", "moved_suffix"):
        backing = tmp_vault.data_path / "backing.md"
        indexed.rename(backing)
        indexed.symlink_to(backing)
        source.path = indexed.resolve()
        if change == "moved_suffix":
            source.path = source.path.with_suffix(".MD")
    elif change == "suffix":
        # On a case-sensitive volume this is an independent export.
        source.path = indexed.with_suffix(".MD")
    else:
        # Replacing a separate link to the same file only changes that link.
        source.path = tmp_vault.data_path / "copy.md"
        if change == "hardlink":
            source.path.hardlink_to(indexed)
        else:
            source.path.symlink_to(indexed)
    writes_page = change not in ("hardlink", "symlink") and source.path.exists()
    replace = os.replace

    def interrupt(src, dst):
        if outcome == "after":
            replace(src, dst)
        raise InterruptedError("split")

    if outcome == "success":
        tmp_vault.add_edge("a", "b", 0.6, "split")
    else:
        with patch("kindex.vault.os.replace", interrupt), pytest.raises(InterruptedError):
            tmp_vault.add_edge("a", "b", 0.6, "split")

    committed = outcome != "before"
    link = {("a", "b"): (0.6, "split")}
    for view in (tmp_vault, reader):
        check(view, notes, link if committed and writes_page else {})
    if committed:
        assert parse_frontmatter(source.path)[0]["connects_to"] == [
            {"target": "b", "weight": 0.6, "reason": "split"}
        ]
    if writes_page:
        assert tmp_vault.topics["a"] is source
        tmp_vault.add_edge("a", "b", 0.7, "retry")
        assert indexed.is_symlink() == (change in ("moved", "moved_suffix"))
        for view in (tmp_vault, reader):
            check(view, notes, {("a", "b"): (0.7, "retry")})


def test_explicit_path_without_slug_uses_the_indexed_spelling(tmp_vault):
    notes = {"a": Note("left", "First", "First"), "b": Note("right", "Second", "Second")}
    for slug, note in notes.items():
        save(tmp_vault, slug, note)
    path = tmp_vault.topics["a"].path.with_suffix(".MD")
    writes_page = path.exists()
    revised = Note("up\nhold---down", "Revised page", "Revised")
    tmp_vault.save_topic(TopicNode(
        path=path, topic="id-a", title="Notebook", **revised._asdict(),
        connects_to=[Edge(target="b", weight=0.6, reason="split")],
    ))
    assert parse_frontmatter(path)[1] == revised.body
    if writes_page:
        notes["a"] = revised
    check(tmp_vault, notes, {("a", "b"): (0.6, "split")} if writes_page else {})


def deny_listing(blocked):
    iterdir = Path.iterdir

    def list_directory(directory):
        if directory == blocked:
            raise PermissionError("search only")
        return iterdir(directory)

    return patch.object(Path, "iterdir", list_directory)


@pytest.mark.parametrize("action", ["interrupt_topic", "interrupt_spelling", "save_skill"])
def test_unlistable_topics_do_not_inherit_skill_spellings(tmp_vault, action):
    save(tmp_vault, "note", Note("left", "First", "First"))
    save(tmp_vault, "b", Note("right", "Second", "Second"))
    topic = Edge(target="b", weight=0.2, reason="topic")
    skill = Edge(target="b", weight=0.4, reason="skill")
    tmp_vault.add_edge("note", "b", topic.weight, topic.reason)
    tmp_vault.save_skill(SkillNode(slug="Note", connects_to=[skill]))
    reader = Vault(tmp_vault.config).load()
    with deny_listing(tmp_vault.config.topics_dir):
        if action == "save_skill":
            tmp_vault.save_skill(tmp_vault.skills["Note"])
        else:
            with (patch("kindex.vault.os.replace", side_effect=PermissionError("denied")),
                  pytest.raises(PermissionError, match="denied")):
                if action == "interrupt_topic":
                    tmp_vault.add_edge("note", "b", 0.6, "split")
                else:
                    tmp_vault.save_topic(TopicNode(slug="Note", body="New draft"))

    for view in (tmp_vault, reader, Vault(tmp_vault.config).load()):
        assert set(view.topics) == {"note", "b"}
        assert set(view.skills) == {"Note"}
        assert view.edges_from("note") == [topic]
        assert view.edges_from("Note") == [skill]
        assert view.edges_to("b") == [("note", topic), ("Note", skill)]


def test_unlistable_directory_keeps_previously_indexed_sibling(tmp_vault):
    for slug in "ab":
        save(tmp_vault, slug, Note(slug, "Page", slug))
    # The editor created a skill after load. Saving its sibling topic has
    # already indexed the skill's links without opening a draft for it.
    path = tmp_vault.config.skills_dir / "a.md"
    path.write_text(
        "---\nskill: drawing\nconnects_to: [{target: b, reason: skill}]\n---\nPractice\n",
        encoding="utf-8",
    )
    topic = Edge(target="b", weight=0.6, reason="topic")
    skill = Edge(target="b", reason="skill")
    tmp_vault.add_edge("a", "b", topic.weight, topic.reason)
    assert tmp_vault.edges_from("a") == [topic, skill]
    with deny_listing(path.parent):
        interrupted_link(tmp_vault, "a", "b")
    for view in (tmp_vault, Vault(tmp_vault.config).load()):
        assert view.edges_from("a") == [topic, skill]
        assert view.edges_to("b") == [("a", topic), ("a", skill)]


@pytest.mark.parametrize("other_view", [False, True])
@pytest.mark.parametrize("field", ["description", "body", "reason", "deleted_link"])
def test_interruption_keeps_unrelated_editor_conflict(tmp_vault, other_view, field):
    notes = {slug: Note(slug, f"Page {slug}", slug) for slug in "abc"}
    for slug, note in notes.items():
        save(tmp_vault, slug, note)
    tmp_vault.add_edge("c", "b", 0.4, "original")
    local = Vault(tmp_vault.config).load() if other_view else tmp_vault
    draft = local.topics["c"]
    if field in ("description", "body"):
        setattr(draft, field, "Local revision")
        notes["c"] = notes["c"]._replace(**{field: "Editor revision"})
    else:
        draft.edge_to("b").reason = "Local revision"

    # A Markdown editor bypasses the in-process publication mechanism.
    reason = "Editor revision" if field == "reason" else "original"
    header = f"connects_to: [{{target: b, weight: 0.4, reason: {reason}}}]\n"
    if field == "deleted_link":
        header = ""
    editor = (
        f"---\ntopic: id-c\ntitle: Notebook\ndescription: {notes['c'].description}\n"
        f"excerpt: c\n{header}---\n{notes['c'].body}\n"
    )
    draft.path.write_text(editor, encoding="utf-8")
    interrupted_link(tmp_vault, "a", "b")

    expected = [] if not header else [Edge(target="b", weight=0.4, reason=reason)]
    for _ in range(2):
        assert local.topics["c"] is draft
        if field in ("description", "body"):
            assert getattr(draft, field) == "Local revision"
        else:
            assert draft.connects_to == [Edge(target="b", weight=0.4, reason="Local revision")]
        for view in (local, tmp_vault, Vault(tmp_vault.config).load()):
            assert view.edges_from("a") == []
            assert view.edges_from("c") == expected
            assert view.edges_to("b") == [("c", link) for link in expected]
        with pytest.raises(ValueError, match="conflict.*c.md"):
            local.save_topic(draft)
        assert draft.path.read_text(encoding="utf-8") == editor


@contextmanager
def replacement(outcome):
    """Exercise the same save on each side of the atomic replacement."""
    if outcome == "success":
        yield
        return
    replace = os.replace

    def interrupt(src, dst):
        if outcome == "after":
            replace(src, dst)
        raise InterruptedError("save interrupted")

    with (patch("kindex.vault.os.replace", interrupt),
          pytest.raises(InterruptedError, match="save interrupted")):
        yield


@pytest.mark.parametrize("model", [TopicNode, SkillNode])
@pytest.mark.parametrize("copy", [False, True])
def test_export_and_reuse_preserves_slug(tmp_vault, model, copy):
    write = tmp_vault.save_topic if model is TopicNode else tmp_vault.save_skill
    write(model(slug="a", body="First"))
    write(model(slug="backup", body="Unrelated"))
    unrelated = tmp_vault.get("backup").path
    original = unrelated.read_bytes()
    draft = tmp_vault.get("a")
    if copy:
        draft = draft.model_copy(deep=True)
    draft.path = tmp_vault.config.inbox_dir / "backup.md"
    draft.body = "Export"
    write(draft)
    assert parse_frontmatter(draft.path)[1] == "Export"
    draft.path = None
    draft.body = "Revised"
    write(draft)

    assert unrelated.read_bytes() == original
    assert draft.slug == "a"
    for view in (tmp_vault, Vault(tmp_vault.config).load()):
        assert view.all_slugs() == ["a", "backup"]
        assert view.get("a").body == "Revised"
        assert view.get("backup").body == "Unrelated"


@pytest.mark.parametrize("model", [TopicNode, SkillNode])
def test_export_without_slug_stays_unregistered(tmp_vault, model):
    write = tmp_vault.save_topic if model is TopicNode else tmp_vault.save_skill
    draft = model(path=tmp_vault.config.inbox_dir / "backup.md", body="Export")
    write(draft)
    assert draft.slug == ""
    assert (draft.topic if model is TopicNode else draft.skill) == ""
    assert tmp_vault.all_slugs() == []
    assert parse_frontmatter(draft.path)[1] == "Export"


@pytest.mark.parametrize("outcome", ["before", "after", "success"])
def test_exported_edge_survives_reuse_of_the_draft(tmp_vault, outcome):
    notes = {s: Note(s, f"Page {s}", s) for s in "ab"}
    for slug, note in notes.items():
        save(tmp_vault, slug, note)
    draft = tmp_vault.get("a")
    draft.path = tmp_vault.config.inbox_dir / "backup.md"
    with replacement(outcome):
        tmp_vault.add_edge("a", "b", 0.6, "split")
    expected = [] if outcome == "before" else [{"target": "b", "weight": 0.6, "reason": "split"}]
    assert draft.slug == "a"
    assert [edge.model_dump() for edge in draft.connects_to] == expected
    draft.body = "Edited export"
    tmp_vault.save_topic(draft)
    assert parse_frontmatter(draft.path)[0]["connects_to"] == expected
    check(tmp_vault, notes, {})


def test_export_keeps_original_page_for_conflict_detection(tmp_vault):
    save(tmp_vault, "a", Note("left", "First", "First"))
    draft = tmp_vault.get("a").model_copy(deep=True)
    draft.path = tmp_vault.config.inbox_dir / "backup.md"
    tmp_vault.save_topic(draft)
    changed = Note("left", "Changed in notebook", "First")
    save(tmp_vault, "a", changed)
    draft.path = None
    draft.body = "Edited export"
    with pytest.raises(ValueError, match="conflict.*a.md"):
        tmp_vault.save_topic(draft)
    check(tmp_vault, {"a": changed}, {})


@pytest.mark.parametrize("model", [TopicNode, SkillNode])
def test_config_before_first_save_selects_notebook(tmp_path, model):
    first, second = (Vault(Config(data_dir=str(tmp_path / name))) for name in ("one", "two"))
    for view in (first, second):
        view.ensure_dirs()
        write = view.save_topic if model is TopicNode else view.save_skill
        write(model(slug="a", title="Notebook", body="Original"))
    untouched = first.get("a").path.read_bytes()
    writer = Vault(first.config.model_copy())
    writer.config.data_dir = second.config.data_dir
    draft = model(slug="a", title="Notebook", body="Revised")
    write = writer.save_topic if model is TopicNode else writer.save_skill
    write(draft)

    assert first.get("a").path.read_bytes() == untouched
    assert first.get("a").body == "Original"
    assert draft.path == second.get("a").path
    for view in (writer, second, Vault(second.config).load()):
        assert view.get("a").body == "Revised"


@pytest.mark.parametrize("model", [TopicNode, SkillNode])
@pytest.mark.parametrize("outcome", ["before", "after", "success"])
def test_edge_save_under_split_filename(tmp_vault, model, outcome):
    write = tmp_vault.save_topic if model is TopicNode else tmp_vault.save_skill
    write(model(slug="a", body="First"))
    save(tmp_vault, "b", Note("right", "Second", "Second"))
    reader = Vault(tmp_vault.config).load()
    source = tmp_vault.get("a")
    source.path = source.path.with_name("split.md")
    source.body = "Split"
    split = Edge(target="b", weight=0.6, reason="split")
    original = Edge(target="b", weight=0.4, reason="original")
    with replacement(outcome):
        tmp_vault.add_edge("a", "b", split.weight, split.reason)

    for edited in (False, True):
        if edited:
            tmp_vault.add_edge("a", "b", original.weight, original.reason)
        for view in (tmp_vault, reader, Vault(tmp_vault.config).load()):
            assert view.get("a").body == "First"
            expected = [original] if edited else []
            assert view.get("a").connects_to == view.edges_from("a") == expected
            incoming = [("a", original)] if edited else []
            if outcome == "before":
                assert view.get("split") is None
            else:
                assert view.get("a") is not view.get("split")
                assert view.get("split").body == "Split"
                assert view.get("split").connects_to == view.edges_from("split") == [split]
                incoming.append(("split", split))
            assert view.edges_to("b") == incoming


@pytest.mark.parametrize("model", [TopicNode, SkillNode])
@pytest.mark.parametrize("outcome", ["before", "after", "success"])
def test_save_backing_path_without_slug(tmp_vault, model, outcome):
    write = tmp_vault.save_topic if model is TopicNode else tmp_vault.save_skill
    write(model(slug="a", body="First"))
    save(tmp_vault, "b", Note("right", "Second", "Second"))
    alias = tmp_vault.get("a").path
    backing = tmp_vault.config.inbox_dir / "backing.md"
    alias.rename(backing)
    alias.symlink_to(backing)
    reader = Vault(tmp_vault.config).load()
    edge = Edge(target="b", weight=0.6, reason="split")
    draft = model(path=backing, body="Revised", connects_to=[edge])
    with replacement(outcome):
        write(draft)

    assert alias.is_symlink()
    expected = [] if outcome == "before" else [edge]
    for view in (tmp_vault, reader, Vault(tmp_vault.config).load()):
        assert view.all_slugs() == ["a", "b"]
        assert view.get("a").body == ("First" if outcome == "before" else "Revised")
        assert view.get("a").connects_to == view.edges_from("a") == expected
        assert view.edges_to("b") == [("a", item) for item in expected]
        assert view.edges_from("backing") == []


@pytest.mark.parametrize("outcome", ["before", "after", "success"])
def test_directory_case_follows_filesystem_identity(tmp_path, outcome):
    root = tmp_path / "Notebook"
    alternate = tmp_path / "notebook"
    writer, reader = (Vault(Config(data_dir=str(path))) for path in (root, alternate))
    old = Edge(target="b", weight=0.2, reason="original")
    new = Edge(target="b", weight=0.8, reason="revised")
    for view in (writer, reader):
        view.ensure_dirs()
        view.load()
        if not view.get("a"):
            for slug in "ab":
                save(view, slug, Note(slug, f"Page {slug}", slug))
            view.add_edge("a", "b", old.weight, old.reason)

    # Case-sensitive volumes have two independent notebooks here.
    same = root.samefile(alternate)
    with replacement(outcome):
        writer.add_edge("a", "b", new.weight, new.reason)
    for live, changed in ((writer, True), (reader, same)):
        expected = new if changed and outcome != "before" else old
        for view in (live, Vault(live.config).load()):
            assert view.get("a").connects_to == view.edges_from("a") == [expected]
            assert view.edges_to("b") == [("a", expected)]


@pytest.mark.parametrize("direction", ["from", "to"])
def test_lookup_during_body_save_keeps_unchanged_link(tmp_vault, monkeypatch, direction):
    for slug in "ab":
        save(tmp_vault, slug, Note(slug, f"Page {slug}", slug))
    edge = Edge(target="b", weight=0.6, reason="split")
    tmp_vault.add_edge("a", "b", edge.weight, edge.reason)
    reader = Vault(tmp_vault.config).load()
    rebuilding, resume = Event(), Event()
    index_links = reader._index_links
    lock = reader._write_lock

    class ObservedLock:
        def __enter__(self):
            if not lock.acquire(blocking=False):
                resume.set()
                lock.acquire()

        def __exit__(self, *exc):
            lock.release()

    def pause_rebuild(*args, **kwargs):
        rebuilding.set()
        assert resume.wait(5), "lookup neither blocked nor finished"
        index_links(*args, **kwargs)

    def lookup():
        result = reader.edges_from("a") if direction == "from" else reader.edges_to("b")
        resume.set()
        return result

    monkeypatch.setattr(reader, "_write_lock", ObservedLock())
    monkeypatch.setattr(reader, "_index_links", pause_rebuild)
    tmp_vault.get("a").body = "Revised"
    with ThreadPoolExecutor(max_workers=2) as pool:
        writing = pool.submit(tmp_vault.save_topic, tmp_vault.get("a"))
        assert rebuilding.wait(5)
        reading = pool.submit(lookup)
        writing.result()
        assert reading.result() == ([edge] if direction == "from" else [("a", edge)])
    assert reader.get("a").body == "Revised"
    assert Vault(reader.config).load().edges_to("b") == [("a", edge)]


@pytest.mark.parametrize("model", [TopicNode, SkillNode])
@pytest.mark.parametrize("outcome", ["before", "after", "success"])
def test_edge_uses_edited_slug_after_path_reset(tmp_vault, model, outcome):
    write = tmp_vault.save_topic if model is TopicNode else tmp_vault.save_skill
    write(model(slug="a", title="Notebook", body="First"))
    save(tmp_vault, "b", Note("right", "Second", "Second"))
    draft = tmp_vault.load().get("a")
    reader = Vault(tmp_vault.config).load()
    original = draft.path
    contents = original.read_bytes()
    draft.slug, draft.path, draft.body = "part", None, "Split"
    link = Edge(target="b", weight=0.6, reason="split")
    with replacement(outcome):
        tmp_vault.add_edge("a", "b", link.weight, link.reason)

    assert original.read_bytes() == contents
    split = original.with_name("part.md")
    assert split.exists() is (outcome != "before")
    for view in (tmp_vault, reader, Vault(tmp_vault.config).load()):
        assert view.get("a").body == "First"
        assert view.get("a").connects_to == view.edges_from("a") == []
        if outcome == "before":
            assert view.get("part") is None
            assert view.edges_to("b") == []
        else:
            page = view.get("part")
            assert (page.slug, page.path, page.body) == ("part", split, "Split")
            assert page.connects_to == view.edges_from("part") == [link]
            assert view.edges_to("b") == [("part", link)]


@pytest.mark.parametrize("outcome", ["before", "after", "success"])
@pytest.mark.parametrize("initial_weight, staged_weight", [
    (0.2, 0.2), (0.2, 0.4), (None, 0.4),
], ids=["saved", "revised", "added"])
def test_independent_link_edit_during_replace(tmp_vault, outcome, initial_weight, staged_weight):
    notes = {s: Note(s, f"Page {s}", s) for s in "abc"}
    for slug, note in notes.items():
        save(tmp_vault, slug, note)
    links = {}
    if initial_weight is not None:
        links["a", "b"] = (initial_weight, "original")
        tmp_vault.add_edge("a", "b", *links["a", "b"])
    reader = Vault(tmp_vault.config).load()
    draft = tmp_vault.get("a")
    if initial_weight is None:
        draft.connects_to.append(Edge(target="b", reason="original"))
    existing = draft.edge_to("b")
    existing.weight = staged_weight
    with replacement(outcome):
        replace = os.replace

        def edit(src, dst):
            existing.reason = "pending"
            replace(src, dst)

        with patch("kindex.vault.os.replace", edit):
            tmp_vault.add_edge("a", "c", 0.6, "split")

    if outcome != "before":
        links["a", "b"] = (staged_weight, "original")
        links["a", "c"] = (0.6, "split")
    check(reader, notes, links)
    assert tmp_vault.edges_from("a") == reader.edges_from("a")
    for target in ("b", "c"):
        assert tmp_vault.edges_to(target) == reader.edges_to(target)
    assert tmp_vault.get("a").edge_to("b") is existing
    weight = initial_weight if outcome == "before" and initial_weight is not None else staged_weight
    assert existing == Edge(target="b", weight=weight, reason="pending")
    tmp_vault.save_topic(draft)
    links["a", "b"] = (weight, "pending")
    check(tmp_vault, notes, links)
    check(reader, notes, links)


@pytest.mark.parametrize("outcome", ["before", "after", "success"])
@pytest.mark.parametrize("backing_state", ["new", "existing", "redirected"])
def test_save_through_topic_symlink(tmp_vault, outcome, backing_state):
    notes = {"b": Note("right", "Second", "Second")}
    save(tmp_vault, "b", notes["b"])
    alias = tmp_vault.config.topics_dir / "a.md"
    backing = tmp_vault.config.inbox_dir / "backing.md"
    if backing_state != "new":
        notes["a"] = Note("left", "First", "First")
        save(tmp_vault, "a", notes["a"])
    reader = Vault(tmp_vault.config).load()
    if backing_state == "existing":
        alias.rename(backing)
    elif backing_state == "redirected":
        alias.rename(backing.with_name("previous.md"))
        del notes["a"]
    alias.symlink_to(backing)
    link = Edge(target="b", weight=0.6, reason="split")
    draft = TopicNode(path=backing, topic="id-a", title="Notebook", body="Split",
                      description="up---down", excerpt="Split", connects_to=[link])
    with replacement(outcome):
        tmp_vault.save_topic(draft)

    assert alias.is_symlink()
    assert backing.exists() is (backing_state == "existing" or outcome != "before")
    links = {}
    if outcome != "before":
        notes["a"] = Note("up---down", "Split", "Split")
        links["a", "b"] = (0.6, "split")
    for view in (tmp_vault, reader):
        check(view, notes, links)
        assert view.edges_from("backing") == []
        if not backing.exists():
            assert view.get("a") is None
            assert view.edges_from("a") == []


@pytest.mark.parametrize("outcome", ["before", "after", "success"])
@pytest.mark.parametrize("location", ["inbox", "topics"])
def test_add_edge_creates_backing_file(tmp_vault, outcome, location):
    save(tmp_vault, "b", Note("right", "Second", "Second"))
    reader = Vault(tmp_vault.config).load()
    backing = tmp_vault.data_path / location / "part.md"
    alias = tmp_vault.config.topics_dir / "a.md"
    alias.symlink_to(Path("..") / location / backing.name)
    slug = "part" if location == "topics" else "a"
    tmp_vault.topics[slug] = TopicNode(slug=slug, path=backing, body="Split")
    link = Edge(target="b", weight=0.6, reason="split")
    with replacement(outcome):
        tmp_vault.add_edge(slug, "b", link.weight, link.reason)

    assert alias.is_symlink()
    assert backing.exists() is (outcome != "before")
    sources = ["a", "part"] if location == "topics" else ["a"]
    if outcome == "before":
        sources = []
    for view in (tmp_vault, reader, Vault(tmp_vault.config).load()):
        assert view.edges_to("b") == [(source, link) for source in sources]
        for name in ("a", "part"):
            assert view.edges_from(name) == ([link] if name in sources else [])
            if name in sources:
                assert view.get(name).connects_to == [link]
