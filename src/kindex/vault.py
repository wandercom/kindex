"""Vault — filesystem-backed knowledge graph store."""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
from bisect import bisect_right
from collections import defaultdict
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from threading import Lock, RLock
from typing import TypeGuard
from weakref import WeakSet, WeakValueDictionary

import yaml
from pydantic import TypeAdapter, ValidationError

from . import budget, privacy
from .config import Config, load_config
from .models import Edge, SkillNode, TopicNode


class _VaultViews:
    """Serialize writes and track live views of one directory without retaining them."""

    def __init__(self, directory: Path):
        self.directory = directory
        self.lock = RLock()
        self.views: WeakSet[Vault] = WeakSet()
        self.aliases: set[Path] = set()


_vault_views = WeakValueDictionary()
_registry_lock = Lock()

_OPENING = re.compile(r"---(?:[ \t]+(?:#[^\n]*)?)?\n")
_BOUNDARY = re.compile(r"(?<=[\r\n])---[ \t]*(?:\r\n?|\n|\Z)")
_LINK_ADAPTER = TypeAdapter(list[Edge])
_Node = TopicNode | SkillNode


def _same_directory(left: Path, right: Path) -> bool:
    if left == right:
        return True
    try:
        return left.samefile(right)
    except OSError:
        return False


def _views_for(directory: Path) -> _VaultViews:
    with _registry_lock:
        group = _vault_views.get(directory)
        if group is None:
            # resolve() can retain alternate case or Unicode spellings. Use
            # one spelling for all baseline keys, but keep distinct directories
            # separate on filesystems where those spellings are significant.
            for existing in _vault_views.values():
                if _same_directory(directory, existing.directory):
                    return existing
            group = _VaultViews(directory)
            _vault_views[directory] = group
        return group


def parse_frontmatter(filepath: Path) -> tuple[dict, str]:
    """Extract YAML frontmatter from a markdown file.

    Returns (meta_dict, body_text). Handles no-frontmatter, CRLF, bad YAML.
    """
    # Vault files use LF framing. Universal newline translation would
    # consume a body-ending CR together with the appended LF.
    with filepath.open(encoding="utf-8", newline="") as stream:
        content = stream.read()
    if not content.startswith("---\n"):
        # Preserve historical newline normalization for imported CRLF files.
        content = content.replace("\r\n", "\n").replace("\r", "\n")

    opening = _OPENING.match(content)
    if not opening:
        return {}, content
    closing = _BOUNDARY.search(content, opening.end())
    if not closing:
        return {}, content

    header = content[opening.end():closing.start()]
    try:
        meta = yaml.safe_load(header)
    except (yaml.YAMLError, ValueError, OverflowError, LookupError, AttributeError):
        # PyYAML's bool, numeric and timestamp constructors can raise native
        # exceptions for incomplete tagged scalars in a draft.
        return {}, content
    # Empty documents and explicit YAML null both load as None.
    if meta is None and all(not line.strip() or line.lstrip().startswith("#")
                            for line in header.splitlines()):
        meta = {}
    if not isinstance(meta, dict):
        return {}, content
    # Remove only the final newline added by serialize_frontmatter.
    body = content[closing.end():]
    if "\r" in header or "\r" in closing.group():
        # Mixed line endings in the framing also identify an imported file.
        body = body.replace("\r\n", "\n").replace("\r", "\n")
    return meta, body.removesuffix("\n")


def _is_yaml_pairs(value: object) -> TypeGuard[list[tuple[object, object]]]:
    """SafeLoader represents ordered mappings as lists of key-value tuples."""
    return isinstance(value, list) and bool(value) and all(
        isinstance(pair, tuple) and len(pair) == 2 for pair in value
    )


class _FrontmatterDumper(yaml.SafeDumper):
    def represent_sequence(self, tag, sequence, flow_style=None):
        node = super().represent_sequence(tag, sequence, flow_style)
        if _is_yaml_pairs(sequence):
            # Wrap the YAML nodes directly. Even a sequence can be a key.
            node.tag = "tag:yaml.org,2002:omap"
            node.value = [
                yaml.MappingNode("tag:yaml.org,2002:map", [tuple(pair.value)])
                for pair in node.value
            ]
        return node

    def choose_scalar_style(self):
        # YAML folds a literal NEXT LINE into a space. Double quotes let
        # PyYAML emit the escape sequence instead, preserving the character.
        if "\x85" in self.event.value:
            return '"'
        return super().choose_scalar_style()


def serialize_frontmatter(meta: dict, body: str) -> str:
    """Serialize back to markdown with YAML frontmatter."""
    yaml_str = yaml.dump(meta, Dumper=_FrontmatterDumper, default_flow_style=False,
                         allow_unicode=True, sort_keys=False, width=120)
    return f"---\n{yaml_str}---\n{body}\n"


def _node_from_fields(model: type[_Node], path: Path, meta: dict, body: str) -> _Node:
    """Use the filename for graph identity on both save and reload."""
    node = model(slug=path.stem, path=path, body=body, **meta)
    if isinstance(node, TopicNode):
        node.topic = node.topic or node.slug
        node._has_frontmatter = bool(meta)
    else:
        node.skill = node.skill or node.slug
    return node


def _same_entry(page: Path, destination: Path) -> bool:
    """Match alternate spellings of one directory entry, excluding separate links."""
    if page == destination:
        return True
    try:
        # replace() operates on the final entry, even if it is a symlink.
        entry = page.lstat()
        if not os.path.samestat(entry, destination.lstat()):
            return False
        if entry.st_nlink == 1:
            return True
        # Distinct hard links share an inode but are replaced independently.
        if not page.parent.samefile(destination.parent):
            return False
        if page.name == destination.name:
            return True
        return (page.name.casefold() == destination.name.casefold()
                and not {page.name, destination.name}.issubset(os.listdir(page.parent)))
    except OSError:
        return False


def _writes_page(page: Path, destination: Path) -> bool:
    """Match a page or its backing entry, even before the first write."""
    if _same_entry(page, destination):
        return True
    try:
        if not page.is_symlink():
            return False
        # The link can precede the file. Resolve only the page, since
        # replace() overwrites a destination symlink rather than its target.
        target = page.resolve(strict=False)
    except (OSError, RuntimeError):  # Older pathlib raises RuntimeError for a loop.
        return False
    return _same_entry(target, destination) or (
        target.name == destination.name and _same_directory(target.parent, destination.parent)
    )


def _redact_frontmatter(meta: dict) -> dict:
    """Redact YAML as a graph, including shared and self-referencing aliases."""
    copies = {}
    protected = set()
    pending = []

    def visit(value, sensitive=False):
        if isinstance(value, tuple):
            return tuple(visit(item, sensitive) for item in value)
        if not isinstance(value, (dict, list)):
            return privacy._redact_field(value) if sensitive else privacy.redact(value)

        # Allocate before following children. If an alias also appears in a
        # sensitive field, apply the stricter policy to every reference.
        key = id(value)
        if key not in copies:
            copies[key] = {} if isinstance(value, dict) else []
        elif not sensitive or key in protected:
            return copies[key]
        if sensitive:
            protected.add(key)
        pending.append(value)
        return copies[key]

    def mapping(fields, sensitive):
        # Give the structured redactor all keys and scalar fields together
        # for collision and digest checks, without recursing into aliases.
        children = {k: v for k, v in fields.items() if isinstance(v, (dict, list, tuple))}
        flat = {k: None if k in children else v for k, v in fields.items()}
        clean = privacy._redact_field(flat) if sensitive else privacy.redact(flat)
        for key, item in clean.items():
            if isinstance(key, str) and not key.isalnum() and item is not None:
                # Retain text masking for prefixed names such as service_password.
                assignment = f"{key}={json.dumps(str(item))}"
                if privacy.redact_text(assignment) == f'{key}="{privacy.REDACTED}"':
                    clean[key] = privacy.REDACTED
        for key, item in children.items():
            name = privacy.redact_text(key) if isinstance(key, str) else key
            hide = sensitive or (isinstance(key, str) and privacy._field_sensitive(key))
            clean[name] = visit(item, hide)
        return clean

    result = visit(meta)
    while pending:
        value = pending.pop()
        clean = copies[id(value)]
        sensitive = id(value) in protected
        if isinstance(value, dict):
            clean.clear()
            clean.update(mapping(value, sensitive))
        elif _is_yaml_pairs(value):
            # Ordered mappings use tuples and can even have collection keys.
            clean[:] = [
                mapping({key: item}, sensitive).popitem() if isinstance(key, str)
                else visit((key, item), sensitive)
                for key, item in value
            ]
        else:
            clean[:] = [visit(item, sensitive) for item in value]
    return result


def _serialize_node(node: _Node, page: Path | None) -> tuple[_Node, str]:
    """Build the saved model and Markdown from the same sanitized values."""
    # A header match in serialized YAML can consume the scalar's closing quote.
    # Redact individual values before YAML supplies its own quoting and framing.
    meta = _redact_frontmatter(node.frontmatter_dict())
    body = privacy.redact_text(node.body)
    # Both models omit falsy edge fields, but a missing weight reloads as 0.5.
    for record, edge in zip(meta.get("connects_to", []), node.connects_to):
        if edge.weight == 0:
            record["weight"] = edge.weight
    if page is None:
        # An export has no indexed filename from which to infer an identity.
        saved = type(node)(slug=node.slug, path=node.path, body=body, **meta)
    else:
        saved = _node_from_fields(type(node), page, meta, body)
    return saved, serialize_frontmatter(meta, body)


_LinkKey = int | tuple[str, float, str, int]


def _align_links(previous: list[Edge], edges: list[Edge]) -> dict[_LinkKey, Edge]:
    """Match each view to baseline slots while retaining the view's order."""
    available = defaultdict(list)
    for index, edge in enumerate(previous):
        available[edge.target].append(index)

    # Edges have no persistent IDs. Reserve unchanged links before matching
    # single-field edits, so removing a sibling cannot shift a survivor.
    # Break ambiguous ties in list order.
    slots = {}
    for required in (2, 1, 0):
        for pos, edge in enumerate(edges):
            if pos in slots:
                continue
            candidates = available[edge.target]
            for index in candidates:
                old = previous[index]
                if (old.reason == edge.reason) + (old.weight == edge.weight) >= required:
                    slots[pos] = index
                    candidates.remove(index)
                    break

    # Only baseline links share a slot across views. Match new links by
    # their full value and occurrence so distinct parallel additions survive.
    additions = defaultdict(int)
    aligned: dict[_LinkKey, Edge] = {}
    for pos, edge in enumerate(edges):
        if pos in slots:
            aligned[slots[pos]] = edge
        else:
            fields = (edge.target, edge.weight, edge.reason)
            additions[fields] += 1
            aligned[(*fields, additions[fields])] = edge
    return aligned


def _ordered_links(
    previous: list[Edge], pending: list[Edge], saved: list[Edge],
) -> tuple[dict[_LinkKey, Edge], dict[_LinkKey, Edge]]:
    """Align both lists and apply the draft's order to shared links."""
    local = _align_links(previous, pending)
    current = _align_links(previous, saved)
    # A draft can reorder parallel links, changing which one edge_to() edits.
    # Compare only surviving baseline slots so unrelated insertions stay put.
    order = [key for key in local if isinstance(key, int) and key in current]
    if order != sorted(order):
        shared = set(order)
        reordered = iter(order)
        keys = [next(reordered) if key in shared else key for key in current]
        current = {key: current[key] for key in keys}
    return local, current


def _merge_links(
    previous: list[Edge], pending: list[Edge], saved: list[Edge], *,
    protect_edits: bool, rollback: bool = False,
) -> list[Edge] | None:
    """Merge by link slot, returning None for incompatible edits to one link."""
    if saved == previous:
        return pending

    local, current = _ordered_links(previous, pending, saved)
    for key, old in enumerate(previous):
        edit = local.pop(key, None)
        remote = current.get(key)
        if protect_edits and edit != old and remote != old and edit != remote:
            # Deletion versus modification, or two different revisions to
            # the same field. A weight edit and a reason edit can coexist.
            if (edit is None or remote is None
                    or len({old.weight, edit.weight, remote.weight}) == 3
                    or len({old.reason, edit.reason, remote.reason}) == 3):
                return None
        if edit is None:
            current.pop(key, None)
        elif remote is not None:
            if edit.reason != old.reason:
                remote.reason = edit.reason
            if edit.weight != old.weight:
                remote.weight = edit.weight
        elif rollback and edit != old:
            # A staged addition revised during the write is now a new
            # pending link, even though it has no durable slot to restore.
            current[key] = edit
    # Only additions remain. Append unmatched drafts after saved additions.
    current.update(local)
    return list(current.values())


def _same_field(left: object, right: object) -> bool:
    """Two NaNs represent the same saved YAML scalar, despite NaN != NaN."""
    return left == right or (
        isinstance(left, float) and isinstance(right, float)
        and math.isnan(left) and math.isnan(right)
    )


def _same_yaml_value(left: object, right: object) -> bool:
    """Compare YAML types, values and which containers are shared."""
    pending = [(left, right)]
    matched = {}
    used = set()
    while pending:
        left, right = pending.pop()
        if type(left) is not type(right):
            return False
        if isinstance(left, (dict, list, tuple)):
            # A one-to-one match stops cycles and distinguishes an alias
            # from two independent containers with identical contents.
            if id(left) in matched:
                if matched[id(left)] != id(right):
                    return False
                continue
            if id(right) in used or len(left) != len(right):
                return False
            matched[id(left)] = id(right)
            used.add(id(right))
            pending.extend(zip(left, right))
            if isinstance(left, dict):
                pending.extend(zip(left.values(), right.values()))
        elif isinstance(left, set):
            if {(type(v), v) for v in left} != {(type(v), v) for v in right}:
                return False
        elif not _same_field(left, right):
            return False
    return True


def _new_draft(saved: _Node) -> _Node:
    """Keep a draft's merge base even if a caller takes a detached model_copy()."""
    draft = saved.model_copy(deep=True)
    # Private attributes follow model_copy but never enter the Markdown.
    # Only point at snapshots reconstructed from fields, never another draft.
    draft._vault_base = saved
    return draft


def _draft_base(node: _Node, path: Path, fallback: _Node | None = None) -> _Node | None:
    # A Save As copy belongs to a different page from its original.
    base = vars(node).get("_vault_base")
    return base if isinstance(base, type(node)) and base.path == path else fallback


def _sync_links(node: _Node, links: list[Edge]) -> None:
    # Callers can retain an edge returned by edge_to(). Update matched
    # links in place while keeping the saved objects independent.
    aligned = _align_links(node.connects_to, links)
    for slot, link in aligned.items():
        if isinstance(slot, int):
            existing = node.connects_to[slot]
            existing.weight, existing.reason = link.weight, link.reason
            aligned[slot] = existing
    node.connects_to[:] = aligned.values()


def _rollback_links(node: _Node, before: _Node, path: Path) -> None:
    """Undo staged link changes while retaining edits made during the write."""
    base = _draft_base(before, path)
    if base is None or before.connects_to == base.connects_to:
        return
    # Keep the draft's choice of first link when parallel links were reordered.
    # Only changes since the write snapshot are still pending.
    _, restored = _ordered_links(base.connects_to, before.connects_to, base.connects_to)
    links = _merge_links(
        before.connects_to, node.connects_to, list(restored.values()),
        protect_edits=False, rollback=True,
    )
    if links is not None:
        _sync_links(node, links)


def _sync_node(
    node: _Node, previous: _Node | None, current: _Node, *,
    protect_edits: bool = False, update_base: bool = True,
) -> bool:
    """Refresh a draft. Return False if competing edits need resolution."""
    if _draft_base(node, current.path) is None:
        # A registered shallow copy may still share another notebook's
        # links. Detach them on first sync, even if another view initiated it.
        node.connects_to = deepcopy(node.connects_to)
    if previous is None:
        # Two splits can independently choose the same new page. Neither
        # draft was based on the other, so compare both with a blank page.
        previous = type(node)(slug=current.slug, path=current.path)
    # Keep the ancestor of conflicting fields only. Receiving a publication
    # must not turn a conflicting draft into an edit of the new version.
    base = current
    if node.connects_to != current.connects_to:
        links = deepcopy(current.connects_to)
        if node.connects_to != previous.connects_to:
            links = _merge_links(
                previous.connects_to, node.connects_to, links, protect_edits=protect_edits,
            )
        if links is None:
            base = current.model_copy(update={"connects_to": previous.connects_to})
        else:
            _sync_links(node, links)

    # Import only fields the caller hasn't edited since the last snapshot.
    for field in type(node).model_fields:
        if field == "connects_to":
            continue
        old, new = getattr(previous, field), getattr(current, field)
        if _same_field(old, new):
            continue
        if _same_field(getattr(node, field), old):
            setattr(node, field, deepcopy(new))
        elif protect_edits and not _same_field(getattr(node, field), new):
            if base is current:
                base = current.model_copy()
            setattr(base, field, old)
    if isinstance(node, TopicNode):
        node._has_frontmatter = current.has_frontmatter
        missing = object()
        # Compare and copy inherited collections together. A Markdown editor
        # can add or remove aliases without changing any individual value.
        inherited = {}
        for key in previous.model_extra.keys() | current.model_extra.keys():
            old = previous.model_extra.get(key, missing)
            new = current.model_extra.get(key, missing)
            draft = node.model_extra.get(key, missing)
            if _same_yaml_value(draft, old):
                if new is missing:
                    node.model_extra.pop(key, None)
                elif isinstance(new, (dict, list, tuple)):
                    inherited[key] = new
                elif not _same_yaml_value(old, new):
                    node.model_extra[key] = deepcopy(new)
            elif (protect_edits and not _same_yaml_value(old, new)
                  and not _same_yaml_value(draft, new)):
                if base is current:
                    base = current.model_copy()
                if old is missing:
                    base.model_extra.pop(key, None)
                else:
                    base.model_extra[key] = old
        if inherited:
            prior = {key: previous.model_extra.get(key, missing) for key in inherited}
            if not _same_yaml_value(prior, inherited):
                node.model_extra.update(deepcopy(inherited))
    if update_base:
        node._vault_base = base
    return base is current


class Vault:
    """A knowledge graph backed by a Markdown directory.

    The first load or write selects the configured directory. A later load()
    picks up changes to the configuration or its symlink.
    Writers coordinate through an advisory .vault.lock file. A full save
    without a prior load or page snapshot replaces the existing page.
    For drafts based on earlier reads, edits to different fields merge on
    save. Divergent edits to the same field raise ValueError and leave the
    draft available for reconciliation.
    """

    def __init__(self, config: Config | None = None, config_path: str | None = None):
        self.config = config or load_config(config_path)
        self._loaded = False
        self._baseline: dict[Path, _Node] = {}
        self.topics: dict[str, TopicNode] = {}
        self.skills: dict[str, SkillNode] = {}
        self.forward: dict[str, list[Edge]] = defaultdict(list)
        self.reverse: dict[str, list[tuple[str, Edge]]] = defaultdict(list)
        # A source slug alone cannot distinguish topic and skill backlinks.
        # In each reverse list, all topic entries precede the skill entries.
        self._topic_backlink_count: dict[str, int] = defaultdict(int)
        self._paths = self.config
        self._group = None
        self._write_lock = RLock()

    def _bind_directory(self, *, reload: bool = False) -> None:
        """Pin paths and readers together once the vault starts using a notebook."""
        if self._group is not None and not reload:
            return
        group = _views_for(self.config.data_path)
        if group is self._group:
            return
        with self._write_lock:
            if self._group is not None:
                self._group.views.discard(self)
            self._paths = self.config.model_copy(update={"data_dir": str(group.directory)})
            self._group = group
            self._write_lock = group.lock

    @property
    def data_path(self) -> Path:
        return self.config.data_path if self._group is None else self._group.directory

    def ensure_dirs(self) -> None:
        """Create data directories if they don't exist."""
        for d in [self._paths.topics_dir, self._paths.skills_dir,
                  self._paths.inbox_dir, self._paths.tmp_dir]:
            d.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def _file_lock(self):
        """Extend the shared in-process write lock across independent processes."""
        # Replacing a locked Markdown file would leave the lock on the old
        # inode. Keep the lock file in place for writers already waiting on it.
        self.data_path.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.data_path / ".vault.lock", os.O_RDWR | os.O_CREAT, 0o600)
        try:
            budget._lock_file(fd)
            try:
                yield
            finally:
                budget._unlock_file(fd)
        finally:
            os.close(fd)

    def load(self) -> Vault:
        """Load all topics and skills from disk, build indexes."""
        self._bind_directory(reload=True)

        # Never rebuild between file replacement and edge publication.
        with self._write_lock:
            self._baseline.clear()
            self.topics.clear()
            self.skills.clear()
            self.forward.clear()
            self.reverse.clear()
            self._topic_backlink_count.clear()

            self._load_pages(self._paths.topics_dir, TopicNode)
            self._load_pages(self._paths.skills_dir, SkillNode)
            self._build_indexes()
            self._group.aliases = {path for path in self._baseline if path.is_symlink()}
            self._group.views.add(self)
            self._loaded = True
        return self

    def _load_pages(self, directory: Path, model: type[_Node]) -> None:
        pages = self.topics if model is TopicNode else self.skills
        for path in sorted(directory.glob("*.md")):
            try:
                fields = parse_frontmatter(path)
            except FileNotFoundError:
                # A link without a backing file has no saved page yet.
                if path.is_symlink():
                    continue
                raise
            node = _node_from_fields(model, path, *fields)
            pages[node.slug] = _new_draft(node)
            self._baseline[path] = node

    def _build_indexes(self) -> None:
        for node in self._baseline.values():
            self._index_links(node.slug, node.connects_to, skill=isinstance(node, SkillNode))

    def _page_paths(self, directory: Path, attempted: Path | None = None) -> set[Path]:
        """Use exact Markdown names, even when only reads by name are allowed."""
        try:
            return {path for path in directory.iterdir() if path.name.endswith(".md")}
        except (FileNotFoundError, NotADirectoryError):
            return set()
        except OSError:
            # A searchable directory may deny enumeration.
            pass

        paths = set()
        topics = directory == self._paths.topics_dir
        for view in {self, *self._group.views}:
            paths.update(p for p in view._baseline if p.parent == directory)
            # A sibling's links can be indexed before we have its draft.
            # Only the reverse lists distinguish topic and skill sources.
            for target, incoming in view.reverse.items():
                split = view._topic_backlink_count[target]
                sources = incoming[:split] if topics else incoming[split:]
                paths.update(directory / f"{slug}.md" for slug, _ in sources)
        if attempted is not None and attempted.parent == directory:
            # A failed write under another spelling does not create a page.
            # Keep the observed name when both still open the same entry.
            if any(p != attempted and _same_entry(p, attempted) for p in paths):
                paths.discard(attempted)
            else:
                paths.add(attempted)
        return paths

    def _index_links(self, slug: str, links: list[Edge], *, skill: bool) -> None:
        for saved in links:
            # Keep both indexes independent of drafts and the merge baseline.
            edge = saved.model_copy(deep=True)
            self.forward[slug].append(edge)
            # Match load's filename order within each directory. Insert after
            # equal names to retain the original order of parallel edges.
            incoming = self.reverse[edge.target]
            split = self._topic_backlink_count[edge.target]
            lo, hi = (split, len(incoming)) if skill else (0, split)
            pos = bisect_right(incoming, f"{slug}.md", lo, hi, key=lambda pair: f"{pair[0]}.md")
            incoming.insert(pos, (slug, edge))
            if not skill:
                self._topic_backlink_count[edge.target] += 1

    def _publish_links(self, node: _Node) -> None:
        """Refresh the replaced page and any indexed names following it."""
        # Replacing a symlink makes that name a regular file. Other symlinks
        # can still point to it, while hard links retain the old inode.
        self._group.aliases.discard(node.path)
        for alias in self._group.aliases:
            try:
                if not alias.samefile(node.path):
                    continue
            except OSError:
                # The alias itself moved or became unreadable since load.
                self._recover_from_disk(node.path)
                return
            model = TopicNode if alias.parent == self._paths.topics_dir else SkillNode
            page = _node_from_fields(model, alias, *parse_frontmatter(alias))
            self._observe_node(page)
            self._publish_page(page)
        self._publish_page(node)

    def _publish_page(self, node: _Node) -> None:
        # A topic and skill can share a slug. Read the sibling's durable
        # links, since its merge baseline can predate another writer's edit.
        other = self._paths.skills_dir if isinstance(node, TopicNode) else self._paths.topics_dir
        path = other / f"{node.slug}.md"
        sibling = self._saved_links(path)
        # A direct open can match a differently cased sibling on retry.
        if sibling and path not in self._baseline and path not in self._page_paths(other):
            sibling = []
        self._replace_links(node, sibling)
        for view in self._group.views:
            if view is not self:
                view._observe_node(node)
                view._replace_links(node, sibling)

    def _observe_node(self, saved: _Node, *, writer: _Node | None = None) -> None:
        """Merge a durable page into this view, including pages created since load."""
        collection = self.topics if isinstance(saved, TopicNode) else self.skills
        previous = self._baseline.get(saved.path)
        self._baseline[saved.path] = saved
        draft = collection.get(saved.slug)
        if draft is None or (draft.path is not None and not _writes_page(saved.path, draft.path)):
            collection[saved.slug] = writer if writer is not None else _new_draft(saved)
        elif draft is not writer:
            base = _draft_base(draft, saved.path, previous)
            # Recovery may be the first observation of an editor's changes
            # to an unrelated page. Preserve its conflicts just as on save.
            _sync_node(draft, base, saved, protect_edits=True)

    def _replace_links(self, node: _Node, sibling: list[Edge]) -> None:
        slug = node.slug
        for target in {edge.target for edge in self.forward.pop(slug, [])}:
            incoming = self.reverse[target]
            split = self._topic_backlink_count.pop(target)
            topics = [pair for pair in incoming[:split] if pair[0] != slug]
            incoming[:] = topics + [pair for pair in incoming[split:] if pair[0] != slug]
            if incoming:
                self._topic_backlink_count[target] = len(topics)
            else:
                del self.reverse[target]
        topic = isinstance(node, TopicNode)
        self._index_links(slug, node.connects_to if topic else sibling, skill=False)
        self._index_links(slug, sibling if topic else node.connects_to, skill=True)

    def get(self, slug: str) -> TopicNode | SkillNode | None:
        with self._write_lock:
            return self.topics.get(slug) or self.skills.get(slug)

    def all_slugs(self) -> list[str]:
        with self._write_lock:
            return sorted(self.topics.keys() | self.skills.keys())

    def edges_from(self, slug: str) -> list[Edge]:
        """Return a snapshot. Edit the node's connects_to list to change links."""
        with self._write_lock:
            return deepcopy(self.forward.get(slug, []))

    def edges_to(self, slug: str) -> list[tuple[str, Edge]]:
        """Return a snapshot so callers cannot retarget an indexed backlink."""
        with self._write_lock:
            return deepcopy(self.reverse.get(slug, []))

    def _atomic_write(self, path: Path, content: str) -> None:
        """Write to tmp, then os.replace() for crash safety."""
        self._paths.tmp_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(dir=self._paths.tmp_dir, suffix=".md")
        try:
            try:
                remaining = memoryview(content.encode("utf-8"))
                while remaining:
                    written = os.write(fd, remaining)
                    if not written:
                        raise OSError("Vault write made no progress")
                    remaining = remaining[written:]
            finally:
                os.close(fd)
            os.replace(tmp_path, path)
        except BaseException:
            # Cancellation can also arrive as SystemExit or CancelledError.
            Path(tmp_path).unlink(missing_ok=True)
            raise

    def _detach_other_names(self, node: _Node, directory: Path, destination: Path) -> None:
        """Keep a Save As draft independent from its previous filename."""
        # Both the slug and path can be edited. Find the draft by identity,
        # including when it was loaded in another view of this notebook.
        registered = False
        shared = False
        edge_ids = {id(edge) for edge in node.connects_to}
        for view in {self, *self._group.views}:
            pages = view.topics if isinstance(node, TopicNode) else view.skills
            names = []
            for slug, draft in pages.items():
                if draft is node:
                    names.append(slug)
                elif draft.connects_to is node.connects_to or (
                    edge_ids and not edge_ids.isdisjoint(map(id, draft.connects_to))
                ):
                    # A caller can register a copy over an existing page.
                    shared = True
            for slug in names:
                original = directory / f"{slug}.md"
                if original == destination:
                    if original in view._baseline:
                        registered = True
                    continue
                if original in view._baseline:
                    pages[slug] = _new_draft(view._baseline[original])
                else:
                    del pages[slug]
        if not registered or shared:
            # A new draft can share the list or individual Edge objects with
            # its source, even in a different notebook. Existing pages keep
            # their caller-held references for in-place synchronization.
            node.connects_to = deepcopy(node.connects_to)

    def _refresh_for_write(
        self, node: _Node, path: Path, destination: Path, *, replace_unseen: bool,
    ) -> None:
        """Merge another writer's durable changes under the directory lock."""
        previous = _draft_base(node, path, self._baseline.get(path))
        if previous is None:
            if not path.exists():
                return
            # A case-only rename can leave a known page under a new spelling.
            # A second, distinct file on a case-sensitive volume is independent.
            for known, page in self._baseline.items():
                if known.parent != path.parent or known.name.casefold() != path.name.casefold():
                    continue
                if not known.exists() or _same_entry(known, path):
                    previous = page.model_copy(update={"slug": path.stem, "path": path})
                    break
            if previous is None and replace_unseen:
                # A full export without a prior read replaces all fields, even
                # empty ones. Only a loaded view has observed this page absent.
                return
        try:
            current = _node_from_fields(type(node), path, *parse_frontmatter(path))
        except (FileNotFoundError, NotADirectoryError):
            # A page redirected to a new backing entry still exists as a
            # symlink. An explicit write to that entry creates its contents.
            if path.is_symlink() and not _same_entry(path, destination):
                return
            # Don't recreate a page removed or moved since the draft was read.
            self._recover_from_disk(path)
            raise
        if not _sync_node(node, previous, current, protect_edits=True):
            self._recover_from_disk(path)
            raise ValueError(f"Edit conflict for {path.name}. Reload and reconcile the draft.")

    def _page_for_write(self, directory: Path, destination: Path, slug: str) -> Path | None:
        """Find the indexed name affected by replacing this directory entry."""
        alias = directory / f"{slug or destination.stem}.md"
        if alias.parent == directory and _writes_page(alias, destination):
            return alias
        if destination.name.endswith(".md") and _same_directory(destination.parent, directory):
            return directory / destination.name
        # An explicit path can be the backing file of a differently named
        # page, even when the caller supplied no slug or the link is new.
        for page in sorted(self._page_paths(directory)):
            if _writes_page(page, destination):
                return page
        return None

    def _save_node(self, node: _Node, *, edge: Edge | None = None, source: str = "") -> None:
        directory = self._paths.topics_dir if isinstance(node, TopicNode) else self._paths.skills_dir
        if node.path is None:
            # A cleared path selects the edited slug, including for a split
            # still registered under its original lookup name.
            node.path = directory / f"{node.slug or source}.md"
        destination = node.path
        page = self._page_for_write(directory, destination, node.slug)
        path = page or destination
        self._detach_other_names(node, directory, path)
        if page is not None:
            self._refresh_for_write(
                node, path, destination, replace_unseen=edge is None and not self._loaded,
            )

        # Preserve edits made to the caller's draft during replacement.
        before = node.model_copy(deep=True)
        if destination != path:
            # Compare snapshots by indexed name, leaving the caller's chosen
            # write destination intact for subsequent saves.
            before.path = path
        draft = before
        if edge is not None:
            existing = before.edge_to(edge.target) if isinstance(before, TopicNode) else None
            links = [edge if item is existing else item for item in before.connects_to]
            if existing is None:
                links.append(edge)
            draft = before.model_copy(update={"connects_to": links})
        snapshot, content = _serialize_node(draft, page)

        # An unindexed spelling may already open a page on a case-insensitive
        # filesystem. Only the directory listing after replacement determines
        # which name survives and which backlinks must be removed.
        new_page = path not in self._baseline
        reconcile_names = destination != path or (new_page and path.exists())
        try:
            self._atomic_write(destination, content)
            self._record_save(node, before, snapshot, indexed=page is not None)
            if page is None:
                return
            if reconcile_names:
                self._recover_from_disk(path)
            else:
                if new_page:
                    # A previously dangling alias can now be read under a
                    # second Markdown name, even if it was added after load.
                    self._group.aliases.update(
                        alias for alias in self._page_paths(directory) if alias.is_symlink()
                    )
                self._publish_links(snapshot)
        except BaseException:
            # Cancellation can arrive after replacement or during publication.
            # Don't repeat an interrupted publication or adopt another writer's
            # file as the caller's sanitized draft.
            if self._baseline.get(path) is not snapshot:
                try:
                    persisted = path.read_bytes()
                except OSError:
                    persisted = None
                if persisted == content.encode("utf-8"):
                    self._record_save(node, before, snapshot, indexed=page is not None)
                elif edge is not None and page is not None:
                    _rollback_links(node, before, page)
            if page is not None:
                self._recover_from_disk(path)
            raise

    def _record_save(
        self, node: _Node, before: _Node, snapshot: _Node, *, indexed: bool,
    ) -> None:
        if indexed:
            self._observe_node(snapshot, writer=node)
            self._group.views.add(self)
        # Keep the exported values on the caller's draft, but its merge base
        # still describes the last version read from the original notebook.
        _sync_node(node, before, snapshot, update_base=indexed)

    def _saved_links(self, path: Path) -> list[Edge]:
        """Read links without validating unrelated draft fields."""
        try:
            meta, _ = parse_frontmatter(path)
            return _LINK_ADAPTER.validate_python(meta.get("connects_to", []))
        except (FileNotFoundError, NotADirectoryError):
            return []
        except (OSError, UnicodeError, ValidationError):
            # Keep the last known links for an unreadable draft.
            previous = self._baseline.get(path)
            return previous.connects_to if previous is not None else []

    def _recover_from_disk(self, attempted: Path) -> None:
        """Reconcile every open view with one scan of the durable pages."""
        views = {self, *self._group.views}
        missing = {path for view in views for path in view._baseline}
        saved = Vault(self._paths)
        for directory, model in (
            (self._paths.topics_dir, TopicNode),
            (self._paths.skills_dir, SkillNode),
        ):
            # Trust the listed spellings. After a case-only rename the old
            # path can still be readable but no longer names a second page.
            for path in sorted(self._page_paths(directory, attempted)):
                try:
                    current = _node_from_fields(model, path, *parse_frontmatter(path))
                except (FileNotFoundError, NotADirectoryError):
                    continue
                except (OSError, UnicodeError, ValidationError, TypeError):
                    # An unfinished field need not invalidate the file's links.
                    links = self._saved_links(path)
                else:
                    saved._baseline[path] = current
                    links = current.connects_to
                missing.discard(path)
                saved._index_links(path.stem, links, skill=model is SkillNode)

        self._group.aliases = {path for path in saved._baseline if path.is_symlink()}
        indexes = saved.forward, saved.reverse, saved._topic_backlink_count
        for view in views:
            for path in missing:
                previous = view._baseline.pop(path, None)
                if previous is not None:
                    collection = view.topics if isinstance(previous, TopicNode) else view.skills
                    collection.pop(previous.slug, None)
            for current in saved._baseline.values():
                view._observe_node(current)
            # A subsequent incremental save mutates these indexes in place.
            view.forward, view.reverse, view._topic_backlink_count = (
                indexes if view is self else deepcopy(indexes)
            )

    def save_topic(self, node: TopicNode) -> None:
        self._bind_directory()
        with self._write_lock, self._file_lock():
            self._save_node(node)

    def save_skill(self, node: SkillNode) -> None:
        self._bind_directory()
        with self._write_lock, self._file_lock():
            self._save_node(node)

    def add_edge(self, source: str, target: str, weight: float, reason: str) -> None:
        self._bind_directory()
        with self._write_lock:
            node = self.get(source)
            if node is None:
                raise KeyError(f"Node '{source}' not found")
            edge = Edge(target=target, weight=weight, reason=reason)
            with self._file_lock():
                self._save_node(node, edge=edge, source=source)
