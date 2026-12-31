"""Vault — filesystem-backed knowledge graph store."""

from __future__ import annotations

import os
import re
import tempfile
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path
from threading import Lock, RLock
from weakref import WeakValueDictionary

import yaml
from pydantic import TypeAdapter, ValidationError

from .config import Config, load_config
from .models import Edge, SkillNode, TopicNode


_vault_locks = WeakValueDictionary()
_registry_lock = Lock()

_OPENING = re.compile(r"---(?:[ \t]+(?:#[^\n]*)?)?\n")
_BOUNDARY = re.compile(r"^---[ \t]*(?:\r?\n|\Z)", re.MULTILINE)
_LINK_ADAPTER = TypeAdapter(list[Edge])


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
    if closing.group().endswith("\r\n"):
        body = body.replace("\r\n", "\n")
    return meta, body.removesuffix("\n")


class _FrontmatterDumper(yaml.Dumper):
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


def _serialize_node(node: TopicNode | SkillNode) -> str:
    meta = node.frontmatter_dict()
    # Both models omit falsy edge fields, but a missing weight reloads as 0.5.
    for record, edge in zip(meta.get("connects_to", []), node.connects_to):
        if edge.weight == 0:
            record["weight"] = edge.weight
    return serialize_frontmatter(meta, node.body)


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


def _merge_links(previous: list[Edge], pending: list[Edge], saved: list[Edge]) -> list[Edge]:
    if saved == previous:
        return pending

    local = _align_links(previous, pending)
    current = _align_links(previous, saved)
    for key, old in enumerate(previous):
        edit = local.pop(key, None)
        if edit is None:
            current.pop(key, None)
        elif key in current:
            if edit.reason != old.reason:
                current[key].reason = edit.reason
            if edit.weight != old.weight:
                current[key].weight = edit.weight
    # Only additions remain. Keep saved order and append unmatched drafts.
    current.update(local)
    return list(current.values())


class Vault:
    """A Conv knowledge graph backed by the filesystem.

    Data lives at config.data_path (default ~/.conv/).
    """

    def __init__(self, config: Config | None = None, config_path: str | None = None):
        self.config = config or load_config(config_path)
        self._baseline: dict[Path, TopicNode | SkillNode] = {}
        self.topics: dict[str, TopicNode] = {}
        self.skills: dict[str, SkillNode] = {}
        self.forward: dict[str, list[Edge]] = defaultdict(list)
        self.reverse: dict[str, list[tuple[str, Edge]]] = defaultdict(list)
        # A source slug alone cannot distinguish topic and skill backlinks.
        # In each reverse list, all topic entries precede the skill entries.
        self._topic_backlink_count: dict[str, int] = defaultdict(int)
        # Views of the same directory must serialize the entire read-modify-write.
        with _registry_lock:
            self._write_lock = _vault_locks.setdefault(self.data_path.resolve(), RLock())

    @property
    def data_path(self) -> Path:
        return self.config.data_path

    def ensure_dirs(self) -> None:
        """Create data directories if they don't exist."""
        for d in [self.config.topics_dir, self.config.skills_dir,
                  self.config.inbox_dir, self.config.tmp_dir]:
            d.mkdir(parents=True, exist_ok=True)

    def load(self) -> Vault:
        """Load all topics and skills from disk, build indexes."""
        # Never rebuild between file replacement and edge publication.
        with self._write_lock:
            self._baseline.clear()
            self.topics.clear()
            self.skills.clear()
            self.forward.clear()
            self.reverse.clear()
            self._topic_backlink_count.clear()

            self._load_topics()
            self._load_skills()
            self._build_indexes()
        return self

    def _load_topics(self) -> None:
        td = self.config.topics_dir
        if not td.exists():
            return
        for f in sorted(td.glob("*.md")):
            slug = f.stem
            meta, body = parse_frontmatter(f)
            node = TopicNode(slug=slug, path=f, body=body, **meta)
            node._has_frontmatter = bool(meta)
            if not node.topic:
                node.topic = slug
            self.topics[slug] = node
            self._baseline[f] = node.model_copy(deep=True)

    def _load_skills(self) -> None:
        sd = self.config.skills_dir
        if not sd.exists():
            return
        for f in sorted(sd.glob("*.md")):
            slug = f.stem
            meta, body = parse_frontmatter(f)
            node = SkillNode(slug=slug, path=f, body=body, **meta)
            if not node.skill:
                node.skill = slug
            self.skills[slug] = node
            self._baseline[f] = node.model_copy(deep=True)

    def _build_indexes(self) -> None:
        for node in self._baseline.values():
            self._index_links(node.slug, node.connects_to, skill=isinstance(node, SkillNode))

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

    def _publish_links(self, node: TopicNode | SkillNode) -> None:
        """Replace only this source's links after a successful save."""
        slug = node.slug
        # A topic and skill can share a slug. Read the sibling's durable
        # links, since its merge baseline can predate another writer's edit.
        if isinstance(node, TopicNode):
            topic_links = node.connects_to
            skill_links = self._saved_links(self.config.skills_dir / f"{slug}.md")
        else:
            topic_links = self._saved_links(self.config.topics_dir / f"{slug}.md")
            skill_links = node.connects_to

        for target in {edge.target for edge in self.forward.pop(slug, [])}:
            incoming = self.reverse[target]
            split = self._topic_backlink_count.pop(target)
            topics = [pair for pair in incoming[:split] if pair[0] != slug]
            incoming[:] = topics + [pair for pair in incoming[split:] if pair[0] != slug]
            if incoming:
                self._topic_backlink_count[target] = len(topics)
            else:
                del self.reverse[target]
        self._index_links(slug, topic_links, skill=False)
        self._index_links(slug, skill_links, skill=True)

    def get(self, slug: str) -> TopicNode | SkillNode | None:
        return self.topics.get(slug) or self.skills.get(slug)

    def all_slugs(self) -> list[str]:
        return sorted(set(list(self.topics.keys()) + list(self.skills.keys())))

    def edges_from(self, slug: str) -> list[Edge]:
        return self.forward.get(slug, [])

    def edges_to(self, slug: str) -> list[tuple[str, Edge]]:
        return self.reverse.get(slug, [])

    def _atomic_write(self, path: Path, content: str) -> None:
        """Write to tmp, then os.replace() for crash safety."""
        self.config.tmp_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(dir=self.config.tmp_dir, suffix=".md")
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

    def _save_node(self, node: TopicNode | SkillNode) -> None:
        from .privacy import redact_text

        # Snapshot before writing so edits during replacement remain pending.
        snapshot = node.model_copy(deep=True)
        content = redact_text(_serialize_node(snapshot))
        try:
            self._atomic_write(snapshot.path, content)
            self._baseline[snapshot.path] = snapshot
            self._publish_links(snapshot)
        except BaseException:
            # If replacement completed, a later revert is an edit relative
            # to this snapshot. Never adopt an unrelated writer's version.
            try:
                persisted = snapshot.path.read_bytes()
            except OSError:
                persisted = None
            if persisted == content.encode("utf-8"):
                self._baseline[snapshot.path] = snapshot
            # Other nodes may contain drafts or be stale. Read durable links
            # without replacing those nodes or their merge baselines.
            self._recover_links()
            raise

    def _saved_links(self, path: Path) -> list[Edge]:
        """Read links without validating unrelated draft fields."""
        try:
            meta, _ = parse_frontmatter(path)
            return _LINK_ADAPTER.validate_python(meta.get("connects_to", []))
        except FileNotFoundError:
            return []
        except (OSError, UnicodeError, ValidationError):
            # Keep the last known links for an unreadable draft.
            previous = self._baseline.get(path)
            return previous.connects_to if previous is not None else []

    def _recover_links(self) -> None:
        """Rebuild both indexes from disk, including other writers' links."""
        saved = Vault(self.config)
        for directory, skill in ((self.config.topics_dir, False), (self.config.skills_dir, True)):
            for path in sorted(directory.glob("*.md")):
                saved._index_links(path.stem, self._saved_links(path), skill=skill)
        self.forward, self.reverse = saved.forward, saved.reverse
        self._topic_backlink_count = saved._topic_backlink_count

    def save_topic(self, node: TopicNode) -> None:
        with self._write_lock:
            if node.path is None:
                node.path = self.config.topics_dir / f"{node.slug}.md"
            self._save_node(node)

    def save_skill(self, node: SkillNode) -> None:
        with self._write_lock:
            if node.path is None:
                node.path = self.config.skills_dir / f"{node.slug}.md"
            self._save_node(node)

    def add_edge(self, source: str, target: str, weight: float, reason: str) -> None:
        # Serialize snapshot creation through index publication so a later
        # save cannot overwrite a concurrent edge with a stale snapshot.
        with self._write_lock:
            self._add_edge(source, target, weight, reason)

    def _refresh_source(
        self, node: TopicNode | SkillNode, path: Path, *, force: bool = False
    ) -> None:
        """Refresh the caller's node in place, including links saved by other views."""
        try:
            meta, body = parse_frontmatter(path)
        except FileNotFoundError:
            if not force:
                raise
            # A previously saved source may have moved out of the vault.
            if self._baseline.pop(path, None) is not None:
                collection = self.topics if isinstance(node, TopicNode) else self.skills
                collection.pop(node.slug, None)
            return
        current = type(node)(slug=node.slug, path=path, body=body, **meta)
        if isinstance(current, TopicNode):
            current.topic = current.topic or node.slug
            current._has_frontmatter = bool(meta)
        else:
            current.skill = current.skill or node.slug
        # Only import fields that the caller hasn't edited since load/save.
        # Keep the baseline independent of mutable live values.
        previous = self._baseline.get(path)
        self._baseline[path] = current.model_copy(deep=True)
        if previous is not None and previous != current:
            for field in type(node).model_fields:
                if field != "connects_to" and getattr(node, field) == getattr(previous, field):
                    setattr(node, field, getattr(current, field))
            if isinstance(node, TopicNode):
                node._has_frontmatter = current.has_frontmatter
                missing = object()
                for key in previous.model_extra.keys() | current.model_extra.keys():
                    if node.model_extra.get(key, missing) != previous.model_extra.get(key, missing):
                        continue
                    if key in current.model_extra:
                        node.model_extra[key] = current.model_extra[key]
                    else:
                        node.model_extra.pop(key, None)
        if not force:
            # Merge pending edits onto the latest links. During failure
            # recovery both indexes must instead reflect exactly what persisted.
            if previous is not None and node.connects_to != previous.connects_to:
                current.connects_to = _merge_links(
                    previous.connects_to, node.connects_to, current.connects_to
                )
            elif node.connects_to == current.connects_to:
                return
        node.connects_to = current.connects_to

    def _add_edge(self, source: str, target: str, weight: float, reason: str) -> None:
        node = self.get(source)
        if node is None:
            raise KeyError(f"Node '{source}' not found")

        directory = self.config.topics_dir if isinstance(node, TopicNode) else self.config.skills_dir
        path = node.path or directory / f"{source}.md"
        if path.exists():
            self._refresh_source(node, path)

        existing = node.edge_to(target) if hasattr(node, "edge_to") else None
        # Stage the write separately to preserve caller references on failure.
        edge = Edge(target=target, weight=weight, reason=reason)
        edges = [edge if item is existing else item for item in node.connects_to]
        if existing is None:
            edges.append(edge)
        pending = node.model_copy(update={"connects_to": edges})
        try:
            if isinstance(pending, TopicNode):
                self.save_topic(pending)
            else:
                self.save_skill(pending)

            node.path = pending.path
            if existing is not None:
                existing.weight = edge.weight
                existing.reason = edge.reason
            else:
                node.connects_to.append(edge)
        except BaseException:
            # Replacement may have succeeded before the interruption.
            self._refresh_source(node, path, force=True)
            raise
