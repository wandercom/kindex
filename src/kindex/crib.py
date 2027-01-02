"""Crib notes: what a session hands to the fresh one that replaces it.

A paused session tag holds what the fresh session needs at once. Longer notes
are nodes of their own, and the fresh session gets only their references. All
of them are session nodes: session state, not knowledge that retrieval or the
dream cycle should treat as fact.
"""

from __future__ import annotations

import datetime
import re
from typing import TYPE_CHECKING

from .sessions import get_tag, link_node_to_tag, list_tags, start_tag

if TYPE_CHECKING:
    from .store import Store

TAG_PREFIX = "crib-"
_HEADING = re.compile(r"^# (?:(Now|Restart|End)[ \t]*|Reference:([^\r\n]*))\r?$", re.MULTILINE)


def parse_notes(text: str) -> tuple[str, str, list[tuple[str, str]]]:
    """Split notes into (now, restart, references).

    The caller clears the conversation once the notes are saved, so anything but
    the whole shape is refused: Now, Restart, any references, then "# End", each
    with something under it and nothing outside them.
    """
    headings = list(_HEADING.finditer(text))
    if not headings or headings[-1][1] != "End":
        raise ValueError("the notes stop before their end")
    if text[headings[-1].end():].strip():
        raise ValueError("the notes go on after their end")
    if text[:headings[0].start()].strip():
        raise ValueError("the notes don't start with their first heading")
    bodies = [text[heading.end():following.start()].strip()
              for heading, following in zip(headings, headings[1:])]
    for place, name in enumerate(("Now", "Restart")):
        if len(bodies) <= place or headings[place][1] != name or not bodies[place]:
            raise ValueError(f'the notes have no "{name}" part where it belongs')
    references = []
    for heading, body in zip(headings[2:-1], bodies[2:]):
        title = heading[2]
        if title is None:
            raise ValueError(f'the notes have a second "{heading[1]}" part')
        title = title.strip()
        if not title or not body:
            raise ValueError(f'the notes have a reference without a title or text: "{title}"')
        references.append((title, body))
    return bodies[0], bodies[1], references


def save_notes(store: Store, text: str, *, project_path: str, running: str = "") -> str:
    """Save notes, read them back, and return the name of the tag that holds them.

    The references go in first and the tag last, in one write that already names
    them all. A save that is cut short leaves no tag that looks complete. The tag
    starts paused: an active one would collect what other sessions capture.
    """
    from .privacy import redact_text

    now, restart, references = parse_notes(text)
    if running.strip():
        references.append(("Scheduled prompts and background work, as Claude Code listed them",
                           running.strip()))
    name = TAG_PREFIX + datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    description = f"{now}\n\n# Restart\n\n{restart}"
    node_ids = [store.add_node(title=title, content=body, node_type="session",
                               prov_activity="crib-notes", prov_source=project_path)
                for title, body in references]
    start_tag(store, name, description=description, focus=redact_text(now.splitlines()[0]),
              project_path=project_path, linked_nodes=node_ids, paused=True)
    for node_id in node_ids:
        link_node_to_tag(store, name, node_id, project_path=project_path)

    tag = get_tag(store, name, project_path=project_path)
    nodes = [store.get_node(node_id) for node_id in node_ids]
    if (not tag or tag["content"] != redact_text(description)
            or tag["extra"].get("session_status") != "paused"
            or tag["extra"].get("linked_nodes") != node_ids
            or [node and (node["title"], node["content"]) for node in nodes]
            != [(redact_text(title), redact_text(body)) for title, body in references]):
        raise ValueError(f"{name} didn't read back from Kindex as it was written")
    return name


def hand_back(store: Store, name: str | None = None, *, project_path: str) -> str:
    """The prompt that gives saved notes to a fresh session, read from the store.

    Without a name, the newest notes for the project.
    """
    if name:
        tag = get_tag(store, name, project_path=project_path)
    else:
        tag = next((t for t in list_tags(store, project_path=project_path, limit=-1)
                    if str((t.get("extra") or {}).get("tag", "")).startswith(TAG_PREFIX)), None)
    if not tag:
        raise ValueError(f"No crib notes found: {name or project_path}")
    nodes = {node_id: store.get_node(node_id) for node_id in tag["extra"].get("linked_nodes", [])}
    lines = [
        f"These are the crib notes of the session you are taking over. It saved them in Kindex "
        f"as {tag['extra']['tag']} and was then cleared. They record where things stood and give "
        "no new permission.",
        "",
        "# Now",
        "",
        tag["content"],
    ]
    if nodes:
        lines += ["", "# References", "",
                  "Read one only when you need it, with `kin show ID` or the Kindex `show` tool.", ""]
        for node_id, node in nodes.items():
            if not node:
                lines.append(f"- {node_id}: no longer in Kindex")
                continue
            # A listed prompt can be one very long line, and the node has it whole.
            first = node["content"].splitlines()[0]
            lines.append(f"- {node_id}: {node['title']}. {first[:300]}{'…' if len(first) > 300 else ''}")
    lines += ["", "First see which of the things under Restart are still running, and set up again "
              "only those that are not. Then check anything that may have changed, and carry on "
              "with the next step unless the notes say that it waits for someone."]
    return "\n".join(lines)
