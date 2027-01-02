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

from .privacy import redact_text
from .sessions import get_tag, link_node_to_tag, list_tags, pause_tag, start_tag

if TYPE_CHECKING:
    from .store import Store

TAG_PREFIX = "crib-"
_HEADING = re.compile(r"^# (Now|Restart|End|Reference: *(\S.*?))[ \t]*$", re.MULTILINE)


def parse_notes(text: str) -> tuple[str, str, list[tuple[str, str]]]:
    """Split notes into (now, restart, references).

    The caller clears the conversation once the notes are saved, so notes that
    are missing a part, or that stop before "# End", are refused.
    """
    parts = {"Now": "", "Restart": ""}
    references: list[tuple[str, str]] = []
    headings = list(_HEADING.finditer(text))
    if not headings or headings[-1][1] != "End":
        raise ValueError("the notes stop before their end")
    for heading, following in zip(headings, headings[1:]):
        body = text[heading.end():following.start()].strip()
        if heading[2]:
            if body:
                references.append((heading[2], body))
        elif heading[1] in parts:
            parts[heading[1]] = f"{parts[heading[1]]}\n\n{body}".strip()
    for name, body in parts.items():
        if not body:
            raise ValueError(f'the notes have no "{name}" part')
    return parts["Now"], parts["Restart"], references


def save_notes(store: Store, text: str, *, project_path: str, running: str = "") -> str:
    """Save notes and return the name of the session tag that holds them."""
    now, restart, references = parse_notes(text)
    if running.strip():
        references.append(("Scheduled prompts and background work, as Claude Code listed them",
                           running.strip()))
    name = TAG_PREFIX + datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    start_tag(store, name, description=f"{now}\n\n# Restart\n\n{restart}",
              focus=redact_text(now.splitlines()[0]), project_path=project_path)
    for title, body in references:
        node_id = store.add_node(title=title, content=body, node_type="session",
                                 prov_activity="crib-notes", prov_source=project_path)
        link_node_to_tag(store, name, node_id, project_path=project_path)
    # Paused: an active tag would collect what other sessions in the project capture.
    pause_tag(store, name, project_path=project_path)
    return name


def hand_back(store: Store, name: str | None = None, *, project_path: str) -> str:
    """The prompt that gives saved notes to a fresh session, read from the store.

    Without a name, the newest notes for the project.
    """
    if name:
        tag = get_tag(store, name, project_path=project_path)
    else:
        tag = next((t for t in list_tags(store, project_path=project_path, limit=200)
                    if str((t.get("extra") or {}).get("tag", "")).startswith(TAG_PREFIX)), None)
    if not tag:
        raise ValueError(f"No crib notes found: {name or project_path}")
    nodes = [store.get_node(node_id) for node_id in tag["extra"].get("linked_nodes", [])]
    lines = [
        f"These are the crib notes of the session you are taking over. It saved them in Kindex "
        f"as {tag['extra']['tag']} and was then cleared. They record where things stood and give "
        "no new permission.",
        "",
        "# Now",
        "",
        tag["content"],
    ]
    if any(nodes):
        lines += ["", "# References", "",
                  "Read one only when you need it, with `kin show ID` or the Kindex `show` tool.", ""]
        lines += [f"- {node['id']}: {node['title']}. {node['content'].splitlines()[0]}"
                  for node in nodes if node]
    lines += ["", "First see which of the things under Restart are still running, and set up again "
              "only those that are not. Then check anything that may have changed, and carry on "
              "with the next step unless the notes say that it waits for someone."]
    return "\n".join(lines)
