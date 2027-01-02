"""LLM extraction pipeline — extracts structured knowledge from raw text.

Budget-aware: falls back to keyword extraction when over limit.
"""

from __future__ import annotations

import json
import re
from typing import Any

from .budget import BudgetLedger
from .config import Config
from .llm import _estimate_cost, response_text
from .privacy import redact, redact_text
from .privacy import redacting_print as print
from .schema import ADDABLE_NODE_TYPES, EDGE_TYPES, normalize_edge_type


def _get_client(config: Config, timeout: float | None = None):
    # Key resolution has ONE authority: llm.resolve_api_key. This used to do a
    # bare os.environ.get(config.llm.api_key_env), which silently broke every
    # install using the comma-separated fallback syntax that llm.py has always
    # supported — a config of "ORG_OPENAI_API_KEY,OPENAI_API_KEY" looked up an
    # env var of that literal name, found nothing, and fell back to keyword
    # extraction forever. Two resolvers for one fact is how that happened.
    from .llm import get_client, resolve_api_key
    key, tried = resolve_api_key(config)
    # Auto-enable: if the API key exists in the environment, use LLM regardless
    # of config.llm.enabled.  Only skip when there's no key AND not explicitly enabled.
    if not key and not config.llm.enabled:
        return None
    if not key:
        # Explicitly enabled but no key
        import sys
        print(f"Warning: LLM enabled but none of {tried} are set. "
              f"Falling back to keyword extraction.", file=sys.stderr)
        return None
    if config.llm.enabled:
        return get_client(config, timeout=timeout)
    # Auto-enable path: llm.get_client refuses when `enabled` is false, so
    # build the same provider-aware client against a temporary enabled copy
    # rather than reimplementing provider dispatch here. This module used to
    # hardcode `import anthropic`, which sent an OpenAI key to Anthropic's SDK
    # whenever provider was openai.
    return get_client(config.model_copy(update={
        "llm": config.llm.model_copy(update={"enabled": True})}), timeout=timeout)


# ── LLM extraction ─────────────────────────────────────────────────────

EXTRACT_PROMPT = """Analyze this text and extract structured knowledge.

TEXT:
{text}

EXISTING GRAPH NODES (for linking, not duplication):
{existing_titles}

Return ONLY valid JSON:
{{
  "concepts": [
    {{"title": "short clear title", "content": "1-3 sentence summary", "domains": ["domain"], "type": "concept"}}
  ],
  "decisions": [
    {{"title": "what was decided", "rationale": "why", "type": "decision"}}
  ],
  "questions": [
    {{"question": "open question text", "context": "what prompted it", "type": "question"}}
  ],
  "connections": [
    {{"from_title": "source node", "to_title": "target node", "type": "relates_to", "why": "reason"}}
  ],
  "bridge_opportunities": [
    {{"concept_a": "node A", "concept_b": "node B", "potential_link": "why they might connect"}}
  ]
}}

Rules:
- Prefer linking to EXISTING nodes over creating new ones
- Only create new concept nodes for genuinely new ideas
- Bridge opportunities are cross-domain connections the user didn't explicitly make
- Keep titles plain and boring — good for retrieval, not for display
- Decisions must have rationale
- Questions must be genuinely open (not rhetorical)
- A connection's "type" must be exactly one of: {edge_types}. Use relates_to when no other fits"""


_TYPE_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,31}")


def _shown_type(value: Any) -> str:
    """A proposed type as the ledger may show it.

    The model read a private conversation, so only a single name-like word is
    repeated; anything else could be a piece of that conversation.
    """
    if isinstance(value, str) and _TYPE_NAME.fullmatch(value.strip()):
        return repr(value.strip())
    return "(not shown)"


_UNTITLED = "note without a title left out"


def _usable_notes(raw: Any, title_key: str, problems: list[str]) -> list[dict] | None:
    """The model's notes of one kind, without the fields nothing can be made of.

    The note is what matters, so a bad field is treated as one the model left
    out: a note with an invented type gets the caller's default type. Only an
    item with no title is dropped. Each thing changed is added to ``problems``.

    Returns None when notes were proposed and none can be read: that is a list
    we did not understand, not a text with nothing in it.
    """
    if raw is None:
        return []
    if not isinstance(raw, list):
        return None
    notes = []
    for item in raw:
        title = item.get(title_key) if isinstance(item, dict) else None
        if not isinstance(title, str) or not title.strip():
            problems.append(_UNTITLED)
            continue
        note = {key: value for key, value in item.items() if value is not None}
        for key in ("content", "rationale", "statement", "context"):
            if note.get(key) in ([], {}):
                note[key] = ""
            elif not isinstance(note.get(key, ""), str):
                # Still what the model had to say: a list of points, a number.
                note[key] = json.dumps(note[key], ensure_ascii=False)
                problems.append(f"{key} that is not text kept as JSON")
        if "type" in note:
            proposed = note.pop("type")
            name = proposed.strip().lower() if isinstance(proposed, str) else ""
            if name in ADDABLE_NODE_TYPES:
                note["type"] = name
            else:
                problems.append(f"note type {_shown_type(proposed)} not used")
        domains = note.pop("domains", [])
        if isinstance(domains, str):
            domains = [part for part in domains.split(",") if part.strip()]
        entries = domains if isinstance(domains, list) else [None]
        note["domains"] = [entry.strip() for entry in entries
                           if isinstance(entry, str) and entry.strip()]
        if len(note["domains"]) < len(entries):
            problems.append("unusable domains left out")
        notes.append(note)
    return notes if notes or not raw else None


def _usable_connections(raw: Any, problems: list[str]) -> list[dict]:
    """The model's links that have two ends and a type Kindex can store.

    A link is an extra to the notes it joins. An unusable one is left out here,
    so it can neither take a note down with it nor put a made-up relation in
    the graph. Each thing left out is added to ``problems``.
    """
    if raw is None:
        return []
    if not isinstance(raw, list):
        problems.append("links that are not a list left out")
        return []
    links = []
    for item in raw:
        if not isinstance(item, dict):
            problems.append("link that is not an object left out")
            continue
        proposed = item.get("type", "relates_to")
        if not all(isinstance(item.get(end), str) and item[end].strip()
                   for end in ("from_title", "to_title")):
            problems.append(f"link of type {_shown_type(proposed)} without two titles left out")
            continue
        edge_type = normalize_edge_type(proposed)
        if edge_type is None:
            problems.append(f"link of unknown type {_shown_type(proposed)} left out")
            continue
        link = dict(item, type=edge_type)
        if not isinstance(link.get("why", ""), str):
            if link.pop("why") is not None:
                problems.append("link reason that is not text left out")
        links.append(link)
    return links


def linked_node(store, title: str) -> dict | None:
    """The node that one end of an extracted link names: the one with exactly
    this title, or else the only active one it names without the spaces around it."""
    node = store.get_node_by_title(title)
    if node or title == title.strip():
        return node
    named = [n for n in store._nodes_named(title.strip()) if n.get("status") == "active"]
    if len(named) > 1:
        record_extraction_problems(["link to a title that several nodes have left out"], store.config)
    return named[0] if len(named) == 1 else None


def _usable_bridges(raw: Any, problems: list[str]) -> list[dict]:
    """The model's suggestions that name two concepts."""
    if raw is None:
        return []
    bridges = [
        bridge for bridge in (raw if isinstance(raw, list) else []) if isinstance(bridge, dict)
        and all(isinstance(bridge.get(end), str) and bridge[end].strip() for end in ("concept_a", "concept_b"))
        and isinstance(bridge.get("potential_link", ""), str)]
    if not isinstance(raw, list) or len(bridges) < len(raw):
        problems.append("unusable bridge left out")
    return bridges


_NOTE_KINDS = (("concepts", "title"), ("decisions", "title"), ("questions", "question"))


def _usable_extraction(reply: Any, problems: list[str]) -> tuple[dict, list[str]] | None:
    """What the callers can store of the model's reply, and the kinds of note in
    it that could not be read. None when a reply that held something, or is not
    an extraction at all, leaves nothing to store.

    Limits that belong to one caller (the review queue's) are left to it.
    """
    kinds = [kind for kind, _ in _NOTE_KINDS] + ["connections", "bridge_opportunities"]
    if not isinstance(reply, dict) or not set(kinds) & reply.keys():
        problems.append("reply that is not an extraction")
        return None
    extraction, unread, found = dict(reply), [], len(problems)
    for kind, title_key in _NOTE_KINDS:
        notes = _usable_notes(reply.get(kind), title_key, problems)
        if notes is None:
            unread.append(kind)
            problems.append(f"{kind} that cannot be read")
        extraction[kind] = notes or []
    extraction["connections"] = _usable_connections(reply.get("connections"), problems)
    extraction["bridge_opportunities"] = _usable_bridges(reply.get("bridge_opportunities"), problems)
    if len(problems) > found and not any(extraction[kind] for kind in kinds):
        return None
    return extraction, unread


_LEDGER_DETAIL = 150  # a ledger message holds 200 characters, the rest is cut


def record_extraction_problems(problems: list[str], config: Config) -> None:
    """Record all that one extraction had dropped or changed, in as few ledger
    events as hold it: a message that is too long would lose its end."""
    if not problems:
        return
    from collections import Counter

    from .config import record_degraded
    messages: list[str] = []
    for text, count in Counter(problems).items():
        text = f"{text} (x{count})" if count > 1 else text
        if messages and len(messages[-1]) + len(text) + 2 <= _LEDGER_DETAIL:
            messages[-1] += f"; {text}"
        else:
            messages.append(text)
    for part, message in enumerate(messages, 1):
        if len(messages) > 1:
            message = f"{len(problems)} problems, part {part} of {len(messages)}: {message}"
        record_degraded("extract", ValueError(message), config=config)


def llm_extract(
    text: str,
    existing_titles: list[str],
    config: Config,
    ledger: BudgetLedger,
    timeout: float | None = None,
    failures: list[str] | None = None,
) -> dict | None:
    """Run LLM extraction pass. Returns structured dict or None if unavailable.

    ``timeout`` bounds the request (a hook passes its own budget). When the
    model was asked and its answer could not be had or read, that is added to
    ``failures``: the result then says less than the text may hold."""
    if not ledger.can_spend():
        return None

    client = _get_client(config) if timeout is None else _get_client(config, timeout=timeout)
    if client is None:
        return None

    titles_str = ", ".join(redact(existing_titles[:100]))
    prompt = EXTRACT_PROMPT.format(text=redact_text(text)[:4000], existing_titles=titles_str,
                                   edge_types=", ".join(EDGE_TYPES))

    try:
        response = client.messages.create(
            model=config.llm.model,
            max_tokens=1000,
            messages=[{"role": "user", "content": prompt}],
        )

        cost = _estimate_cost(
            config.llm.model,
            response.usage.input_tokens,
            response.usage.output_tokens,
        )
        ledger.record(cost, model=config.llm.model, purpose="extract",
                      tokens_in=response.usage.input_tokens,
                      tokens_out=response.usage.output_tokens)

        text_out = response_text(response)
        # Extract JSON from response
        if "```json" in text_out:
            text_out = text_out.split("```json")[1].split("```")[0]
        elif "```" in text_out:
            text_out = text_out.split("```")[1].split("```")[0]

        # JSON can escape half a character, which no store can write: one of
        # those becomes "?" rather than costing the note it is in.
        reply = json.dumps(json.loads(text_out), ensure_ascii=False).encode("utf-8", "replace")
        reply = redact(json.loads(reply))
    except Exception as error:
        if failures is not None:
            failures.append(type(error).__name__)
        if isinstance(error, json.JSONDecodeError):
            record_extraction_problems(["reply that is not JSON"], config)
        if "timeout" in type(error).__name__.lower():
            # The request was sent and may have been billed; the budget
            # counts its input rather than nothing.
            ledger.record(
                _estimate_cost(config.llm.model, len(prompt) // 4, 0),
                model=config.llm.model, purpose="extract",
                estimate=_estimate_cost(config.llm.model, len(prompt) // 4, 1000),
            )
        return None

    problems: list[str] = []
    usable = _usable_extraction(reply, problems)
    record_extraction_problems(problems, config)
    if usable is None:
        # The caller falls back to keyword extraction. Passing on an empty
        # result would say that the text held nothing worth keeping.
        if failures is not None:
            failures.append("unusable reply")
        return None
    extraction, unread = usable
    if unread:
        # The same for one kind of note, without giving up the rest.
        instead = keyword_extract(text, existing_titles=existing_titles)
        extraction.update({kind: instead[kind] for kind in unread})
    if failures is not None and (unread or _UNTITLED in problems):
        failures.append("unreadable notes")
    return extraction


# ── Keyword fallback ───────────────────────────────────────────────────

def keyword_extract(text: str, existing_titles: list[str] | None = None) -> dict:
    """Keyword-based extraction when LLM unavailable.

    Extracts concepts (capitalized phrases, noun phrases, quoted terms),
    decisions, questions, connections, and bridge opportunities.
    """
    text = redact_text(text)
    if existing_titles is None:
        existing_titles = []
    existing_lower = {t.lower(): t for t in existing_titles}

    concepts = []
    connections = []
    decisions = []
    questions = []
    bridge_opportunities = []
    # ── Concept extraction ─────────────────────────────────────────────

    noun_phrase = re.compile(
        r'\b([a-z]+(?:\s+[a-z]+){1,3})\s+(system|pattern|architecture|model|framework|'
        r'algorithm|method|approach|technique|protocol|strategy|mechanism|process|structure|'
        r'design|concept|principle|theory|analysis)\b',
        re.IGNORECASE,
    )
    quoted = {m.span(1): m[1] for m in re.finditer(r'"([^"]{3,50})"', text)}
    # A single quoted spelling can overlap prose. Multiple literal spellings
    # must remain distinguishable even when they match the noun grammar.
    spellings = {}
    for literal in quoted.values():
        key = " ".join(literal.lower().split())
        spellings.setdefault(key, set()).add(literal.lower())

    by_phrase = {}

    def add_concept(phrase: str, content: str = "", *, context: str = "") -> None:
        # Compare complete phrases before truncating learned titles for display.
        key = phrase.lower()
        if noun_phrase.fullmatch(phrase):
            normalized = " ".join(key.split())
            literals = spellings.get(normalized, ())
            # Flatten wrapped prose for storage, preserving literal whitespace
            # in quoted terms such as regular expressions.
            if key not in literals:
                # Only try the start of each space run. Retrying every suffix
                # costs quadratic time when no line break or tab follows.
                phrase = re.sub(r"(?<! ) *[\t\r\n\f\v]\s*", " ", phrase)
                key = phrase.lower()
            if len(literals) < 2:
                key = normalized
        if key not in by_phrase:
            concept = {
                "title": phrase[:60] if content else phrase,
                "content": content,
                "domains": [],
                "type": "concept",
            }
            by_phrase[key] = concept
            concepts.append(concept)
        concept = by_phrase[key]
        if content and not concept["content"]:
            concept["content"] = content
        # Candidate staging uses source context when there is no learned summary.
        if context:
            concept.setdefault("context", context)

    # 1. Capitalized multi-word phrases (proper nouns / concepts)
    phrases = re.findall(r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b', text)
    for phrase in phrases:
        if len(phrase) > 5:
            add_concept(phrase)

    # 2. Noun phrases: adjective+noun or noun+noun patterns (lowercase)
    for match in noun_phrase.finditer(text):
        full_phrase = quoted.get(match.span(), f"{match[1]} {match[2]}")
        if len(full_phrase) > 5:
            # Candidate content accepts LF but rejects carriage returns.
            context = match[0].replace("\r\n", "\n").replace("\r", "\n")
            add_concept(full_phrase, context=context)

    # 3. Quoted terms
    for q in quoted.values():
        add_concept(q)

    # 4. "learned that ..." patterns
    learned_patterns = re.findall(
        r'(?:learned that|discovered that|found out that|realized that|'
        r'understood that|noticed that|need to investigate)\s+(.{10,100}?)(?:\.|$)',
        text, re.IGNORECASE,
    )
    for finding in learned_patterns:
        add_concept(finding.strip(), content=finding.strip())

    # ── Decision extraction ────────────────────────────────────────────

    decision_patterns = re.findall(
        r'(?:decided to|chose to|went with|will use|choosing|opted for|'
        r'decision:\s*|decided that)\s+(.{5,120}?)(?:\.|;|$)',
        text, re.IGNORECASE,
    )
    for dec in decision_patterns:
        # Try to extract rationale from "because" / "since" clauses
        rationale = ""
        rat_match = re.search(r'\b(?:because|since|due to|so that)\s+(.+)', dec, re.IGNORECASE)
        if rat_match:
            rationale = rat_match.group(1).strip()
            title_part = dec[:dec.lower().find(rat_match.group(0).lower())].strip()
        else:
            title_part = dec.strip()
        decisions.append({
            "title": title_part[:60] if title_part else dec.strip()[:60],
            "rationale": rationale,
            "statement": dec.strip(),  # the title is cut to 60 characters
            "type": "decision",
        })

    # ── Question extraction ────────────────────────────────────────────

    for line in text.split('\n'):
        line = line.strip()
        if line.endswith('?') and len(line) > 10:
            questions.append({
                "question": line,
                "context": "",
                "type": "question",
            })

    # Also extract inline question patterns
    q_patterns = re.findall(
        r'(?:question about|wondering about|curious about|not sure (?:if|whether|how|why))\s+'
        r'(.{5,100}?)(?:\.|;|$)',
        text, re.IGNORECASE,
    )
    for q in q_patterns:
        q_text = q.strip()
        if not q_text.endswith('?'):
            q_text += '?'
        if not any(existing.get("question", "").lower() == q_text.lower() for existing in questions):
            questions.append({
                "question": q_text,
                "context": "",
                "type": "question",
            })

    # ── Connection detection ───────────────────────────────────────────

    conn_patterns = [
        r'(?:similar to|same as|connects to|related to|reminds me of)\s+["\']?(\w[\w\s]{2,30})',
        r'(\w[\w\s]{2,30})\s+(?:is like|is related to|is similar to)',
    ]
    for pattern in conn_patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        for m in matches:
            connections.append({
                "from_title": "",  # needs resolution
                "to_title": m.strip(),
                "type": "relates_to",
                "why": "detected in text",
            })

    # ── Bridge opportunity detection ───────────────────────────────────

    # 1. Explicit cross-domain patterns: "X is similar to Y", "X reminds me of Y",
    #    "like X but for Y"
    bridge_patterns = [
        # "X is similar to Y" / "X reminds me of Y"
        (r'(\w[\w\s]{2,30}?)\s+(?:is similar to|reminds me of|is like|is analogous to)\s+'
         r'(\w[\w\s]{2,30})'),
        # "like X but for Y"
        r'like\s+(\w[\w\s]{2,30}?)\s+but\s+for\s+(\w[\w\s]{2,30})',
    ]
    for pattern in bridge_patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        for m in matches:
            a, b = m[0].strip(), m[1].strip()
            if a and b and a.lower() != b.lower():
                bridge_opportunities.append({
                    "concept_a": a,
                    "concept_b": b,
                    "potential_link": f"Cross-domain analogy detected in text",
                })

    # 2. Concepts in the text that match existing graph titles
    all_extracted_titles = [c["title"].lower() for c in concepts]
    text_lower = text.lower()
    matching_existing = []
    for et_lower, et_original in existing_lower.items():
        if et_lower in text_lower and len(et_lower) > 3:
            matching_existing.append(et_original)

    # Bridge: connect newly extracted concepts to matching existing titles
    if matching_existing and concepts:
        for existing_title in matching_existing[:5]:
            for concept in concepts[:5]:
                if concept["title"].lower() != existing_title.lower():
                    bridge_opportunities.append({
                        "concept_a": concept["title"],
                        "concept_b": existing_title,
                        "potential_link": (
                            f"New concept '{concept['title']}' co-occurs with "
                            f"existing node '{existing_title}' in the same text"
                        ),
                    })

    # 3. Cross-paragraph concept bridging: concepts appearing in different paragraphs
    paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
    if len(paragraphs) >= 2:
        para_concepts: list[set[str]] = []
        for para in paragraphs:
            para_lower = para.lower()
            found = set()
            for c in concepts:
                if c["title"].lower() in para_lower:
                    found.add(c["title"])
            para_concepts.append(found)

        # Find concepts that appear in different paragraphs (cross-topic bridging)
        for i in range(len(para_concepts)):
            for j in range(i + 1, len(para_concepts)):
                shared = para_concepts[i] & para_concepts[j]
                only_i = para_concepts[i] - shared
                only_j = para_concepts[j] - shared
                for ci in list(only_i)[:2]:
                    for cj in list(only_j)[:2]:
                        bridge_opportunities.append({
                            "concept_a": ci,
                            "concept_b": cj,
                            "potential_link": (
                                "Concepts appear in different sections of the same text, "
                                "suggesting a cross-domain connection"
                            ),
                        })

    return {
        "concepts": concepts[:10],
        "decisions": decisions[:5],
        "questions": questions[:5],
        "connections": connections[:5],
        "bridge_opportunities": bridge_opportunities[:10],
    }


def extract(
    text: str,
    existing_titles: list[str],
    config: Config,
    ledger: BudgetLedger,
    timeout: float | None = None,
    failures: list[str] | None = None,
) -> dict:
    """Extract knowledge — LLM if available, keyword fallback otherwise.

    ``failures`` is as for ``llm_extract``."""
    reporting = {} if failures is None else {"failures": failures}
    result = llm_extract(text, existing_titles, config, ledger, timeout=timeout, **reporting)
    if result is not None:
        return result
    return keyword_extract(text, existing_titles=existing_titles)


# ── Session summarization ─────────────────────────────────────────────

SESSION_SUMMARIZE_PROMPT = """Summarize this Claude Code session in one short paragraph. The summary
becomes the content of the session's node in a knowledge graph, where later sessions read
it to recall what this one was about.

SESSION TEXT:
{text}

Address these questions in your summary:
- What was the main goal of this session?
- What was accomplished?
- What decisions were made?
- What open questions remain?

Return only the summary text, with no formatting or labels."""


def llm_summarize_session(text: str, config: Config, ledger: BudgetLedger) -> str | None:
    """Use LLM to generate a concise summary of a session.

    Returns a short summary, or None if LLM unavailable.
    """
    if not ledger.can_spend():
        return None

    client = _get_client(config)
    if client is None:
        return None

    prompt = SESSION_SUMMARIZE_PROMPT.format(text=redact_text(text)[:4000])

    try:
        response = client.messages.create(
            model=config.llm.model,
            max_tokens=200,
            messages=[{"role": "user", "content": prompt}],
        )

        cost = _estimate_cost(
            config.llm.model,
            response.usage.input_tokens,
            response.usage.output_tokens,
        )
        ledger.record(cost, model=config.llm.model, purpose="session-summarize",
                      tokens_in=response.usage.input_tokens,
                      tokens_out=response.usage.output_tokens)

        return redact_text(response_text(response).strip())
    except Exception:
        return None
