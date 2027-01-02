"""Configuration loading — finds and merges config from multiple sources."""

from __future__ import annotations

import contextlib
import copy
import errno
import ipaddress
import os
import re
import shlex
import stat
from pathlib import Path
from typing import Any, Callable, Iterator, Literal
from urllib.parse import urlsplit

import yaml
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, ValidationError, field_validator, model_validator

from .secret_mask import SecretMaskConfig
from .secret_mask import configure as configure_secret_mask


# ── Config-resolution test seam (V1, AMENDMENT 1 contract) ──────────────
# A process-local binding that overrides HOME and all config/data paths.
# When active, every config resolution resolves beneath the bound root;
# module-level caches (MCP singletons) are invalidated on bind and release
# so post-import callers see the binding immediately (R1.1, R1.2, R1.4).
# See architecture.md AMENDMENT 1 for the full contract.

_bound_root: Path | None = None
_cache_invalidate_callbacks: list[Callable[[], None]] = []


def _register_cache_invalidate(fn: Callable[[], None]) -> None:
    """Register a callback fired on bind/unbind to clear module-level caches."""
    _cache_invalidate_callbacks.append(fn)


def _fire_cache_invalidate() -> None:
    for fn in list(_cache_invalidate_callbacks):
        try:
            fn()
        except Exception:
            pass


def bind_root(root: str | os.PathLike) -> None:
    """Bind config resolution to an explicit root directory (R1.1–R1.5).

    While a binding is active, every config resolution — data dir, config
    file, and any derived path — resolves beneath ``root``. ``HOME``, the
    environment, and the user config file are not consulted for path
    resolution while bound. Module-level caches (including the MCP store
    singleton) are invalidated immediately, so callers that imported the
    module before binding see the new root on their next resolution.

    Raises ``RuntimeError`` if a binding is already active — nested binding
    is a test bug, not a feature. Use ``bound_root`` for scoped binding that
    restores the prior state on exit.
    """
    global _bound_root
    if _bound_root is not None:
        raise RuntimeError(
            f"bind_root called while already bound to {_bound_root}; "
            f"unbind_root first or use bound_root()"
        )
    _bound_root = Path(root).resolve()
    _fire_cache_invalidate()


def unbind_root() -> None:
    """Release the active config binding, restoring normal precedence (R1.4).

    A no-op when no binding is active — never an error.
    """
    global _bound_root
    if _bound_root is None:
        return
    _bound_root = None
    _fire_cache_invalidate()


def active_root() -> Path | None:
    """Return the active binding root, or ``None`` when unbound (R1.5)."""
    return _bound_root


@contextlib.contextmanager
def bound_root(root: str | os.PathLike) -> Iterator[Path]:
    """Context manager that binds ``root`` on entry and releases on exit (R1.4).

    Restores any *previously active* binding on exit (not just clearing to
    None), so nested ``bound_root`` blocks work correctly. Releases even
    if the body raises.
    """
    global _bound_root
    prior = _bound_root
    if prior is not None:
        # Clear the prior binding so bind_root doesn't raise; we restore it
        # on exit.
        _bound_root = None
        _fire_cache_invalidate()
    bound = Path(root).resolve()
    _bound_root = bound
    _fire_cache_invalidate()
    try:
        yield bound
    finally:
        _bound_root = prior
        _fire_cache_invalidate()


# Config layers, loaded bottom-up and merged (like git config).
# Global (user-level) is loaded first, then local (project-level) overrides.
# These are the UNBOUND defaults; when a binding is active, _bound_global_paths
# and _bound_local_paths resolve them under the bound root instead.
def _home_config_paths(home: Path) -> list[Path]:
    return [
        home / ".config" / "kindex" / "kin.yaml",  # XDG-ish
        home / ".config" / "conv" / "conv.yaml",   # legacy
    ]


# None derives the global paths from HOME at each call; a list pins them.
_GLOBAL_PATHS: list[Path] | None = None
_LOCAL_PATHS = [
    Path(".kin") / "config",                           # cwd (repo-local, .kin/ directory)
    Path("kin.yaml"),                                  # cwd (explicit)
    Path("conv.yaml"),                                 # legacy
]
# Flat list for backward compat (used by config set to find first existing)
_SEARCH_PATHS = _LOCAL_PATHS + _home_config_paths(Path.home())


def _effective_global_paths() -> list[Path]:
    """Global config paths, under the bound root when bound."""
    if _bound_root is not None:
        return _home_config_paths(_bound_root)
    if _GLOBAL_PATHS is not None:
        return list(_GLOBAL_PATHS)
    return _home_config_paths(Path.home())


def _effective_local_paths() -> list[Path]:
    """Local config paths, under the bound root when bound."""
    if _bound_root is not None:
        return [
            _bound_root / ".kin" / "config",
            _bound_root / "kin.yaml",
            _bound_root / "conv.yaml",
        ]
    return list(_LOCAL_PATHS)


def _effective_search_paths() -> list[Path]:
    """Flat search list (backward compat), bound-aware."""
    return _effective_local_paths() + _effective_global_paths()


def _effective_home() -> Path:
    """HOME for resolution, under the bound root when bound (R1.5)."""
    if _bound_root is not None:
        return _bound_root
    return Path.home()


def _resolve_path(path: str | Path) -> Path:
    """Expand ~ and resolve, using the bound root as HOME when bound (R1.5).

    When a binding is active, ALL paths resolve beneath the bound root:
    - ``~`` expands to the bound root instead of the real HOME
    - absolute paths already under the root are returned as-is
    - absolute paths OUTSIDE the root are anchored under the root
      (e.g. ``/tmp/foo`` becomes ``<root>/tmp/foo``)
    - relative traversals (``../escaped``) are collapsed so they cannot
      escape above the root
    This ensures no config resolution can escape the binding (R1.5).
    When unbound, behavior is byte-identical to ``Path(path).expanduser().resolve()``.
    """
    s = str(path)
    if s.startswith("~"):
        resolved = (_effective_home() / s[1:].lstrip("/")).resolve()
    else:
        resolved = Path(s).expanduser().resolve()
    if _bound_root is not None:
        root = _bound_root
        try:
            resolved.relative_to(root)
        except ValueError:
            # Path is outside the bound root. Anchor it under the root,
            # stripping parent traversals and leading separators so the
            # result cannot escape above the root (R1.5). Use the
            # expanded path (with ~ resolved) for the parts, not the
            # raw string, so ~ doesn't become a literal component.
            anchored_source = str(resolved) if s.startswith("~") else s
            parts = []
            for part in anchored_source.replace("\\", "/").split("/"):
                if part in ("", ".", ".."):
                    continue
                parts.append(part)
            anchored = root.joinpath(*parts) if parts else root
            resolved = anchored.resolve()
            # Final containment invariant: if the resolved path is
            # somehow still outside the root, clamp to the root itself.
            try:
                resolved.relative_to(root)
            except ValueError:
                resolved = root
    return resolved


def _contained_resolve(path: str | Path) -> Path | None:
    """Resolve a path and check containment AFTER resolution (R1.5).

    Symlinks defeat pre-resolution containment because .resolve() follows
    them outside the root. This helper resolves the path, then checks:
    if a binding is active and the resolved path is outside the root,
    return None (unusable candidate). When unbound, return the resolved
    path unchanged.
    """
    resolved = Path(str(path)).expanduser().resolve()
    if _bound_root is not None:
        try:
            resolved.relative_to(_bound_root)
        except ValueError:
            return None  # Symlink escaped the root — unusable
    return resolved


def _global_write_path() -> Path | None:
    """The global kin.yaml a write goes to: the first contained candidate that
    exists, else the first candidate, made ready to write.

    Under a binding no returned path is outside the root (R1.5): an escaping
    symlink or an unusable parent falls back to ``<root>/kin.yaml``, never the
    real HOME, and None means that fallback escapes too.
    """
    for candidate in _effective_global_paths():
        candidate = _contained_resolve(candidate)
        if candidate is not None and candidate.is_file():
            return candidate
    if _bound_root is not None:
        fallback = _contained_resolve(_bound_root / "kin.yaml")
    else:
        fallback = Path.home() / "kin.yaml"
    path = _contained_resolve(_effective_global_paths()[0]) or fallback
    if path is None:
        return None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        # Dangling symlink or a file where a directory should be.
        path = fallback
    return path


class ProfileEntry(BaseModel):
    """A named graph profile: its own data_dir plus the directory roots
    whose sessions/work route to it."""
    data_dir: str
    roots: list[str] = Field(default_factory=list)

    @field_validator("data_dir", "roots")
    @classmethod
    def _not_blank(cls, value: str | list[str]) -> str | list[str]:
        # A blank path would be the config file's folder, or the current one.
        if not all(path.strip() for path in ([value] if isinstance(value, str) else value)):
            raise ValueError("a path is blank")
        return value


class CollabConfig(BaseModel):
    """Multi-agent collaboration surfaces (conversations, locks, injection)."""
    enabled: bool = True
    display: str = "full"            # full | minimal | quiet
    prompt_cooldown_minutes: int = 10


class AgentOverrideConfig(BaseModel):
    """Behavior overrides scoped to one client family or one client instance."""
    attention: dict[str, Any] = Field(default_factory=dict)
    sim: dict[str, Any] = Field(default_factory=dict)
    collab: dict[str, Any] = Field(default_factory=dict)
    hooks: dict[str, Any] = Field(default_factory=dict)


    @field_validator("sim")
    @classmethod
    def validate_sim_override(cls, value):
        # Validate partial overlays using the same schema as root settings.
        validated = SimConfig(**value)
        return {key: getattr(validated, key, item) for key, item in value.items()}


class AgentInstanceConfig(AgentOverrideConfig):
    """Instance-scoped overrides, optionally tied to a specific client."""
    client: str = ""


class AgentsConfig(BaseModel):
    """Client/instance-specific Kindex behavior overlays.

    Root config remains the global/project default. These overlays only tune
    agent-facing behavior such as injection cadence, display, and hook budgets.
    """
    clients: dict[str, AgentOverrideConfig] = Field(default_factory=dict)
    instances: dict[str, AgentInstanceConfig] = Field(default_factory=dict)


class EmbeddingConfig(BaseModel):
    provider: str = "voyage"     # "voyage", "openai", "gemini", "local"
    model: str = ""              # empty = provider default
    api_key_env: str = ""        # empty = provider default env var
    dimensions: int = 0          # 0 = provider default
    strategy: str = ""           # empty/auto, single, or contextual
    chunk_chars: int = 6000      # local chunk target for contextual strategies
    chunk_overlap_chars: int = 600
    max_group_chunks: int = 20   # chunks sent together for contextual embedding
    reindex_max_jobs: int = 200  # cron drain cap for queued embedding work
    reindex_max_queue: int = 100000
    drain_time_budget: int = 120  # wall-clock seconds cap per cron embedding drain


class GroundingConfig(BaseModel):
    """Policy for the retrieval-confidence gate.

    This holds POLICY ONLY — never the floor itself. The floor is a derived
    fact about an external system (the embedding provider's similarity
    distribution over this corpus), so it lives as an immutable, versioned
    calibration record keyed by ``provider:model``, not as a config value a
    stale edit can quietly falsify. `kin embed calibrate` writes the record;
    retrieval reads the newest one for the active model.

    A borrowed constant is a guess wearing a number's clothes — and so is a
    computed constant with no record of the corpus it was computed against.
    """

    enabled: bool = True
    # Shadow mode is the default ON PURPOSE. Enforcing turns "irrelevant
    # results contaminate context" — annoying, visible, self-correcting — into
    # "empty context, agent proceeds without knowledge that was actually
    # there". Silent false negatives are strictly worse than loud false
    # positives for a tool whose value is that you can trust it. So the verdict
    # is computed and reported first, and only enforced once a real query log
    # shows what it would have dropped.
    enforce: bool = False
    # Percentile of the null-query similarity distribution the floor sits at.
    floor_percentile: float = 95.0
    # Verdict boundary: results clearing the floor but bunched near it are
    # `weak`, not `grounded`. Expressed as a multiplier on the floor.
    weak_margin: float = 1.15
    # Refuse to trust a calibration taken against a materially different
    # corpus. Coverage drifting past this fraction re-opens the question.
    recalibrate_coverage_delta: float = 0.25


class LLMConfig(BaseModel):
    enabled: bool = False
    provider: str = "anthropic"
    model: str = "claude-haiku-4-5-20251001"
    api_key_env: str = "ANTHROPIC_API_KEY"
    cache_control: bool = True
    codebook_min_weight: float = 0.5
    tier2_max_tokens: int = 4000
    timeout: float = Field(6.0, gt=0, le=3600, allow_inf_nan=False)


class AskConfig(BaseModel):
    """`kin ask`: how a question is searched for and answered (see answer.py).
    These settings decide LLM spend, so only user config may set them (see
    _PROJECT_LAYER_UNTRUSTED_KEYS), and each is bounded.

    The defaults are for agents asking about their own graph. `preset:
    benchmark` restores the configuration the published LoCoMo, LongMemEval-S
    and BEAM scores were measured with (ask_presets.BENCHMARK_ASK); any option
    set explicitly still wins over the preset."""
    preset: Literal["agent", "benchmark"] = "agent"  # the defaults: for agents, or as benchmarked
    plan: bool = False               # an LLM planner writes the searches (one more call); else the wording decides
    top_k: int = Field(default=60, ge=1, le=200)               # nodes retrieved per search
    context_tokens: int = Field(default=5000, ge=1000, le=400000)  # evidence budget for a single-answer question
    wide_context_tokens: int = Field(default=8000, ge=1000, le=400000)  # counts, lists, orderings, summaries, advice
    excerpt: bool = True             # show only the messages of an excerpt that bear on the question
    profiles: bool = True            # show the profiles of the people a question is about (`kin digest` writes them)
    rules: Literal["intent", "all"] = "intent"  # answering rules: those for the kind of question, or all
    samples: int = Field(default=1, ge=1, le=9)  # independent answers; with more than one, an adjudication pass picks
    readings: bool = False           # answer each plausible reading when the answer depends on it
    effort: Literal["none", "minimal", "low", "medium", "high", "xhigh"] = "medium"  # reasoning effort, for providers that take one
    plan_effort: Literal["none", "minimal", "low", "medium", "high", "xhigh"] = "low"
    hard_effort: Literal["", "none", "medium", "high", "xhigh"] = ""  # effort for counts, dates, orderings, updates, summaries ("" = effort)
    denials: bool = True             # "have I ever ...": also search for the user saying they never did it
    timeline: bool = True            # an ordering question reads conversation summaries first, as a summary does
    reread: bool = False             # a draft that says the evidence lacks the answer is redrafted from whole excerpts
    reread_tokens: int = Field(default=12000, ge=1000, le=400000)  # evidence budget of that second reading
    vote: bool = False               # with several samples, keep the answer most agree on instead of adjudicating
    all_facts_tokens: int = Field(default=0, ge=0, le=100000)  # show every fact when they fit in this many tokens (0: off)
    interleave: bool = False         # a count reads two facts, then one original source, instead of every fact first
    dialogue_focus: bool = False    # prefer the matching exchange and keep named speakers distinct
    episode_scope: bool = False     # resolve the episode before selecting values or date endpoints
    timeline_facets: bool = True   # order distinct requests, decisions and solutions rather than status snapshots
    history_coverage: bool = False  # give retrieved sessions a first turn before repeating one session
    recall_only: bool = False       # missing recalled details stop at the missing field, without suggested substitutes
    inference_candidates: bool = False  # answer inference questions with concrete, qualified candidates
    date_anchors: bool = True      # preserve ambiguous week phrases; handle compound day expressions first
    directive_check: bool = False  # check required response fields without inventing missing metrics
    count_scope: bool = False       # counting rules: exchanges, kept possessions, own totals; "just done" dates
    count_readings: bool = False    # a count with uncertain items gives the certain count and the count with them
    predicate_counts: bool = False  # count the requested action and unit; match repeated event identities
    quantity_readings: bool = False  # compute supported numeric alternatives when scope or dates are ambiguous
    window_readings: bool = False   # distinguish rolling and calendar readings of an unspecified last month
    relative_focus: bool = False    # select a relative recall's mention/event anchor before similar episodes
    event_reference: bool = False   # "ago when X" ends at X, rather than at today's date
    subject_scope: bool = False     # require matching entities and user-attributed operands for recalled facts
    approximate_state: bool = False  # a later approximate current value can update an earlier exact value
    exchange_context: bool = True  # keep a short user turn preceding a matched assistant passage
    window_search: bool = True     # a question pointing at a span of time also searches deep inside that span
    window_tokens: int = Field(default=10000, ge=1000, le=400000)  # evidence budget for one recalled episode in such a span
    fact_tiers: int = Field(default=40, ge=0, le=1000)  # a count's N best-matching facts listed ahead of the rest (0: one list)
    user_turns: bool = False        # a chat excerpt keeps the user's own messages whole; only replies are cut
    timeline_facts: bool = False    # an ordering reads dated facts right after the summaries, before conversation text
    list_position: bool = True     # a question after the Nth item of a list reads conversation text whole, not excerpted
    # A memory of conversations between named people (not a user and an assistant)
    # reads more inference into casual talk: its own effort and the planner.
    dialogue_effort: Literal["", "medium", "high", "xhigh"] = ""  # effort for every answer there ("" = effort/hard_effort)
    dialogue_plan: bool = False     # the planner there only
    dialogue_archive: bool = False  # read all live named-dialogue originals when the whole archive fits
    dialogue_sessions: bool = False  # index existing digests, then reserve space for intact source sessions
    dialogue_relation_plan: bool = False  # plan separate entity/attribute and surrounding-episode searches there
    dialogue_context_tokens: int = Field(default=0, ge=0, le=400000)  # single-answer evidence budget there (0: context_tokens)
    large_effort: Literal["", "medium", "high", "xhigh"] = ""  # effort for every answer when the memory has over 1,000 nodes
    fixed_clock: bool = False       # without --as-of, search recency is measured from the memory's latest conversation, not the wall clock (--as-of always sets it)
    count_inventory: bool = False   # one quoted inventory; count distinct accepted rows locally (samples=1, no verify)
    plan_route: bool = False        # when plan is on, plan single dialogue recalls and inference/advice, not enumeration
    effort_route: bool = False      # effort for dialogue/large graphs; hard_effort (or high) for compact personal logs
    recall_relation: bool = False   # in named dialogues, answer the requested relation/category before related history
    archive_clock: bool = False     # absent as_of, a named dialogue uses the latest live imported source date
    component_updates: bool = False  # recurring schedules and since-start counts reconcile updates within their scope
    remainder_quantities: bool = False  # gaps and tenure differences read both operands, then subtract
    recall_candidates: bool = False  # relative mention recalls retain plausible alternatives when the episode is ambiguous
    archival_time: bool = False     # unanchored named-dialogue durations and relative recalls use archive/report clocks
    disposition_inference: bool = False  # third-person traits, choices and prior feelings use relevant supporting clues
    large_landmarks: bool = False    # compact summary coverage in large user-assistant memories
    large_recall_exchange: bool = False  # intact source chunks for explicitly recalled fields and advice
    large_value_updates: bool = False  # reconcile scalar reports, updates, goals and implementation evidence
    large_response_contract: bool = False  # apply recorded response fields and advice preferences
    large_claim_witnesses: bool = False  # literal occurrence and denial witnesses in large chats
    large_span_witnesses: bool = False  # independent endpoint retrieval in large chats
    large_summary_coverage: bool = False  # preserve distinct summary content at the landmark cap
    large_detail_binding: bool = False  # recalled particulars require the same entity, episode and field
    large_claim_scan: bool = False  # seed existing denial witnesses from live original user turns
    large_summary_methods: bool = False  # retain a relevant assistant explanation at the same summary cap
    large_evidence_pack: bool = False  # bounded originals and existing summaries from the whole large chat
    large_topic_sequence: bool = False  # source-turn order and distinct developments in large chats
    large_gap_retry: bool = False  # reserve input for one targeted reading of a declined or hedged recall
    large_day_arithmetic: bool = False  # elapsed days from explicit endpoints in a large-chat draft
    large_order_append: bool = False  # additional ordered user turns in unused first-call input space
    large_recall_append: bool = False  # additional original advice exchanges in unused input space
    large_members_append: bool = False  # additional user witnesses for distinct-member counts
    ordering_witnesses: bool = True  # bounded assistant-chat orderings retain original occurrence reports
    dialogue_fields: bool = True    # named-dialogue relations retain the matching question/reply and artifact
    episode_endpoints: bool = True  # bounded from/to spans and named-dialogue milestones use source endpoints
    witness_coverage: bool = True   # diverse original reports for bounded factual recall and orderings
    count_witnesses: bool = True    # bounded subject counts read literal reports before digest arithmetic
    coarse_ordering: bool = True    # order recent occurrence reports without requiring exact event dates
    episode_links: bool = False      # bounded named-dialogue spans retain linked milestones and returns
    witness_named: bool = False      # the round-10 witness, count and episode options also apply to named dialogue
    count_membership: bool = False   # with count_witnesses: coordinated clauses, service pickups and two-action counts
    count_example_membership: bool = True  # route existing membership guidance to matching inline user examples
    large_supplement_reserve: int = Field(default=0, ge=0, le=6000)  # evidence tokens kept free for the large-memory supplements
    large_evidence_pack_intents: str = ""  # comma-separated intents the evidence pack applies to ("" = all)
    xhigh_intents: str = ""          # comma-separated intents answered at reasoning effort xhigh ("" = none)
    ordering_occurrences: bool = True  # attendance orderings retain literal completed reports and entity types
    large_order_ledger: bool = False  # one cited development list, sorted by imported conversation parts
    large_span_ledger: bool = False   # one cited endpoint table, with event/planned/report date roles
    dialogue_field_values: bool = False  # bind recalled fields before selecting and phrasing values
    dialogue_episode_bindings: bool = True  # connect event dates and places within a supported episode
    dialogue_instance_identity: bool = True  # enumerate occurrences independently of their shared location
    surface_first: bool = False      # surface the earliest matching statement instead of the latest
    surface_first_asked: bool = False  # ... only when the question asks about a first or initial mention
    evidence_only: bool = False      # return the assembled evidence without an answer call (the caller answers)
    position_order: bool = False     # a day's excerpts in their order in the conversation, not by rank
    rank_order: bool = False         # evidence in ranked order (most relevant first) rather than by date
    position_labels: bool = False    # label each excerpt with its session and place in it, not only its date
    fact_sources: bool = False       # show a fact with the message it came from (where recorded)
    max_input_tokens: int = Field(default=20000, ge=0, le=400000)  # cap on estimated input over all calls for one answer (0: none)
    details: bool = False            # a question asking for particulars is answered only from particulars stated
    verify: bool = False             # one cited draft, then a check against original source chunks
    verify_input_tokens: int = Field(default=20000, ge=4000, le=400000)  # total estimated input over all calls
    verify_draft_tokens: int = Field(default=6000, ge=1000, le=400000)  # first reading's evidence budget
    verify_source_tokens: int = Field(default=11000, ge=1000, le=400000)  # source reading, within the total limit
    max_output_tokens: int = Field(default=4000, ge=256, le=128000)  # includes a reasoning model's reasoning (gpt-6-luna at medium used at most ~1k on 10k-token asks)
    timeout_seconds: float = Field(default=120.0, gt=0, le=3600)
    seed: int = Field(default=0, ge=0, le=1000)  # numbers the samples drawn, so a rerun can draw fresh ones
    premise_corrections: bool = True  # a question that gets a detail wrong is told what the record says
    digest_directives: bool = False  # standing directives include ones `kin digest` read from imported chats (unconfirmed)

    @model_validator(mode="after")
    def _apply_preset(self):
        """`preset: benchmark` fills every option the user left unset with its
        benchmarked value; options set explicitly are kept."""
        if self.preset == "benchmark":
            from .ask_presets import BENCHMARK_ASK
            for name, value in BENCHMARK_ASK.items():
                if name not in self.model_fields_set:
                    setattr(self, name, value)
        return self


class ConversationsConfig(BaseModel):
    """Conversation digests (conversations.py). User config only."""
    facts: bool = True               # also record each conversation's facts as dated nodes (keeps `kin ask` small)
    claims: bool = False             # record turn-level claims, each tied to its message, instead of those facts
    profiles: bool = False           # also write per-person profiles from the facts (one more call per changed person)


class BudgetConfig(BaseModel):
    daily: float = 0.50
    weekly: float = 2.00
    monthly: float = 5.00


class CaptureConfig(BaseModel):
    """Quarantined automatic-capture retention settings."""

    candidate_ttl_days: int = Field(default=7, gt=0)


class AttentionConfig(BaseModel):
    enabled: bool = False
    tick_interval: int = 3
    max_candidates: int = 6
    min_confidence: float = 0.65
    display: str = "minimal"     # how reminders render: full | minimal | quiet
                                 # full = header+Source+Reason+budget; minimal = bare
                                 # lines; quiet = feed the model, suppress the user block
    max_context_chars: int = 1800
    max_candidate_chars: int = 500
    max_output_tokens: int = 300
    cooldown_seconds: int = 1800
    max_check_cost: float = 0.01
    max_conversation_cost: float = 0.25
    # Tool calls that are Kindex's own noise or pure inspection — attention never
    # fires on these. Names support fnmatch globs (e.g. "mcp__kindex__*"). Edits,
    # writes, web calls and everything else are real actions and DO fire, so that
    # "when you do X, always Y" reminders can trigger on arbitrary work.
    skip_tools: list[str] = Field(default_factory=lambda: [
        "Read", "Grep", "Glob", "LS", "NotebookRead", "TodoWrite",
        "view_file", "list_dir", "find_by_name", "grep_search", "read_url_content",
        "mcp__kindex__*",
        "read_file", "grep", "todo_write", "search_tool", "kindex__*",
    ])
    # For Bash, attention skips ONLY commands that are purely read-only
    # inspection. Anything else (curl, deploys, edits, arbitrary actions) fires —
    # an allowlist would silently drop reminders for commands we didn't predict.
    readonly_bash_commands: list[str] = Field(default_factory=lambda: [
        "ls", "cat", "head", "tail", "less", "more", "bat", "tac",
        "grep", "egrep", "fgrep", "rg", "ag", "ack", "find", "fd",
        "pwd", "echo", "printf", "which", "type", "whoami", "id",
        "env", "printenv", "wc", "sort", "uniq", "cut", "column", "tr",
        "awk", "stat", "file", "tree", "du", "df", "ps", "date", "cal",
        "uname", "hostname", "cd", "true", "false", "test", "diff",
        "jq", "yq", "xxd", "od", "basename", "dirname", "realpath",
    ])
    # `git` and `kin` are read-only only for these subcommands; any other
    # subcommand (push, commit, index, export, …) is an action and fires.
    # A listed `git` subcommand is read-only only in its inspecting form:
    # `git stash` saves the working tree and `git tag v1` creates a tag, so
    # for those the arguments decide (attention._git_is_readonly_form).
    readonly_git_subcommands: list[str] = Field(default_factory=lambda: [
        "status", "log", "diff", "show", "branch", "rev-parse", "describe",
        "blame", "ls-files", "shortlog", "reflog", "whatchanged", "remote",
        "config", "stash", "tag",
    ])
    readonly_kin_subcommands: list[str] = Field(default_factory=lambda: [
        "search", "show", "status", "list", "context", "ask", "graph-stats",
        "changelog", "list-nodes", "prime", "policy",
        "coord read", "coord list", "profile list", "profile which", "whoami",
    ])
    # Stigmergic injection pheromone (deposited when a node is injected,
    # reinforced when the agent actually used the injection, decayed over time).
    pheromone_enabled: bool = True       # accumulate trails (ranking use is gated by ranking.pheromone_weight)
    pheromone_deposit: float = 1.0       # laid per injection
    pheromone_reinforce: float = 3.0     # confirmed use of an injection (used ≈ 4× bare)
    pheromone_correction: float = 4.0    # HEAVIEST: a user correction grounds the signal (real ground truth)
    pheromone_counterfactual: float = 1.5  # would-have-helped / agent "I should have…" admission — a signal, not too heavy
    pheromone_half_life_days: float = 14.0   # aggressive: ignored trails die in weeks
    pheromone_min_deposits: int = 5      # conditioned trail must clear this before it overrides the global trail
    # Auto-ramp: lift pheromone into ranking automatically once trails are warm,
    # so users never flip a bit. Measured on GRADED, decayed signal (not bare
    # deposits) so it ramps down when the work moves on. Writes a learned weight
    # to meta; ranking.pheromone_weight (if >0) is a manual override that wins.
    # Learned PAIR co-activation (W4). Deposited only when session grading
    # CONFIRMS the injected nodes were used — co-retrieval is not usefulness.
    # Bounded update w <- w + eta*(1-w), so a pair saturates instead of
    # running away. Kept in its own table and its own ensemble channel; it is
    # never folded into edges.weight, which is asserted topology.
    coactivation_enabled: bool = True
    coactivation_eta: float = 0.15
    coactivation_half_life_days: float = 14.0
    coactivation_min_events: int = 3
    coactivation_max_pairs: int = 45   # cap pairs per session: 10 nodes choose 2
    coactivation_autoramp_enabled: bool = True
    coactivation_target_weight: float = 0.08
    coactivation_min_warm_pairs: int = 12
    coactivation_min_signal: float = 6.0
    coactivation_full_signal: float = 30.0
    pheromone_autoramp_enabled: bool = True
    pheromone_target_weight: float = 0.12    # mature target weight in the ensemble
    pheromone_min_nodes: int = 8             # distinct warm graded nodes before any ramp
    pheromone_min_signal: float = 12.0       # warm graded strength before any ramp
    pheromone_full_signal: float = 60.0      # warm graded strength at which weight hits target
    # Session-end reinforcement (LLM-grades-the-trace) budget + behavior.
    reinforce_enabled: bool = True
    reinforce_max_cost: float = 0.05     # cap per session-end grading call
    reinforce_min_confidence: float = 0.55  # grader confidence floor to act on a finding
    reinforce_counterfactual_top_k: int = 3  # graph matches considered per missed-opportunity query
    reinforce_gap_as_question: bool = True   # log a knowledge-gap when a real need matches no node


class AdvocateConfig(BaseModel):
    """Opt-in deep escalation to the Advocate CLI (multi-persona adversarial review,
    including the Helland architectural seat).

    OFF by default — the light path is a recommendation folded into Sim's note.
    When enabled, a high-stakes escalation runs Advocate on the flagged window,
    then VERIFIES the findings against the window (dropping hallucinations, per the
    2026-06-09 head-to-head experiment's hard requirement for autonomous multi-call
    surfacing) and folds only the survivors into the injected note. Hard-capped and
    cooldown-gated so the heavy path can never run away.
    """
    enabled: bool = False
    # Shell command that runs Advocate: the review brief arrives on stdin and the
    # Advocate JSON is expected on stdout. The real Advocate CLI writes JSON to
    # a FILE (-o), not stdout, so the verified wrapper (persona ids checked against
    # advocate v0.1.5 — the Helland seat is `helland`) is:
    #   sh -c 'f=$(mktemp); advocate review --stdin --no-color \
    #            -p helland -p sage -p adversarial -o "$f" >/dev/null 2>&1; \
    #            cat "$f"; rm -f "$f"'
    # The parser reads the nested persona_reports[].findings[] of that JSON.
    command: str = ""
    max_cost: float = 2.0          # admission reservation per external escalation;
                                  # not a measurement/cap of its provider invoice
    cooldown_ticks: int = 30       # minimum ticks between escalations per conversation
    max_findings: int = 5          # cap on surfaced (verified) survivor findings
    timeout: int = 300             # subprocess timeout for the Advocate run


class AdaptiveSimConfig(BaseModel):
    """Finite store-local scheduling controls; cadence remains opt-in."""
    enabled: bool = False
    min_interval_seconds: int = Field(default=60, ge=1, le=86400, strict=True)
    base_interval_seconds: int = Field(default=300, ge=1, le=86400, strict=True)
    max_interval_seconds: int = Field(default=3600, ge=1, le=86400, strict=True)
    quiet_hysteresis: int = Field(default=2, ge=1, le=1000, strict=True)
    jitter_fraction: float = Field(default=0.1, ge=0, le=0.5, allow_inf_nan=False)
    failure_threshold: int = Field(default=3, ge=1, le=1000, strict=True)
    circuit_cooldown_seconds: int = Field(default=300, ge=1, le=86400, strict=True)
    advice_ttl_seconds: int = Field(default=900, ge=1, le=86400, strict=True)
    max_override_seconds: int = Field(default=86400, ge=1, le=86400, strict=True)
    max_receipts: int = Field(default=200, ge=1, le=10000, strict=True)

    @model_validator(mode="after")
    def interval_order(self):
        if not self.min_interval_seconds <= self.base_interval_seconds <= self.max_interval_seconds:
            raise ValueError("adaptive intervals must satisfy min <= base <= max")
        return self


class SimConfig(BaseModel):
    """Optional async Sim (Jeremy-simulacrum) supervisory check-in.

    Sim periodically reviews a conversation WINDOW as a supervisor and, if its
    feedback self-rates at/above `threshold`, the feedback is injected into the
    conversation via the same channel as attention reminders. Opt-in and
    disable-able; the human + threshold is the whole feedback loop (no training).

    Runs OFF the agent's critical path: the prompt-tick only enqueues a window
    snapshot (cheap, SQLite-only); the LLM/Sim spend happens in the daemon drain;
    the next tick picks up any pending injection (cheap) and surfaces it if still
    fresh. Mirrors reinforce.py's queue/drain pattern.

    Graduated effort (the tool calibrates spend to what's actually at stake by
    reading the window): Tier 0 banter is skipped at enqueue by a cheap triage;
    Tier 1 ordinary code/task work gets the grounded single-persona review across
    the direction/alignment/trajectory/architecture lenses; Tier 2 high-impact
    moves (money, a large workflow, an irreversible or architecture-locking
    decision) self-assess `stakes` and may recommend — or, if `advocate.enabled`,
    run — a deeper Advocate/Helland review.
    """
    adaptive: AdaptiveSimConfig = Field(default_factory=AdaptiveSimConfig)
    backend: Literal["api", "antigravity", "codex", "claude", "ollama"] = "api"
    agent_model: str = ""
    agent_effort: Literal["low", "medium", "high"] = "low"
    ollama_url: str = "http://127.0.0.1:11434"
    ollama_model: str = ""
    max_conversation_reviews: int = Field(default=100, ge=1, strict=True)
    max_daily_reviews: int = Field(default=500, ge=1, strict=True)
    agent_timeout: int = Field(default=90, ge=1, le=3600, strict=True)
    budget_warning_fraction: float = Field(default=0.8, gt=0, lt=1, allow_inf_nan=False)
    enabled: bool = False
    tick_interval: int = 6          # enqueue a review roughly every ~6 ticks
    threshold: float = 0.7          # self-rating at/above this injects (0.0-1.0)
    window_chars: int = 12000       # conversation-window size handed to Sim
    grounding_chars: int = 1500     # budget for injected kindex knowledge (concepts +
                                    # constraints/watches) so Sim reviews grounded, not
                                    # blind; 0 disables grounding
    max_review_cost: float = 0.05   # metered LLM admission cap; external commands
                                    # reserve this allowance without invoice metering
    max_conversation_cost: float = 0.50  # conversation ledger cap (including reservations)
    max_output_tokens: int = 400
    max_queue: int = 20             # pending reviews retained (dedup by conversation)
    max_stale_ticks: int = 4        # drop a pending injection older than this many ticks
    min_overlap: float = 0.18       # token-overlap floor between reviewed tail and current tail
    deposit_pheromone: bool = True  # lay an injection trail like attention does
    # Supervisor model. Empty = fall back to llm.model (the cheap attention judge,
    # often too weak for a demanding lens). Set a stronger model for real review.
    model: str = ""
    # Self-drain: when no daemon is draining the queue, the prompt tick
    # fire-and-forgets a detached `kin sim drain` so Sim works without cron.
    drain_on_tick: bool = True
    display: str = "minimal"        # how Sim feedback renders: full | minimal | quiet
    # How to invoke Sim. Empty = use the configured LLM client with the
    # supervisor prompt (portable, testable). Set to a shell command that reads
    # the prompt on stdin and writes the response on stdout to wire in the real
    # Jeremy-simulacrum, e.g. "~/.claude/skills/simulacrum/run.py".
    command: str = ""
    # Env-var NAMES (never values), in preference order, that may hold the
    # Anthropic key a simulacrum `command` uses. Only presence is checked before
    # launch. Default is the vendor-standard name; set your own order in
    # ~/.config/kindex/kin.yaml, e.g. [MY_ORG_ANTHROPIC_API_KEY, ANTHROPIC_API_KEY].
    api_key_env: list[str] = Field(default_factory=lambda: ["ANTHROPIC_API_KEY"])

    @field_validator("api_key_env", mode="before")
    @classmethod
    def _split_api_key_env(cls, value):
        if isinstance(value, str):
            return [n.strip() for n in value.split(",") if n.strip()]
        return value
    command_timeout: int = 60
    # Tier 0 triage: skip enqueuing a review for confident banter/small-talk so the
    # machinery never spends on light back-and-forth. Rounds UP when unsure — only a
    # confidently-trivial window is skipped. Disable to review every gated tick.
    triage_banter: bool = True
    # Deep escalation to Advocate (with the Helland seat). Off by default.
    advocate: AdvocateConfig = Field(default_factory=AdvocateConfig)


class RecallCueConfig(BaseModel):
    """Explicit offline cue preparation and opt-in supplemental retrieval."""

    enabled: bool = False
    candidate_limit: int = Field(default=20, ge=1, le=100, strict=True)
    rank_weight: float = Field(default=0.10, gt=0, le=1, allow_inf_nan=False)


class RankingConfig(BaseModel):
    rrf_k: int = 30               # RRF smoothing parameter (lower = sharper discrimination)
    fts_weight: float = 0.40      # FTS5 BM25 signal weight
    vector_weight: float = 0.30   # Vector similarity signal weight
    graph_weight: float = 0.15    # Graph expansion signal weight
    node_weight: float = 0.10     # Stored node weight signal
    recency_weight: float = 0.05  # Recency decay signal weight
    pheromone_weight: float = 0.0  # Injection-usefulness signal — opt-in: accumulate trails, then enable once warm
    # Graph expansion. Score attenuates by hop_decay per hop so a 2-hop
    # neighbour cannot outrank a 1-hop one on edge weight alone. graph_beam is
    # mandatory, not tuning: observed max out-fanout is 849, so an uncapped
    # multi-hop walk from a hub explodes.
    hop_decay: float = 0.5
    graph_beam: int = 200
    # Learned pair co-activation — opt-in like pheromone: accumulate first,
    # rank later, and never fold into edge weight.
    coactivation_weight: float = 0.0

    @property
    def ensemble_weights(self) -> dict[str, float]:
        weights = {
            "fts": self.fts_weight,
            "vector": self.vector_weight,
            "graph": self.graph_weight,
            "node_weight": self.node_weight,
            "recency": self.recency_weight,
        }
        if self.pheromone_weight > 0:
            weights["pheromone"] = self.pheromone_weight
        if self.coactivation_weight > 0:
            weights["coactivation"] = self.coactivation_weight
        return weights


class DefaultsConfig(BaseModel):
    hops: int = 2
    min_weight: float = 0.1
    mode: str = "bfs"


class SystemChannelConfig(BaseModel):
    enabled: bool = True
    sound: str = "default"


class SlackChannelConfig(BaseModel):
    enabled: bool = False
    webhook_url: str = ""


class EmailChannelConfig(BaseModel):
    enabled: bool = False
    smtp_host: str = ""
    smtp_port: int = 587
    smtp_user: str = ""
    smtp_pass_keychain: str = ""
    from_addr: str = ""
    to_addr: str = ""


class ClaudeChannelConfig(BaseModel):
    enabled: bool = True
    headless_model: str = ""          # model for claude -p; empty = Claude default
    max_budget_usd: float = 0.50      # spending cap per headless invocation


class TelegramChannelConfig(BaseModel):
    enabled: bool = False
    bot_token: str = ""           # from @BotFather
    chat_id: str = ""             # user or group chat ID
    bot_token_keychain: str = ""  # macOS Keychain service name (alternative to plaintext)


class ChannelsConfig(BaseModel):
    system: SystemChannelConfig = Field(default_factory=SystemChannelConfig)
    slack: SlackChannelConfig = Field(default_factory=SlackChannelConfig)
    email: EmailChannelConfig = Field(default_factory=EmailChannelConfig)
    claude: ClaudeChannelConfig = Field(default_factory=ClaudeChannelConfig)
    telegram: TelegramChannelConfig = Field(default_factory=TelegramChannelConfig)


class ScheduleTier(BaseModel):
    threshold: int   # seconds until nearest reminder
    interval: int    # check interval to use


_DEFAULT_TIERS = [
    ScheduleTier(threshold=604800, interval=86400),   # > 7 days -> daily
    ScheduleTier(threshold=86400, interval=3600),     # > 1 day -> hourly
    ScheduleTier(threshold=3600, interval=600),       # > 1 hour -> 10 min
    ScheduleTier(threshold=0, interval=300),          # <= 1 hour -> 5 min
]


class ReminderConfig(BaseModel):
    enabled: bool = True
    # Inject the "use kindex" session directive at prime time (SessionStart hook).
    # On by default so kindex owns this reminder itself (rather than relying on an
    # external session-start injector). Set false per-project in .kin/config
    # [reminders] to suppress the nudge for repos that don't want it.
    remind_kindex_usage: bool = True
    check_interval: int = 300
    default_channels: list[str] = Field(default_factory=lambda: ["output"])
    output_destination: str = "/dev/null"
    output_timeout: float = Field(default=10.0, gt=0, le=60)

    @field_validator("output_destination")
    @classmethod
    def _valid_output_destination(cls, value: str) -> str:
        from .notify import validate_destination

        return validate_destination(value)

    snooze_duration: int = 900
    auto_snooze_timeout: int = 300
    # Each consecutive automatic snooze doubles the last, starting from
    # snooze_duration, up to this cap. Without it an ignored reminder
    # re-notified every 20 minutes indefinitely. Set equal to
    # snooze_duration for the old fixed cadence.
    auto_snooze_max: int = 86400
    idle_suppress_after: int = 600
    action_enabled: bool = True        # enable action execution on reminder fire
    # Never auto-execute an action overdue by more than this many seconds —
    # notify only. A freshly-due reentry wake (minutes overdue) executes
    # immediately; a backlog of stale pollers discovered by a first-ever
    # scheduler install must not detonate as a swarm of headless agents.
    # 0 disables the guard.
    max_action_overdue: int = 86400
    stop_guard_enabled: bool = False   # block Claude exit for pending actions (noisy; opt-in)
    dream_on_stop_enabled: bool = True  # run throttled knowledge consolidation when Claude exits
    dream_min_interval: int = 3600      # seconds between scheduled/hook dream runs
    dream_max_new_suggestions: int = 100  # cap suggestion writes per dream run
    dream_max_domain_link_suggestions: int = 50  # pending review cap per graph
    stop_guard_window: int = 7200      # seconds (2h) — block exit if actions due within
    channels: ChannelsConfig = Field(default_factory=ChannelsConfig)
    adaptive_scheduling: bool = True   # dynamically adjust cron interval
    min_interval: int = 300            # floor for adaptive scheduling (5 min)
    schedule_tiers: list[ScheduleTier] = Field(default_factory=lambda: list(_DEFAULT_TIERS))


class LinearPolicyConfig(BaseModel):
    enabled: bool = False
    require_issue: bool = False
    team: str = ""


class GitPolicyConfig(BaseModel):
    block_commit_without_tag: bool = False
    block_commit_without_linear: bool = False
    block_push_without_tag: bool = False
    block_push_without_linear: bool = False


class WorkPolicyConfig(BaseModel):
    require_active_tag: bool = False
    linear: LinearPolicyConfig = Field(default_factory=LinearPolicyConfig)
    git: GitPolicyConfig = Field(default_factory=GitPolicyConfig)


class CodeIngestConfig(BaseModel):
    """Project-scoped `kin ingest code` options, set in .kin/config.

    unity: opt-in Unity preset — index serialized asset files
    (.unity/.prefab/.asset/...) and attach .meta GUIDs to module nodes.
    include_extensions: generic escape hatch mapping extra extensions to
    language labels, e.g. {".shader": "Unity Shader"}.
    exclude: fnmatch globs for files to leave out, e.g. ["*.mat",
    "client/Assets/Licensed/*"]. They add to the built-in excludes rather
    than replace them, and match the file's path relative to the git
    repository root (the ingested directory when it is not in a repo), so
    a pattern means the same files whether the ingest targets the root or
    a subdirectory. '*' crosses '/'. Files a new pattern covers are
    retired on the next full ingest.
    """

    unity: bool = False
    include_extensions: dict[str, str] = Field(default_factory=dict)
    exclude: list[str] = Field(default_factory=list)

    @field_validator("exclude", mode="before")
    @classmethod
    def _one_pattern_is_a_list(cls, value: Any) -> Any:
        # A bare string is one pattern, and an empty `exclude:` (None) is no
        # patterns. Failing validation here would make the adapter fall back
        # past the whole section, unity included.
        if value is None:
            return []
        return [value] if isinstance(value, str) else value


class PrimeConfig(BaseModel):
    """What `kin prime` (the SessionStart context block) draws from the graph.

    exclude_types: node types kept out of the "Key concepts" section, e.g.
    ["session"] when auto-captured session nodes titled after the working
    directory match the detected topic and crowd out real concepts. They are
    filtered as the search admits text and recall-cue candidates (vector
    candidates are fetched before filtering), so the slots go to the next
    matches, and they are not named as neighbours of the entries shown.
    Constraints, watches, directives and recent activity are unaffected. An
    unknown type name is refused rather than silently matching nothing.
    User config only:
    a repository's .kin/config may not hide node types from the prime.
    """

    exclude_types: list[str] = Field(default_factory=list)

    @field_validator("exclude_types", mode="before")
    @classmethod
    def _one_type_is_a_list(cls, value: Any) -> Any:
        if value is None:
            return []
        return [value] if isinstance(value, str) else value

    @field_validator("exclude_types")
    @classmethod
    def _known_types(cls, value: list[str]) -> list[str]:
        from .schema import STORAGE_NODE_TYPES

        unknown = [t for t in value if t not in STORAGE_NODE_TYPES]
        if unknown:
            raise ValueError(
                f"unknown node type(s) {', '.join(map(repr, unknown))}; "
                f"expected any of: {', '.join(STORAGE_NODE_TYPES)}")
        return list(dict.fromkeys(value))


_REMOTE_CREDENTIAL_ERROR = (
    "Use an environment variable or the macOS keychain for remote credentials."
)
_REMOTE_URL_ERROR = (
    "Remote url requires HTTPS with a host or loopback HTTP, a valid port if supplied, "
    "and no credentials, query, fragment, whitespace or control characters."
)


def _valid_remote_url(value: str) -> bool:
    if re.search(r"[\s\x00-\x1f\x7f-\x9f?#]", value):
        return False
    try:
        parts = urlsplit(value)
        host = parts.hostname
        _ = parts.port  # also checks syntax and range
    except ValueError:
        return False
    if not host or "@" in parts.netloc or "\\" in parts.netloc or parts.netloc.endswith(":"):
        return False
    if "[" in parts.netloc and not re.fullmatch(r"\[[^]]+\](?::[0-9]+)?", parts.netloc):
        return False
    if parts.scheme == "https":
        return True
    if parts.scheme != "http":
        return False
    if host == "localhost":
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    return address.is_loopback if address.version == 4 else address == ipaddress.IPv6Address("::1")


class RemoteGraphConfig(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", hide_input_in_errors=True)

    url: str = Field(repr=False)
    client_id_env: str = Field(default="", repr=False)
    client_secret_env: str = Field(default="", repr=False)
    client_id_keychain: str = Field(default="", repr=False)
    client_secret_keychain: str = Field(default="", repr=False)

    @field_validator("url")
    @classmethod
    def validate_url(cls, value: str) -> str:
        if not _valid_remote_url(value):
            raise ValueError(_REMOTE_URL_ERROR)
        return value

    @field_validator("client_id_env", "client_secret_env")
    @classmethod
    def validate_env(cls, value: str) -> str:
        if value and not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value):
            raise ValueError(_REMOTE_CREDENTIAL_ERROR)
        return value


def _validate_remote(settings: dict) -> None:
    """Keep raw inputs out of outer Config errors and chained tracebacks."""
    if settings.get("remote") is None:
        return
    try:
        settings["remote"] = RemoteGraphConfig.model_validate(settings["remote"])
        return
    except ValidationError as error:
        errors = error.errors(include_input=False, include_context=False)
    if any(e["type"] in ("extra_forbidden", "invalid_key") or
           e["loc"] in (("client_id_env",), ("client_secret_env",)) for e in errors):
        raise ValueError(_REMOTE_CREDENTIAL_ERROR)
    if any(e["loc"] == ("url",) for e in errors):
        raise ValueError(_REMOTE_URL_ERROR)
    raise ValueError("Remote settings must be a mapping with text fields.")


class Config(BaseModel):
    remote: RemoteGraphConfig | None = None
    _local_graph_chosen: bool = PrivateAttr(default=False)
    _project_path: Path | None = PrivateAttr(default=None)
    # Original selected workspace spelling for indexing policy. Physical root
    # resolution must not erase a marked/worktree ancestor of a symlink alias.
    _project_input_path: Path | None = PrivateAttr(default=None)
    # Per-pass session routing predicate (set by daemon.cron_run_all and
    # cli.cmd_cron); callable(jsonl_path) -> bool. Never loaded from yaml.
    # When None, ingest builds one from profiles/active_profile (see
    # routing.effective_session_filter).
    _session_filter: Any = PrivateAttr(default=None)
    # False when an explicit --data-dir overrides a profile-resolved
    # data_dir: the store must NOT stamp an unstamped database with the
    # active profile (it still hard-refuses an existing mismatched stamp).
    _stamp_on_open: bool = PrivateAttr(default=True)
    # The pre-activation data_dir, recorded by _activate_profile so the
    # cron legacy-remainder pass can find the legacy graph even when this
    # invocation resolved to a profile.
    _legacy_data_dir: str | None = PrivateAttr(default=None)
    # User-level graph before a repository-local store takes precedence.
    _global_data_dir: str | None = PrivateAttr(default=None)
    # User-owned settings before the repository layer changes policy or
    # retrieval defaults. Secondary MCP stores must use this trust boundary.
    _global_config_data: dict = PrivateAttr(default_factory=dict)
    # Keys a repository's .kin/config set that only the user's own config may
    # set; they were ignored (see _PROJECT_LAYER_UNTRUSTED_KEYS).
    _ignored_project_keys: list[str] = PrivateAttr(default_factory=list)

    data_dir: str = "~/.kindex"
    user: str = ""  # current user identity (auto-detected if empty)
    # Directories `kin ingest projects` scans. Empty by default: set your own
    # roots in ~/.config/kindex/kin.yaml (see kin.sample.yaml).
    project_dirs: list[str] = Field(default_factory=list)
    claude_dir: str = "~/.claude"
    codex_dir: str = "~/.codex"
    gemini_dir: str = "~/.gemini"
    antigravity_dir: str = "~/.gemini/config"
    antigravity_cli_dir: str = "~/.gemini/antigravity-cli"
    opencode_dir: str = "~/.config/opencode"
    cursor_dir: str = "~/.cursor"
    muse_dir: str = "~/.config/muse"
    grok_dir: str = "~/.grok"
    agents: AgentsConfig = Field(default_factory=AgentsConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    ask: AskConfig = Field(default_factory=AskConfig)
    conversations: ConversationsConfig = Field(default_factory=ConversationsConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    capture: CaptureConfig = Field(default_factory=CaptureConfig)
    attention: AttentionConfig = Field(default_factory=AttentionConfig)
    sim: SimConfig = Field(default_factory=SimConfig)
    defaults: DefaultsConfig = Field(default_factory=DefaultsConfig)
    ranking: RankingConfig = Field(default_factory=RankingConfig)
    recall_cues: RecallCueConfig = Field(default_factory=RecallCueConfig)
    grounding: GroundingConfig = Field(default_factory=GroundingConfig)
    reminders: ReminderConfig = Field(default_factory=ReminderConfig)
    work_policy: WorkPolicyConfig = Field(default_factory=WorkPolicyConfig)
    code_ingest: CodeIngestConfig = Field(default_factory=CodeIngestConfig)
    prime: PrimeConfig = Field(default_factory=PrimeConfig)
    # Mask known secret values (from env files such as ~/.profile) as $NAME
    # wherever Kindex stores or shows text. User config only; absent = off.
    secret_mask: SecretMaskConfig | None = None
    # Sequestered multi-profile storage. Profiles live in the GLOBAL kin.yaml:
    #   profiles: {work: {data_dir: ~/.kindex-work, roots: [~/Work]}}
    #   default_profile: personal
    # No profiles configured => byte-identical legacy single-graph behavior.
    profiles: dict[str, ProfileEntry] = Field(default_factory=dict)
    default_profile: str | None = None
    # The graph used when nothing else selects one is the one the user means.
    # Saving default_profile with `kin config set` records it (see launch_profile).
    default_graph_confirmed: bool = False
    # Stable agent identity for collab/locks (KIN_AGENT_ID env overrides).
    agent_id: str | None = None
    # Per-node-type edit class overrides: {node_type: editable|additive|managed}.
    edit_policy: dict[str, str] = Field(default_factory=dict)
    collab: CollabConfig = Field(default_factory=CollabConfig)
    # Runtime profile resolution result (set by load_config, not yaml input).
    active_profile: str | None = None
    profile_source: str = "legacy"   # flag | env | kin | roots | default | legacy

    @property
    def current_user(self) -> str:
        """Resolve current user identity. Config > git > OS."""
        if self.user:
            return self.user
        return _detect_user(self._project_path)

    @property
    def data_path(self) -> Path:
        return _resolve_path(self.data_dir)

    @property
    def scheduler_log_path(self) -> Path:
        """Log dir for machine-level schedulers (cron/launchd).

        The scheduled jobs span ALL profiles (kin cron, kin remind check
        --all-profiles), so their logs always live under the BASE
        (pre-profile-activation) data dir — never whichever profile
        happened to resolve from the cwd when setup-cron ran (issue #15).
        """
        base = self._legacy_data_dir or self.data_dir
        return _resolve_path(base) / "logs"

    @property
    def topics_dir(self) -> Path:
        return self.data_path / "topics"

    @property
    def skills_dir(self) -> Path:
        return self.data_path / "skills"

    @property
    def inbox_dir(self) -> Path:
        return self.data_path / "inbox"

    @property
    def ledger_path(self) -> Path:
        return self.data_path / "budget.yaml"

    @property
    def tmp_dir(self) -> Path:
        return self.data_path / ".tmp"

    @property
    def claude_path(self) -> Path:
        return _resolve_path(self.claude_dir)

    @property
    def codex_path(self) -> Path:
        return _resolve_path(self.codex_dir)

    @property
    def gemini_path(self) -> Path:
        return _resolve_path(self.gemini_dir)

    @property
    def antigravity_path(self) -> Path:
        return _resolve_path(self.antigravity_dir)

    @property
    def antigravity_cli_path(self) -> Path:
        return _resolve_path(self.antigravity_cli_dir)

    @property
    def opencode_path(self) -> Path:
        return _resolve_path(self.opencode_dir)

    @property
    def cursor_path(self) -> Path:
        return _resolve_path(self.cursor_dir)

    @property
    def muse_path(self) -> Path:
        return _resolve_path(self.muse_dir)

    @property
    def grok_path(self) -> Path:
        return _resolve_path(self.grok_dir)

    @property
    def resolved_project_dirs(self) -> list[Path]:
        return [_resolve_path(d) for d in self.project_dirs]


def _contain_data_dir(cfg: Config) -> Config:
    """Rewrite cfg.data_dir to an absolute path under the bound root when
    a binding is active (R1.1, R1.5). When unbound, data_dir is unchanged
    (R1.3 byte-identical). This ensures that any code reading data_dir
    directly — not just through data_path — stays inside the binding.
    """
    if _bound_root is None:
        return cfg
    resolved = _resolve_path(cfg.data_dir)
    cfg.data_dir = str(resolved)
    return cfg


def _detect_user(project_path: str | Path | None = None) -> str:
    """Auto-detect user identity from repo-local/global git config or OS username.

    Under an active binding, git config reads outside the root (global
    gitconfig, repo-local config above the root), so the git probes are
    skipped and the OS username is used (R1.5: no read outside the binding).
    """
    import subprocess

    # Under a binding, skip git probes — they read outside the root (R1.5).
    if _bound_root is not None:
        return os.environ.get("USER", os.environ.get("USERNAME", "unknown"))

    commands: list[list[str]] = []
    if project_path:
        repo_path = str(Path(project_path).expanduser().resolve())
        # `git config user.name` follows git's normal precedence: local, then global.
        commands.append(["git", "-C", repo_path, "config", "user.name"])
    commands.append(["git", "config", "--global", "user.name"])

    for command in commands:
        try:
            # Config probes may run inside stdio MCP servers; never let child
            # Git processes inherit the JSON-RPC stdin pipe.
            result = subprocess.run(
                command,
                capture_output=True, text=True, timeout=2,
                stdin=subprocess.DEVNULL,
            )
            if result.returncode == 0 and result.stdout.strip():
                return result.stdout.strip().lower().replace(" ", "-")
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass

    # Fall back to OS username
    return os.environ.get("USER", os.environ.get("USERNAME", "unknown"))


def _attach_project_path(cfg: Config, project_root: Path) -> Config:
    cfg._project_path = project_root
    return cfg


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base (override wins)."""
    merged = dict(base)
    for key, val in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(val, dict):
            merged[key] = _deep_merge(merged[key], val)
        else:
            merged[key] = val
    return merged


# Settings that execute, spend, redirect ingestion or claim an identity. A
# repository's .kin/config (and anything it inherits) arrives with a clone, so
# it is evidence, not authority: these keys come only from the user's own
# config, as trusted_supervisor_config already does for the hook lane.
_PROJECT_LAYER_UNTRUSTED_KEYS = frozenset({
    "sim", "llm", "embedding", "budget", "agents", "attention",
    "profiles", "default_profile", "default_graph_confirmed",
    "project_dirs", "claude_dir", "codex_dir", "gemini_dir", "antigravity_dir",
    "antigravity_cli_dir", "opencode_dir", "cursor_dir", "muse_dir", "grok_dir",
    "user", "agent_id", "remote",
    # Known-secret masking: a clone may neither switch it off nor weaken it.
    "secret_mask",
    # LLM spend: how hard `kin ask` and conversation digests work.
    "ask", "conversations",
    # What the session prime shows: a clone may not hide node types from it.
    "prime",
})
# Sections a repository may tune only partly. Reminder channels carry private
# reminder text to webhooks and mailboxes, and the rest of the section decides
# whether and when actions execute; a project may only switch off the usage
# nudge (documented as a per-project setting).
_PROJECT_LAYER_ALLOWED_SUBKEYS = {
    "reminders": frozenset({"remind_kindex_usage"}),
}


def _strip_project_authority(data: dict) -> tuple[dict, list[str]]:
    """The project layer without the keys only the user's config may set,
    and the names of the keys it tried to set."""
    ignored = sorted(k for k in data if k in _PROJECT_LAYER_UNTRUSTED_KEYS)
    kept = {k: v for k, v in data.items() if k not in _PROJECT_LAYER_UNTRUSTED_KEYS}
    for section, allowed in _PROJECT_LAYER_ALLOWED_SUBKEYS.items():
        value = kept.get(section)
        if value is None:
            continue
        if not isinstance(value, dict):
            ignored.append(section)
            kept.pop(section)
            continue
        ignored.extend(f"{section}.{k}" for k in sorted(value) if k not in allowed)
        kept[section] = {k: v for k, v in value.items() if k in allowed}
    return kept, sorted(ignored)


def _same_path(left: str | Path, right: str | Path) -> bool:
    try:
        return left == right or Path(left).expanduser().resolve() == Path(right).expanduser().resolve()
    except (OSError, RuntimeError, ValueError):
        return False


def load_config(
    config_path: str | Path | None = None,
    project_path: str | Path | None = None,
    profile: str | None = None,
    data_dir: str | Path | None = None,
    *,
    launch: bool = False,
    graph: bool = True,
) -> Config:
    """Load config with layered merging: code defaults → global → local.

    Like git config: global (~/.config/kindex/kin.yaml) is loaded first,
    then local (.kin/config / kin.yaml / conv.yaml in the current project)
    merges over it. Project resolution is explicit path, KIN_PROJECT_PATH,
    KIN_PROJECT, git worktree root, then cwd.
    An explicit config_path bypasses layering and loads only that file.

    Profile resolution (only when profiles are configured OR an explicit
    profile/env is given): explicit `profile` param > KIN_PROFILE env >
    `profile:` key from the .kin chain > longest-prefix cwd match against
    profile roots > default_profile > legacy (active_profile stays None and
    data_dir is untouched).

    A file that is there, or may be, and can't be read raises
    GraphNotChosenError (see _settings_at for a graph named in this call, and
    for ``launch``). A caller that opens no ``graph`` goes on without one that
    holds nothing.

    Loading also installs the process-wide secret mask from the result's
    ``secret_mask`` (user config only; see ``secret_mask.configure``).
    """
    try:
        cfg = _load_config(config_path, project_path, profile, data_dir, launch, graph)
    except (OSError, RuntimeError) as error:
        # Before Python 3.13, resolving a link loop raises RuntimeError.
        known = error if isinstance(error, OSError) else error.__context__
        if not isinstance(known, OSError):
            raise
        raise _config_unreadable(known.filename or "the current folder",
                                 known.strerror or type(known).__name__) from error
    selected = project_path or os.environ.get("KIN_PROJECT_PATH") or os.environ.get("KIN_PROJECT")
    # A bound configuration may not inspect paths outside its root, including
    # a discarded ambient selector. Retain only its contained authority.
    cfg._project_input_path = (_bound_root if _bound_root is not None else
                               Path(selected or Path.cwd()).expanduser().absolute())
    if config_path or data_dir or profile or os.environ.get("KIN_PROFILE"):
        cfg._local_graph_chosen = True
    activate_secret_mask(cfg.secret_mask)
    return cfg


def activate_secret_mask(settings: SecretMaskConfig | None) -> None:
    """Install (or, for None, remove) the process-wide known-secret mask."""
    configure_secret_mask(settings, resolve=_resolve_path)


def user_secret_mask() -> SecretMaskConfig | None:
    """The ``secret_mask`` section of the user's own config file, if any.

    For surfaces that load no ambient config (kindex-lite): masking only
    removes data, so it follows the user wherever Kindex writes.
    """
    for path in _effective_global_paths():
        path = _contained_resolve(path)
        if path is not None and path.is_file():
            raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            value = raw.get("secret_mask") if isinstance(raw, dict) else None
            return SecretMaskConfig(**value) if isinstance(value, dict) else None
    return None


# ── Evidence for a graph or a name that nobody named ───────────────────
# A launch picks its graph, and the name it locks under, by what it finds: config
# files, graphs, hook traces, roots, locks. Each is absent, readable or unknown,
# and only a place where nothing is counts as absent. Files and folders go
# through _look, and a place it can't tell about stops the automatic choice.


def _look(path: str | Path) -> os.stat_result | None:
    """What is at a path, or None when nothing is there. Raises OSError when that
    can't be told: a closed folder, or a link to nothing at the path or on the
    way to it, because what it points to may be on a disk that is not there."""
    path = Path(path).expanduser().absolute()
    try:
        return os.stat(path)
    except (FileNotFoundError, NotADirectoryError):
        nearest = next(place for place in (path, *path.parents) if os.path.lexists(place))
        if os.path.islink(nearest) and not os.path.exists(nearest):
            raise FileNotFoundError(errno.ENOENT, "a link to nothing", str(nearest)) from None
    return None


def _is_file(path: Path) -> bool:
    """Whether a file is there. Raises OSError when that can't be told, and when
    something else is in its place."""
    found = _look(path)
    if found is not None and not stat.S_ISREG(found.st_mode):
        raise OSError(errno.EINVAL, "not a file", str(path))
    return found is not None


def _config_at(path: Path) -> Path | None:
    """The config file that a path names, also as the .kin folder it is in, or
    None when there is none. Raises OSError when that can't be told."""
    if _bound_root is not None and _contained_resolve(path) is None:
        return None  # Symlink escaped the root — unusable
    found = _look(path)
    if found is None:
        return None
    resolved = _contained_resolve(path)
    if stat.S_ISDIR(found.st_mode) and ".kin" in (path.name, resolved.name):
        return _config_at(resolved / "config")
    return resolved if _is_file(path) else None


def _read_settings(path: Path, named: bool = False) -> dict:
    """A config file's settings. An empty file, comments alone, `---` and null
    hold none (docs/attach.md). Any other value that is not a mapping, a falsy
    one too, is not a config file, and may be what is left of one. So is a
    `profile` or `data_dir` without a name in it, unless the graph is ``named``."""
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        if data is None or isinstance(data, dict):
            settings = data or {}
            if not named and (nameless := _nameless(settings)):
                raise _config_unreadable(path, f"`{nameless[0]}` is there but names nothing")
            return settings
    except GraphNotChosenError:
        raise
    except (ValueError, OverflowError, RecursionError, yaml.YAMLError) as error:
        mark = getattr(error, "problem_mark", None)
        raise _config_unreadable(path, "not valid YAML" + (f", line {mark.line + 1}" if mark else "")) from error
    raise _config_unreadable(path, "it holds no settings", empty=not data)


def _nameless(settings: dict) -> list[str]:
    """The keys that should name a graph and don't. Only a missing one says
    nothing, and `profile:` with nothing after it, which always meant none."""
    return [key for key in ("profile", "data_dir")
            if key in settings and not (key == "profile" and settings[key] is None)
            and (not settings[key] or settings[key] is True or isinstance(settings[key], (list, dict, set))
                 or not str(settings[key]).strip())]


def _settings_at(path: Path, named: bool = False, launch: bool = False) -> tuple[Path, dict] | None:
    """The config file at a path and its settings, or None when there is none.

    One that can't be read may say which graph to use: it raises
    GraphNotChosenError. When the graph is ``named`` already, the file can't
    change it. Then a ``launch`` goes on without the file. Any other call goes on
    only without one that holds nothing (a dead link, `[]`), because commands
    also apply a project's work policy and what it keeps out of the graph.
    """
    try:
        found = _config_at(path)
        return None if found is None else (found, _read_settings(found, named))
    except OSError as error:
        refusal = _config_unreadable(error.filename or path, error.strerror or type(error).__name__,
                                     empty=error.errno in (errno.ENOENT, errno.EINVAL))
    except GraphNotChosenError as error:
        refusal = error
    if named and (launch or refusal.empty):
        return None
    raise refusal


def _config_unreadable(path: object, reason: object, empty: bool = False) -> GraphNotChosenError:
    from .project_store import _printable
    error = GraphNotChosenError(
        f"can't read {_printable(path)} ({reason}), and it may say which graph you mean: "
        "repair it, then run `kin profile which` to see the graph you get")
    error.empty = empty
    return error


def _load_config(
    config_path: str | Path | None,
    project_path: str | Path | None,
    profile: str | None,
    data_dir: str | Path | None,
    launch: bool = False,
    graph: bool = True,
) -> Config:
    project_root = resolve_project_root(project_path)

    if config_path:
        p = _resolve_path(config_path)
        if not p.exists() and _bound_root is None:
            raise ValueError(f"Kindex config file not found: {config_path}")
        if p.exists():
            data = _read_settings(p, named=not graph)
            _validate_remote(data)
            kin_profile = data.pop("profile", None)
            cfg = _resolve_profile(Config(**data), profile, kin_profile,
                                   profiles_base=p.parent)
            cfg = _contain_data_dir(cfg)
            local = project_root / ".kin" / "local"
            if not data_dir and not cfg.active_profile and cfg.data_path in (local, local / "kindex"):
                from .project_store import project_data_path
                cfg.data_dir = str(project_data_path(project_root))
            return _attach_project_path(_override_data_dir(cfg, data_dir), project_root)
        return _attach_project_path(
            _override_data_dir(_contain_data_dir(_resolve_profile(Config(), profile, None)), data_dir),
            project_root)

    # Layer 1: global config (user-level)
    merged: dict = {}
    profiles_base: Path | None = None
    for p in _effective_global_paths():
        # A named graph is no reason to pass it over: it also says what to mask
        # and the agent's name.
        if found := _settings_at(p, named=not graph):
            merged = found[1]
            profiles_base = found[0].parent
            break  # use first global found

    _validate_remote(merged)
    global_data_dir = str(merged.get("data_dir") or Config().data_dir)
    global_config_data = copy.deepcopy({k: v for k, v in merged.items() if k != "profile"})

    # Layer 2: local config (project-level) merges over global
    kin_profile = merged.pop("profile", None)
    ignored_project_keys: list[str] = []
    project_data_dir: str | None = None
    project_edit_policy = False
    named = bool(data_dir or profile or os.environ.get("KIN_PROFILE") or not graph)
    for candidate in _project_config_paths(project_root):
        if found := _kin_layer(candidate, named, launch):
            p = found[0]
            data, ignored_project_keys = _strip_project_authority(found[1])
            project_edit_policy = "edit_policy" in data
            for key in _nameless(data):  # the graph is named, so they can't change it
                data[key] = None
            if "profile" in data:
                kin_profile = data.pop("profile")
            if data.get("data_dir", "") is None:
                del data["data_dir"]
            # A relative data_dir in a project config means "inside this
            # project" — anchor it to the config's root now. Config.data_path
            # resolves against process cwd, which is wrong for any invocation
            # that isn't sitting at the project root: a scheduler/hook run
            # with --project-path would silently open <cwd>/.kindex-data, and
            # a run from a subdirectory would split the graph.
            raw_dd = data.get("data_dir")
            if raw_dd and not Path(str(raw_dd)).expanduser().is_absolute():
                config_root = p.parent.parent if p.parent.name == ".kin" else p.parent
                data["data_dir"] = str(config_root / Path(str(raw_dd)).expanduser())
            if data.get("data_dir"):
                project_data_dir = str(data["data_dir"])
            merged = _deep_merge(merged, data)
            break  # use first local found

    cfg = Config(**merged) if merged else Config()
    cfg._global_data_dir = global_data_dir
    cfg._global_config_data = global_config_data
    cfg._ignored_project_keys = ignored_project_keys
    cfg = _resolve_profile(cfg, profile, kin_profile, profiles_base=profiles_base)
    cfg = _contain_data_dir(cfg)
    # Project selection is presence-based: an explicit project selector wins,
    # otherwise a present repo-local store wins over user configuration. Store
    # inspection is deliberately limited to presence; project_data_path keeps
    # symlink and tracked-store refusals explicit instead of silently falling
    # back to another scope.
    selected_project_store = False
    if not cfg.active_profile and not data_dir:
        from .project_store import project_data_path
        local = project_root / ".kin" / "local"
        store_present = any(
            _look(directory / name)
            for directory in (local, local / "kindex")
            for name in ("kindex.db", "conv.db")
        )
        explicit_selector = bool(
            project_path
            or os.environ.get("KIN_PROJECT_PATH")
            or os.environ.get("KIN_PROJECT")
        )
        project_worktree = _bound_root is not None or (
            (store_present or explicit_selector) and _git_root(project_root) is not None
        )
        project_store_present = project_worktree and store_present
        explicit_project = explicit_selector and _bound_root is None and project_worktree
        if explicit_project or project_store_present:
            project_store = project_data_path(project_root)
            cfg.data_dir = str(project_store)
            selected_project_store = True
    cfg = _attach_project_path(_override_data_dir(cfg, data_dir), project_root)
    # A clone's edit-policy override belongs only to storage selected as that
    # repository's own. A user profile/global store can live under the root
    # (especially with bind_root) without becoming project-owned.
    local = project_root.resolve() / ".kin" / "local"
    canonical = cfg.data_path.resolve() in (local, local / "kindex")
    explicit_canonical = bool(data_dir and canonical)
    declared_local = False
    if project_data_dir:
        declared_path = Path(project_data_dir).expanduser().resolve()
        declared_local = (declared_path.is_relative_to(project_root.resolve())
                          and _same_path(cfg.data_dir, declared_path)
                          and not _same_path(declared_path, _resolve_path(global_data_dir)))
    project_owned = (not cfg.active_profile and
                     ((canonical and (selected_project_store or explicit_canonical))
                      or declared_local))
    if project_edit_policy and not project_owned:
        cfg.edit_policy = Config(**global_config_data).edit_policy
        cfg._ignored_project_keys = sorted(set(cfg._ignored_project_keys) | {"edit_policy"})
    if project_data_dir and _same_path(cfg.data_dir, project_data_dir):
        # A repository may name its own local store; it may not name one that
        # a clone delivered. Asked only of the store actually selected: an
        # explicit --data-dir or a user profile replaces the repository's.
        from .project_store import refuse_tracked_store
        refuse_tracked_store(Path(project_data_dir))
        if not cfg.active_profile and not selected_project_store:
            cfg._local_graph_chosen = True
    return cfg


def _override_data_dir(config: Config, data_dir: str | Path | None) -> Config:
    """Explicit CLI/API selection wins without stamping another profile's DB."""
    if not data_dir:
        return config
    if config.active_profile:
        try:
            same = Path(data_dir).expanduser().resolve() == Path(config.data_dir).expanduser().resolve()
        except (OSError, ValueError):
            same = False
        if not same:
            config._stamp_on_open = False
    config.data_dir = str(data_dir)
    return config


def trusted_supervisor_config(project_path: str | Path, data_dir: str) -> Config:
    """Execution/spend settings come from user config, never clone-controlled YAML."""
    data = {}
    for path in _effective_global_paths():
        path = _contained_resolve(path)
        if path is not None and path.is_file():
            raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            data = {key: raw[key] for key in ("sim", "llm", "budget", "agents") if key in raw}
            break
    cfg = Config(**data, data_dir=data_dir)
    cfg._project_path = Path(project_path).resolve()
    cfg._project_input_path = (_bound_root if _bound_root is not None else
                               Path(project_path).expanduser().absolute())
    return cfg


def _resolve_profile(cfg: Config, explicit: str | None,
                     kin_profile: str | None, *,
                     profiles_base: Path | None = None) -> Config:
    """Resolve the active profile on a freshly loaded Config (in place).

    No profiles configured AND no explicit/env request => legacy single-graph
    passthrough: active_profile stays None, data_dir untouched.
    Any explicit reference to an unknown profile raises ValueError.
    """
    env_profile = os.environ.get("KIN_PROFILE") or None
    if not cfg.profiles and not explicit and not env_profile:
        return cfg  # legacy: byte-identical to pre-profile behavior
    _anchor_profile_dirs(cfg, profiles_base)

    # Explicit tiers: flag > env > .kin chain key
    for name, source in ((explicit, "flag"), (env_profile, "env"),
                         (kin_profile, "kin")):
        if name:
            return _activate_profile(cfg, str(name), source, profiles_base)

    # Roots tier: longest-prefix match of cwd against any profile's roots
    # (the documented contract; the project root only locates config).
    try:
        cwd = Path.cwd().resolve()
    except OSError:
        cwd = None
    if cwd is not None:
        best: tuple[int, str] | None = None
        for name, entry in cfg.profiles.items():
            for root in entry.roots:
                try:
                    rp = Path(root).expanduser().resolve()
                except (OSError, RuntimeError):
                    continue  # launch_profile asks why
                if cwd == rp or rp in cwd.parents:
                    plen = len(str(rp))
                    if best is None or plen > best[0]:
                        best = (plen, name)
        if best is not None:
            return _activate_profile(cfg, best[1], "roots", profiles_base)

    if cfg.default_profile:
        return _activate_profile(cfg, cfg.default_profile, "default", profiles_base)

    return cfg  # profiles exist but nothing matched -> legacy passthrough


def _anchor_profile_dirs(cfg: Config, profiles_base: Path | None) -> None:
    """Make every profile's relative data_dir absolute against the config that
    declared it. Cron, routing and `kin profile list` read the entries
    directly; anchoring only the active one left the rest resolving against
    whatever directory the scheduler ran in, so cron opened other graphs and
    missed their reminders."""
    if profiles_base is None:
        return
    for entry in cfg.profiles.values():
        data_dir = Path(entry.data_dir).expanduser()
        if not data_dir.is_absolute():
            entry.data_dir = str(profiles_base / data_dir)


def _activate_profile(cfg: Config, name: str, source: str,
                      profiles_base: Path | None = None) -> Config:
    if name not in cfg.profiles:
        known = ", ".join(sorted(cfg.profiles)) or "(none)"
        raise ValueError(
            f"Unknown kindex profile '{name}' (from {source}); "
            f"known profiles: {known}"
        )
    cfg._legacy_data_dir = cfg.data_dir
    profile_dir = Path(cfg.profiles[name].data_dir).expanduser()
    if not profile_dir.is_absolute():
        # Relative to the config that declared it, not to wherever the
        # process runs (which made one profile a store per directory).
        if profiles_base is None:
            raise ValueError(
                f"Kindex profile '{name}' has a relative data_dir "
                f"({cfg.profiles[name].data_dir}); make it absolute")
        profile_dir = profiles_base / profile_dir
    cfg.data_dir = str(profile_dir)
    cfg.active_profile = name
    cfg.profile_source = source
    cfg._local_graph_chosen = source in ("roots", "kin")
    return cfg


class GraphNotChosenError(ValueError):
    """Nothing says which of several graphs a hook or MCP server should use."""

    empty = False  # the file that can't be read holds nothing (see _settings_at)


class AgentNotNamedError(ValueError):
    """Nothing says under which name this agent locks and claims."""


def _graph_file(data_dir: str) -> Path | None:
    """The graph in a folder, or None when there is none. Raises OSError when
    that can't be told."""
    directory = Path(data_dir).expanduser()
    for name in ("kindex.db", "conv.db"):
        if _is_file(directory / name):
            return directory / name
    found = _look(directory)
    if found is not None and not stat.S_ISDIR(found.st_mode):
        raise OSError(errno.ENOTDIR, "not a folder", str(directory))
    return None


def _readable_graph(data_dir: str) -> Path | None:
    """_graph_file, for a graph to be opened unasked: it raises OSError also when
    the graph can't be read."""
    database = _graph_file(data_dir)
    if database is not None:
        _hook_traces(database)
    return database


def _hook_traces(database: Path) -> bool:
    """Whether hooks left anything in a graph. Raises OSError when it can't be read."""
    import sqlite3

    try:
        conn = sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro", uri=True, timeout=0.25)
        try:
            return conn.execute(
                "SELECT 1 FROM meta WHERE key IN ('reinforce.queue', 'attention.pending')"
                " OR key GLOB 'attention.conversation.*' OR key GLOB 'agent_prime_hook.*' LIMIT 1"
            ).fetchone() is not None
        finally:
            conn.close()
    except sqlite3.Error as error:
        raise OSError(errno.EIO, str(error), str(database)) from error


def _hooks_used(data_dir: str) -> bool:
    """Whether a hook has worked on this graph, by what hooks leave in it.
    Raises OSError when nothing says so and something there can't be read."""
    database = _graph_file(data_dir)
    if database is None:
        return False
    unread = None
    try:
        if _is_file(database.parent / "logs" / "dream.log"):
            return True
    except OSError as error:
        unread = error
    used = _hook_traces(database)
    if unread and not used:
        raise unread
    return used


def launch_config(config_path: str | None = None, project_path: str | None = None,
                  profile: str | None = None, data_dir: str | None = None) -> Config:
    """load_config for a hook or MCP server, with the graph it opens by default
    checked. Raises GraphNotChosenError rather than let it open a guess."""
    cfg = load_config(config_path, project_path, profile, data_dir, launch=True)
    if data_dir:
        return cfg
    if not config_path:
        try:
            _refuse_repository_unknown_to_git(cfg)
        except OSError as error:
            raise _config_unreadable(error.filename, error.strerror) from error
    only = launch_profile(cfg, config_path)
    if not only:
        return cfg
    # The second call's profile was inferred, not chosen by the caller.
    inferred = load_config(config_path, project_path, only, launch=True)
    inferred._local_graph_chosen = cfg._local_graph_chosen
    return inferred


def _refuse_repository_unknown_to_git(config: Config) -> None:
    """Stop when git can't say that the folder is in a repository (it is not
    there, took too long or doesn't trust the owner), a .git says that it is, and
    the graph or settings found there were missed for it."""
    if _bound_root is not None or config.profile_source not in ("default", "legacy"):
        return
    start = config._project_path
    repository = next((place for place in (start, *start.parents) if _look(place / ".git")), None)
    if repository is None:
        return
    local = repository / ".kin" / "local"
    missed = repository != start and any(_look(repository / name) for name in ("kin.yaml", "conv.yaml"))
    if not config.active_profile and not config.data_path.is_relative_to(local):
        # git's answer would have selected the repository's own graph.
        missed = missed or any(_look(folder / name) for folder in (local, local / "kindex")
                               for name in ("kindex.db", "conv.db"))
    if missed:
        from .project_store import _printable
        raise GraphNotChosenError(
            f"git can't read the repository in {_printable(repository)}, which may say which graph you mean: "
            f"run `git -C {_printable(shlex.quote(str(repository)))} status` to see why")


def launch_profile(config: Config, config_path: str | None = None) -> str | None:
    """Check the graph a hook or MCP server is about to open by default.

    Releases up to 0.57.0 loaded the user's shell profile first, so KIN_PROFILE
    could be set only there. Now the default graph would be used without a word.
    Returns the profile to use instead when one graph is all there is, or None
    to go on with ``config``. Raises GraphNotChosenError when the user may have
    meant another graph, also when a place that would tell can't be read.
    """
    if config.default_graph_confirmed or not config.profiles or _bound_root is not None:
        return None
    if config.active_profile and config.profile_source != "default":
        return None
    if (not config.active_profile and config._global_data_dir
            and not _same_path(config.data_dir, config._global_data_dir)):
        return None  # the project's own store
    unread: list[str] = []

    def look(find: Callable[[str], Any], data_dir: str) -> Any:
        try:
            return find(data_dir)
        except (OSError, RuntimeError, ValueError) as error:
            unread.append(f"{getattr(error, 'filename', None) or data_dir} "
                          f"({getattr(error, 'strerror', None) or type(error).__name__})")
            return None

    roots = [root for entry in config.profiles.values() for root in entry.roots]
    if roots:
        look(lambda _: Path.cwd(), "the current folder")
    for root in roots:  # none matched, unless one that can't be compared does
        look(_look, root)
    # With a default that the user saved, only a graph that hooks worked on, and
    # that no root explains, says that a launch used to select another one.
    others = [name for name, entry in config.profiles.items()
              if not (config.active_profile and entry.roots)
              and not _same_path(entry.data_dir, config.data_dir)
              and look(_hooks_used if config.active_profile else _readable_graph, entry.data_dir)]
    if (not config.active_profile and len(others) == 1 and not config.profiles[others[0]].roots
            and not look(_graph_file, config.data_dir) and not unread):
        return others[0]
    if not others and not unread:
        return None
    # The option goes before "set": argparse of Python 3.10 to early 3.12 refuses it after.
    command = "kin config " + (f"--config {shlex.quote(str(config_path))}" if config_path else "--global") + " set"
    names = ", ".join(config.profiles)
    blind = f"can't read {', '.join(unread)}" if unread else ""
    if config.active_profile:
        known = (f"hooks used the graph of profile {', '.join(others)} before" if others
                 else "hooks may have used another graph before")
        raise GraphNotChosenError(
            f"{known}{f' ({blind})' if blind else ''}, but the saved default is "
            f"{config.active_profile}: run `{command} default_profile NAME` with the one you mean ({names})")
    known = "there is more than one graph" if others and not unread else "there may be more than one graph"
    keep = ("" if any(_same_path(entry.data_dir, config.data_dir) for entry in config.profiles.values())
            else f", or `{command} default_graph_confirmed true` for the graph in {config.data_dir}")
    raise GraphNotChosenError(
        f"{known}{f' ({blind})' if blind else ''} and no saved default: run `{command} default_profile NAME` "
        f"with the one you mean ({names}){keep}")


# ── Degraded-event ledger ─────────────────────────────────────────────
# Hook-surface failures append one JSON line each. The write path is a
# plain file append in the BASE (pre-profile) data dir — same anchor rule
# as scheduler_log_path (issue #15) — so it still works when SQLite is
# what broke.

_DEGRADED_LEDGER_NAME = "degraded.jsonl"
_DEGRADED_MAX_BYTES = 1024 * 1024
_DEGRADED_KEEP_LINES = 200


def degraded_ledger_path(config: Config | None = None,
                         override_dir: str | None = None) -> Path:
    """Path of degraded.jsonl under the base (pre-profile) data dir.

    override_dir is an explicit --data-dir: like the store itself it wins
    over config resolution so hermetic runs stay hermetic. Without a config
    (the event being recorded is usually a failure to resolve one) the base
    is the fixed ~/.kindex: it needs no configuration to compute, and
    `kin status` / `kin doctor` read it alongside their own base.
    """
    if override_dir:
        base = override_dir
    elif config is not None:
        base = config._legacy_data_dir or config.data_dir
    else:
        base = "~/.kindex"
    return _resolve_path(base) / _DEGRADED_LEDGER_NAME


def record_degraded(cmd: str, error: BaseException,
                    config: Config | None = None,
                    override_dir: str | None = None) -> None:
    """Append one degraded event. Never raises — the ledger must not
    become a second failure mode (R4.2).

    The append is always a plain O_APPEND write — no lock, never blocks,
    never loses an event. The size cap is the only operation that needs
    a lock; if the cap cannot acquire it non-blocking, the cap is skipped
    (the file grows past 1MB temporarily, which is acceptable). An append
    that lands during a cap rewrite either survives the rewrite or is
    recovered: the cap keeps a handle to the old inode after os.replace
    and re-reads its tail for any lines that landed after the cap's read
    (R4.1: no silent loss).
    """
    import json
    from datetime import datetime
    from .privacy import redact, safe_error

    try:
        path = degraded_ledger_path(config, override_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        event = redact({
            # Microseconds: events from two ledgers are merged by ts, and a
            # tie at one-second resolution could report an older failure as
            # the latest.
            "ts": datetime.now().isoformat(timespec="microseconds"),
            "cmd": cmd,
            # Every field is bounded (msg by safe_error, profile here), so a
            # line stays a single small write (R2.6).
            "profile": (str(config.active_profile)[:100]
                        if config is not None and config.active_profile else None),
            "profile_source": (config.profile_source
                               if config is not None else "unknown"),
            "error_class": type(error).__name__,
            "msg": safe_error(error),
        })
        line = (json.dumps(event, ensure_ascii=False) + "\n").encode("utf-8")

        # Append — always plain O_APPEND, no lock, never blocks.
        fd = os.open(str(path), os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        try:
            os.write(fd, line)
        finally:
            os.close(fd)

        # Cap — try non-blocking lock; decline if unavailable.
        _try_cap_degraded_ledger(path)
    except Exception:
        pass


def _write_all(fd: int, data: bytes) -> None:
    """os.write may write less than asked; a replacement ledger that stopped
    part-way would replace good lines with a truncated one."""
    view = memoryview(data)
    while view:
        view = view[os.write(fd, view):]


def _try_cap_degraded_ledger(path: Path) -> None:
    """Try to cap the ledger under a non-blocking lock. If the lock is
    unavailable, decline (the file grows temporarily). When the cap runs,
    it reads the file, trims, and os.replace. An append that lands after
    the read but before the replace goes to the old inode — the cap
    recovers it by re-reading the old inode's tail after the replace
    (R4.1: no silent loss). Never blocks."""
    import fcntl

    try:
        if path.stat().st_size <= _DEGRADED_MAX_BYTES:
            return
        lock_path = path.with_suffix(path.suffix + ".lock")
        lock_fd = os.open(str(lock_path), os.O_WRONLY | os.O_CREAT, 0o600)
    except OSError:
        return
    try:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (BlockingIOError, OSError):
            return  # Lock unavailable — decline the cap, never block

        # Keep a handle to the current inode so we can detect appends
        # that land after our read but before os.replace.
        old_fd = os.open(str(path), os.O_RDONLY)
        try:
            data = os.read(old_fd, _DEGRADED_MAX_BYTES * 2)
            read_size = len(data)
            lines = data.splitlines(keepends=True)
            trimmed = b"".join(lines[-_DEGRADED_KEEP_LINES:])
            # The replacement must keep the ledger's 0600: a plain write took
            # its mode from the umask (0644 in practice), and the raw reasons
            # the ledger holds are only protected by that mode. mkstemp gives
            # an exclusive, unpredictable name; fchmod pins the mode whatever
            # the umask.
            import tempfile
            fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
            tmp = Path(tmp_name)
            try:
                try:
                    os.fchmod(fd, 0o600)
                    _write_all(fd, trimmed)
                finally:
                    os.close(fd)
                os.replace(tmp, path)
            finally:
                tmp.unlink(missing_ok=True)

            # Check if appends landed after our read (old inode grew).
            # The old fd still points to the pre-replace inode.
            import os as _os
            old_size = _os.fstat(old_fd).st_size
            if old_size > read_size:
                # Appends landed after our read — recover them.
                _os.lseek(old_fd, read_size, _os.SEEK_SET)
                tail = _os.read(old_fd, old_size - read_size)
                if tail.strip():
                    new_fd = os.open(str(path), os.O_WRONLY | os.O_APPEND, 0o600)
                    try:
                        _write_all(new_fd, tail)
                    finally:
                        os.close(new_fd)
        finally:
            os.close(old_fd)
    except Exception:
        pass
    finally:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        except Exception:
            pass
        os.close(lock_fd)


def _degraded_ledger_candidates(config: Config | None,
                                override_dir: str | None) -> list[Path]:
    """Every ledger a degraded event may have been written to.

    A writer that had a config writes under its store's base; one that could
    not load a config writes under ~/.kindex. A reader composes both, so a
    refusal recorded before a config was fixed, or while resolution itself
    failed, is still found. An explicit --data-dir is exclusive. Two names
    for one file (symlink, hard link, a base that is ~/.kindex) are read once.
    """
    if override_dir:
        return [degraded_ledger_path(None, override_dir)]
    paths = []
    if config is not None:
        paths.append(degraded_ledger_path(config))
    paths.append(degraded_ledger_path(None))
    seen: set = set()
    unique = []
    for path in paths:
        try:
            info = path.stat()
            key = (info.st_dev, info.st_ino)
        except OSError:
            key = str(path.resolve())
        if key not in seen:
            seen.add(key)
            unique.append(path)
    return unique


def read_degraded_events(config: Config | None = None,
                         days: int = 7,
                         override_dir: str | None = None) -> list[dict]:
    """Degraded events from the last `days` days, oldest first, composed
    from every ledger an event may have been written to.

    Absent file or unreadable content mean zero events, never an error;
    malformed lines are skipped.
    """
    import json
    from datetime import datetime, timedelta

    cutoff = (datetime.now() - timedelta(days=days)).isoformat(timespec="seconds")
    events = []
    try:
        candidates = _degraded_ledger_candidates(config, override_dir)
    except Exception:
        return []
    for path in candidates:
        try:
            if not path.exists():
                continue
            for raw in path.read_text(errors="replace", encoding="utf-8").splitlines():
                try:
                    event = json.loads(raw)
                except ValueError:
                    continue
                if isinstance(event, dict) and str(event.get("ts", "")) >= cutoff:
                    events.append(event)
        except Exception:
            continue
    return sorted(events, key=lambda event: str(event.get("ts", "")))


def resolve_agent_id(config: Config) -> str:
    """Stable agent identity for collab/locks/claims.

    Precedence: KIN_AGENT_ID env > config.agent_id > user@shorthost.
    """
    import socket

    env = os.environ.get("KIN_AGENT_ID")
    if env:
        return env
    configured = getattr(config, "agent_id", None)
    if configured:
        return configured
    host = socket.gethostname().split(".")[0]
    return f"{config.current_user}@{host}"


def resolve_project_root(project_path: str | Path | None = None) -> Path:
    """Resolve the project root for config/policy lookup.

    Resolution order:
    1. explicit project_path
    2. KIN_PROJECT_PATH
    3. KIN_PROJECT
    4. git worktree root for cwd
    5. cwd

    When a config binding is active, the bound root wins over cwd, and
    explicit paths / KIN_PROJECT_PATH / KIN_PROJECT are contained under the root via
    _resolve_path so no path outside the binding is read (R1.5).
    """
    raw = project_path or os.environ.get("KIN_PROJECT_PATH") or os.environ.get("KIN_PROJECT")
    if raw:
        start = _resolve_path(raw)
        if _bound_root is None and not start.exists():
            # A named project that is not there used to fall through to the
            # home store without a word.
            source = (
                "--project-path" if project_path
                else "KIN_PROJECT_PATH" if os.environ.get("KIN_PROJECT_PATH")
                else "KIN_PROJECT"
            )
            raise ValueError(f"Kindex project path from {source} does not exist: {raw}")
    elif _bound_root is not None:
        start = _bound_root
    else:
        start = Path.cwd()
    start = start.resolve()
    if start.is_file():
        start = start.parent

    # Under an active binding, skip the git probe entirely — it shells
    # out with the starting directory and walks parent directories on the
    # real filesystem, which is a forbidden read outside the binding (R1.5).
    # The exit clamp below guarantees the returned value is contained.
    if _bound_root is not None:
        git_root = None
    else:
        git_root = _git_root(start)
    result = git_root or start

    # Containment invariant (R1.5): if a binding is active, the project
    # root must never resolve outside the bound root. Clamp at the exit
    # so every input shape — explicit arg, env var, git walk, cwd — is
    # contained by one check, not by per-input special cases.
    if _bound_root is not None:
        try:
            result.relative_to(_bound_root)
        except ValueError:
            result = _bound_root
    return result


def _git_root(start: Path) -> Path | None:
    import subprocess
    try:
        # Config probes may run inside stdio MCP servers; never let child
        # Git processes inherit the JSON-RPC stdin pipe.
        result = subprocess.run(
            ["git", "-C", str(start), "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=3,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    if result.returncode == 0 and result.stdout.strip():
        return Path(result.stdout.strip()).resolve()
    return None


def _project_config_paths(project_root: Path) -> Iterator[Path]:
    """Where a project's config may be, first choice first. A .kin may be the
    folder of a config file or, from older versions, the file itself: it is read
    where it is, because upgrading it here rewrote ancestors (and raced, losing
    the file) on every hook call. `kin config` upgrades it."""
    # Prefer git/project root, then parent .kin/config walk for non-git trees,
    # then legacy cwd-local files for backward compatibility.
    yield project_root / ".kin" / "config"
    yield project_root / "kin.yaml"
    yield project_root / "conv.yaml"

    # When bound, the parent walk must not escape the bound root (R1.5).
    walk_limit = _bound_root
    current = project_root
    for _ in range(10):
        yield current / ".kin"
        parent = current.parent
        if parent == current:
            break
        if walk_limit is not None and parent != walk_limit:
            try:
                if walk_limit not in parent.resolve().parents:
                    break
            except OSError:
                break
        current = parent


def _load_kin_config_with_inheritance(path: Path) -> dict:
    """Load a .kin config, resolving inherits and merging ancestors. For callers
    that don't select a graph: a parent that holds nothing is passed over."""
    found = _kin_layer(path, named=True)
    return found[1] if found else {}


def _kin_layer(path: Path, named: bool, launch: bool = False) -> tuple[Path, dict] | None:
    """_settings_at, with what a .kin/config inherits."""
    found = _settings_at(path, named, launch)
    if found is None or found[0].name != "config" or found[0].parent.name != ".kin":
        return found
    return found[0], _merge_kin_chain(_resolve_kin_chain(*found, named, launch))


def _resolve_kin_chain(path: Path, data: dict, named: bool, launch: bool,
                       remaining: int = 5, seen: set[str] | None = None) -> list[dict]:
    seen = set() if seen is None else seen
    if str(path) in seen:
        return []
    seen.add(str(path))
    chain = [{**data, "_source": str(path)}]
    if remaining <= 1:
        return chain
    # A nearer file's `profile:` wins over what it inherits.
    named = named or bool(data.get("profile"))
    # Only a missing key lists none: `inherits:` with nothing after it never did.
    inherits = data.get("inherits", [])
    if not isinstance(inherits, list) or not all(isinstance(ref, str) and ref.strip() for ref in inherits):
        if not named:
            raise _config_unreadable(path, "`inherits` is not a list of files")
        inherits = []
    for ref in inherits:
        place = path.parent / ref
        # As named first: once resolved, a link to nothing looks like nothing.
        found = _settings_at(place, named, launch) or _settings_at(
            _resolve_path(place) if _bound_root is not None else Path(os.path.realpath(place)), named, launch)
        if found:
            chain.extend(_resolve_kin_chain(*found, named, launch, remaining - 1, seen))
    return chain


def _merge_kin_chain(chain: list[dict]) -> dict:
    merged: dict = {}
    for layer in reversed(chain):
        clean = {k: v for k, v in layer.items() if not k.startswith("_") and k != "inherits"}
        merged = _deep_merge_with_lists(merged, _normalize_kin_layer(clean))
    return merged


def _normalize_kin_layer(layer: dict) -> dict:
    # A bare-string code_ingest.exclude is one pattern and an empty one
    # (None) is none. Listify it per layer so the merge unions it with
    # another layer's list instead of replacing it.
    section = layer.get("code_ingest")
    if not isinstance(section, dict) or "exclude" not in section:
        return layer
    value = section["exclude"]
    if value is None:
        value = []
    elif isinstance(value, str):
        value = [value]
    return {**layer, "code_ingest": {**section, "exclude": value}}


def _deep_merge_with_lists(base: dict, override: dict) -> dict:
    merged = dict(base)
    for key, val in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(val, dict):
            merged[key] = _deep_merge_with_lists(merged[key], val)
        elif key in merged and isinstance(merged[key], list) and isinstance(val, list):
            seen: set[str] = set()
            items = []
            for item in merged[key] + val:
                marker = str(item)
                if marker not in seen:
                    seen.add(marker)
                    items.append(item)
            merged[key] = items
        else:
            merged[key] = val
    return merged


def _maybe_upgrade_kin_file(path: Path) -> Path | None:
    """If path is a plain file named .kin, migrate it to .kin/config.

    Returns the new config path, or None if no upgrade was needed.
    Under an active binding, refuse to upgrade — it mutates the filesystem
    and the path may be a symlink or traversal outside the root (R1.5).
    """
    if not path.is_file() or path.name != ".kin":
        return None
    if _bound_root is not None:
        try:
            path.resolve().relative_to(_bound_root)
        except ValueError:
            return None  # Outside the binding — refuse
    import uuid

    # The file is moved aside first (atomic), so a crash or a concurrent
    # upgrade can never lose it: it is removed only once .kin/config holds
    # its bytes. It used to be unlinked before the new file was written.
    aside = path.with_name(f".kin.upgrade-{uuid.uuid4().hex[:8]}")
    try:
        path.rename(aside)
    except OSError:
        return None  # another process moved it first
    try:
        content = aside.read_bytes()
        kin_dir = path.parent / ".kin"
        kin_dir.mkdir(exist_ok=True)
        config_path = kin_dir / "config"
        staged = kin_dir / f".config.{aside.name[-8:]}"
        staged.write_bytes(content)
        os.replace(staged, config_path)
    except OSError:
        return None  # the moved-aside file keeps the content
    try:
        aside.unlink()
    except OSError:
        pass
    return config_path


def resolve_kin_config(path: Path) -> Path:
    """Resolve a .kin reference to the actual config file.

    Handles both old-style (.kin file) and new-style (.kin/config).
    Auto-upgrades old files on discovery.
    """
    resolved = _contained_resolve(path)
    if resolved is None:
        # Symlink escaped the root — return a path that won't match any
        # file or dir so callers skip it (R1.5).
        return Path("/dev/null/__binding_escaped__")
    path = resolved
    if path.is_file():
        # A legacy .kin file is the config itself; reading it changes nothing.
        return path
    if path.is_dir() and path.name == ".kin":
        return path / "config"
    return path
