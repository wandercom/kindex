# Kindex

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: BSL 1.1](https://img.shields.io/badge/license-BSL%201.1-green.svg)](LICENSE)
[![v0.58.0](https://img.shields.io/badge/version-0.58.0-purple.svg)](https://github.com/wandercom/kindex/releases)
[![PyPI](https://img.shields.io/pypi/v/kindex.svg)](https://pypi.org/project/kindex/)
[![MCP Market](https://img.shields.io/badge/MCP%20Market-kindex-blue.svg)](https://mcpmarket.com/server/kindex)
[![Tests](https://github.com/wandercom/kindex/actions/workflows/ci.yml/badge.svg)](https://github.com/wandercom/kindex/actions/workflows/ci.yml)
[![MCP Plugin](https://img.shields.io/badge/MCP-Plugin-orange.svg)](#install-as-agent-mcp-plugin)

**Every agent is smart inside its own silo. Kindex lets them work together.**

Kindex does one thing. It knows what you know.

Claude Code, Codex, Gemini CLI, Google Antigravity, OpenCode, Cursor, Grok Build, and other MCP-capable agents each remember for themselves, and none of them can read the others. Kindex is the local knowledge graph they all read and write: continuity across sessions and restarts, handoffs between vendors, shared decisions and constraints, and live coordination while several of them work at once. Available as a **free MCP plugin** or standalone CLI.

> **Memory plugins capture what happened. Kindex captures what it means and how it connects.** Most memory tools are session archives with search. Kindex is a weighted knowledge graph with typed nodes, provenance, and decay, that surfaces constraints and decisions and manages exactly how much context to inject based on your available token budget.

Kindex is the index for an individual and a codebase: your own graph, and the repository's git-tracked `.kin/`. [Kinbase](https://kinbase.tools) is the company product above it, in development: engineering direction, architecture, standards, ownership, and history, held by named authorities and composed into every coding session. Same engine, same protocol, physically separate stores.

Docs: [kindex.tools](https://kindex.tools/) is the canonical public site, served by the companion Fly static app. This repo also publishes its `docs/` directory at [wandercom.github.io/kindex](https://wandercom.github.io/kindex/). Human setup lives in [docs/human-guide.md](docs/human-guide.md); agent operating rules live in [docs/mcp-agent-guide.md](docs/mcp-agent-guide.md).

## Install

Development preview: [Claude function hooks and signet-eval coexistence](docs/claude-function-hooks.md)
adds repo-local durable tasks, secret minimization at Kindex-owned boundaries,
and separately selectable modern/legacy adapters. The default remains compatible
legacy hooks. The modern adapter is a Claude Code mod: it installs on Claude Code
2.1.287 or newer when that host's `claude plugin validate` accepts it (last
verified on 2.1.288). This is not a promise that all Claude logs can be redacted
or a published 1.0 release.

Pick whichever installer you already use. They all install the same `kin` and `kin-mcp` binaries.

```bash
# pip
pip install 'kindex[mcp]'

# uv (single binary, no virtualenv)
uv tool install 'kindex[mcp]'

# uvx (no install — runs from cache, useful for one-off MCP invocation)
uvx --from 'kindex[mcp]' kin-mcp --help

# from source
git clone https://github.com/wandercom/kindex && cd kindex && make install
```

### Upgrading from 0.57.0 and earlier

Up to 0.57.0, Kindex's hooks and instructions had agents load `~/.profile`, with
every secret it holds. They no longer do, but what is already installed stays as
it was until you run setup again. Do it for each agent you use, before you start
that agent:

| Agent | Hooks | Instructions |
|---|---|---|
| Claude Code | `kin setup-hooks`, with `--mode modern` if you use the modern adapter | |
| Codex | `kin setup-codex-hooks` | `kin setup-agents-md --install --global` |
| Gemini CLI | | `kin setup-gemini-md --install` |
| Antigravity | `kin setup-antigravity-hooks` | `kin setup-antigravity-md --install` |
| OpenCode | `kin setup-opencode-hooks` | `kin setup-agents-md --install --global` |
| Cursor | `kin setup-cursor-hooks` | `kin setup-cursor-rules --install` |
| Grok Build | `kin setup-grok-hooks` | `kin setup-grok-rules --install` |

The Claude plugin comes with its own hooks and starts its own MCP server, and
both loaded `~/.profile`. Setup doesn't touch them, so if you use the plugin,
update it and restart Claude Code:

```bash
claude plugin marketplace update kindex
claude plugin update kindex@kindex
```

Setup replaces only the hooks that Kindex wrote. From an installed instruction
block it takes out the section about `~/.profile` and nothing else. For an
`AGENTS.md` inside a project, run `kin setup-agents-md --install` there.

Codex doesn't run the changed hooks until you trust them again: do it when Codex
asks at startup, or in `/hooks`. Until then a Codex session gets no context from
Kindex's hooks. One that runs unattended never asks.

The hooks now get the environment the agent was started with. What only
`~/.profile` sets is gone from them, and from the packaged plugin's MCP server,
mostly without an error:

| Only in your profile | What the hooks do without it | Instead |
|---|---|---|
| `KIN_PROFILE` | Open no graph and say so, when Kindex can tell that you may mean another one. Otherwise use your default one | Save your choice, as below |
| `KIN_AGENT_ID` | Lock and claim as `user@host` | Set `agent_id` in `~/.config/kindex/kin.yaml` |
| An API key | No model calls that need it. Capture falls back to matching phrases: it stages fewer notes for review, or none | Start the agent from a shell that has the key |
| Folders on `PATH` | Reviews that run on a subscription don't find `claude`, `codex`, `agy` or `tmux` | Start the agent from a shell that has them |

Setup warns when `KIN_PROFILE` or `KIN_AGENT_ID` is set in the shell you run it
from.

**If Kindex says that it can't tell which graph you mean**, run the command it
names. Until you do, hooks and the MCP server open no graph: each session starts
without memory, and each MCP answer repeats the command.

```bash
kin config --global set default_profile work            # use this profile by default
kin config --global set default_graph_confirmed true    # or keep the graph that belongs to no profile
```

A profile's `roots`, and `profile:` in a project's `.kin/config`, still come
first. Kindex asks when you have more than one graph and no `default_profile`, or
when hooks worked before on the graph of a profile that has no `roots` and is not
your default. It doesn't ask when there is one graph, or when a rule decides.

It also asks when it can't read the place that would tell: a folder it may not
open, a link to nothing, or a database that is broken or locked. The message names
that place. Save your choice, and Kindex no longer looks there.

If a config file can't be read, no graph opens until you repair it, in a terminal
too. That goes for your own `kin.yaml`, the project's config and what it inherits:
a link to nothing, something that isn't a file, invalid YAML, or a value without
settings such as `[]` or `false`. The same goes for a `profile`, `data_dir` or
`inherits` that is there without a usable value. `profile:` with nothing after it
still names none. An empty file, or one with only comments, is fine
and sets nothing. With `KIN_PROFILE`, `--profile` or `--data-dir`, hooks and the MCP
server don't need the project's file. A command in a terminal still stops at one
that is there but broken, because it may hold the project's rules. Your own
`kin.yaml` is always needed, unless `--config` names another file. In a repository
that git can't read, no graph opens when the repository has one of its own.

It can't always tell. With a `default_profile`, it doesn't notice another profile
that has `roots`, or that only Codex or Cursor used. A graph on a disk that is not
there looks like no graph, unless a link points to it. A repository with a Kindex store
of its own uses that one. To see which graph a folder gets without the variable, run
`env -u KIN_PROFILE kin config get data_dir` there.

The same goes for `KIN_AGENT_ID`. While a lock from before the upgrade is open
under another name, or can't be read, the MCP server asks for `agent_id` before it locks or claims.
After that it uses `user@host`.

### Upgrading to v0.36.0

> [!WARNING]
> Before upgrading, stop every Kindex daemon, MCP server, and older CLI
> process. A v0.35.x process does not reject schema v12 and can write
> non-canonical session paths after migration.

Dream is Kindex's background knowledge-consolidation pass: it finds related
nodes, safely merges strong duplicates, and stages weaker links for review.
The first v0.36.0 process to open an older graph creates a transaction-safe
pre-migration snapshot under
`$XDG_STATE_HOME/kindex/snapshots/<db>-<hash>/migrations/` (defaulting below
`~/.local/state/kindex/snapshots/`) before atomically migrating schema v11 to
v12. The owner-private snapshot passes SQLite integrity and source-version
checks, and a partial file is deleted if creation or validation fails.
Concurrent v0.36+ processes serialize this step through a dedicated
rollback-journal SQLite lock and recheck the schema after waiting. Migration
recovery points are retained outside the rotating ten-file
automated-merge snapshot pool. Older duplicate active session tags become paused
history, one active tag per normalized project and name is enforced, and Dream
suggestions carry an explicit title-or-node-ID identity contract and title
ambiguity is refused. No node or edge rows are deleted; legacy
domain-co-membership edges remain available as stored history but no longer
participate in semantic traversal or health metrics. `kin status` exposes the
durably recorded recovery path; normal stores also record it in `kin changelog`.

#### Rolling back the schema migration

Do not open the migrated database with v0.35.x: that version has no
forward-schema guard and can write old, non-canonical session identity. Instead:

1. While v0.36 is still installed, run `kin status` and record the `Recovery`
   path. It names the latest validated migration attempt; older attempts remain
   in the same `migrations/` directory.
2. Stop every Kindex process again.
3. Move the live database's `-wal` and `-shm` sidecars aside.
4. Copy the recorded snapshot over the live database.
5. Only then install or run v0.35.x and verify the graph.

This differs from [recovering a bad automated merge](docs/human-guide.md#recover-from-a-bad-automated-merge),
which does not change package versions. Graph-health consumers must also
recalibrate: existing node/edge/orphan/component outputs now describe the
semantic graph, while explicit stored counts expose retained lifecycle and
legacy rows. Machine-readable stats identify this contract as `metrics_schema: 2`.

Then initialize the graph:

```bash
kin init
```

Extras — combine in one install (`'kindex[mcp,llm,reminders]'`) or use `'kindex[all]'`:

| Extra | Adds |
|-------|------|
| `mcp` | `kin-mcp` MCP server (for Claude Code, Codex, Gemini, Antigravity, OpenCode, Cursor, Grok Build, etc.) |
| `llm` | Anthropic-powered extraction (`kin learn`, `kin ask`) |
| `vectors` | sqlite-vec for semantic similarity search |
| `reminders` | Natural-language time parsing for `kin remind` |
| `all` | Everything above |

> Homebrew and apt packages aren't published yet. Use `pip`, `uv tool`, `uvx`, or source until they are.

## Install as Agent MCP Plugin

Each agent reads MCP servers from a different config file. The `kin setup-*-mcp` commands write the right shape into the right path; the manual snippet is shown alongside in case you'd rather edit the file yourself.

### Claude Code

As a plugin (MCP server, skills, and session hooks in one install):

```bash
claude plugin marketplace add wandercom/kindex
claude plugin install kindex@kindex
```

or, inside a session, `/plugin install kindex --marketplace wandercom/kindex`.

What the plugin runs:

- **MCP server** (`scripts/claude-plugin/kin-mcp`): your installed `kin-mcp` when
  one is on `PATH`, so the server and the `kin` CLI share one version and one
  database. Otherwise it runs the matching PyPI release with
  `uvx --from 'kindex[mcp]==<version>' kin-mcp`, which downloads kindex and its
  dependencies from PyPI once and caches them. That needs
  [uv](https://docs.astral.sh/uv/); without uv or kindex it exits with an install hint.
- **Hooks** (`hooks/hooks.json`, through `scripts/claude-plugin/kin`): session
  start, prompt submit, pre-tool-use, pre-compact and stop call your installed
  `kin` to prime context, check prompts against the graph and capture the
  session. Without an installed `kin` they do nothing. They look for it on
  `PATH`, then where pipx, uv and Homebrew put it, and never load your shell
  profile.
- **Skills**: `kindex-prime`, `kindex-capture`, `kindex-learn`.

Everything stays on your machine: the graph is a local SQLite database
(`~/.kindex/` and per-repo `.kin/`). Nothing is sent anywhere unless you
configure an LLM or embedding provider (see [Privacy](PRIVACY.md)).

Or as a bare MCP server:

```bash
claude mcp add --scope user --transport stdio kindex -- kin-mcp
kin init
```

Or add `.mcp.json` to any repo to register the server for that project:
```json
{ "mcpServers": { "kindex": { "command": "kin-mcp" } } }
```

Registration scope does not restrict graph access. For an agent that should use
only one repository's memory, run `kindex-lite --repo /absolute/path/to/repo`
instead. It binds the MCP server to that repository's `.kin` graph and Kinbase
reads, without global-graph fallback. Kinbase submission and write-capable status
require the launcher's `--allow-kinbase-submit`; `--no-kinbase` omits Kinbase entirely.
See [repository-bound MCP](docs/mcp-lite.md)
for configuration and the isolation boundary.

The full MCP server exposes 88 tools, including `search`, `add`, `context`, `show`, `ask`, `learn`, `link`, `edit`, `supersede`, `list_nodes`, `status`, `suggest`, `candidate_*`, `verify`, `invalidate`, `stale_check`, `graph_stats`, `graph_merge`, `dream`, `changelog`, `ingest`, `tag_start`, `tag_update`, `tag_resume`, `query_context`, `context_evidence_manifest`, `task_claim`, `coord_*`, `lock_acquire`, `lock_release`, `remind_*` and `mode_*`.

For explicitly scoped read-only query preparation and optional additive retained
evidence, see [query context](docs/query-context.md). The supported pilot paths
are `kin context-query` and full MCP `query_context`.

When a reviewer already has the exact retained evidence UUIDs, use
[`kin context-evidence` or full MCP `context_evidence_manifest`](docs/query-context.md#selected-evidence-manifest).
This read-only check returns current source, metadata and span commitments
without source text. Require `status == "complete"` before using the entries.
An `incomplete` result always has an empty list, even when only one ref failed.

Offline recall cues are an experimental, disabled-by-default lexical sidecar.
Explicitly prepare a bounded batch with `kin recall-cues build --limit 100`
(repeat `--node ID` to select sources), and inspect counts with
`kin recall-cues status`; both accept the shared `--config`, `--data-dir`,
`--profile` and `--json` flags after the subcommand. MCP exposes the same
operations as `recall_cues_build(node_ids=None, limit=100)` and
`recall_cues_status()`.

Enable supplemental retrieval in your selected configuration:

```yaml
recall_cues:
  enabled: true
  candidate_limit: 20  # 1..100 additional source candidates
  rank_weight: 0.10   # relative ranking weight; not factual confidence
```

Builds make no provider calls and change only derived metadata. Each source
gets at most three aliases or framed exact source spans; source alias origin
does not assert human authorship. The index uses only the supporting source
wording, while answers and context receive only original source nodes. This
extractive arm cannot invent missing synonyms or demonstrate personalized
memory benefits. It has an additional candidate/index budget, so compare it
with ordinary retrieval explicitly. Source changes invalidate cues immediately;
run an explicit bounded rebuild to refresh them. Roll back retrieval by setting
`enabled: false`; stored sidecars remain available for later rebuilding. There
is no automatic maintenance, generation service, or background scheduling.

For coding agents, install both the MCP server and the instruction file. The
instruction file tells the model how to use kindex: start a session tag, read
tracked `.kin/config`, check project policy, search before adding, capture
durable decisions, and end the tag with a summary.

### Codex

```bash
kin setup-codex-mcp
kin setup-codex-hooks
kin setup-agents-md --install --global
kin ingest codex-sessions   # optional: backfill saved Codex sessions
```

`setup-codex-hooks` installs a **SessionStart** hook (alongside the prompt/tool attention hooks), so Codex begins each session with the same auto-primed context and "use kindex" / `.kin` directive as Claude Code. Codex runs new or changed hooks only after you trust them, at its startup review prompt or in `/hooks`; until then it does not run them, SessionStart included.

Or hand-edit `~/.codex/config.toml`:
```toml
[mcp_servers.kindex]
command = "kin-mcp"
```

### Gemini CLI

```bash
kin setup-gemini-mcp
kin setup-gemini-md --install
```

Or hand-edit `~/.gemini/settings.json`:
```json
{ "mcpServers": { "kindex": { "command": "kin-mcp", "args": [] } } }
```

### Google Antigravity

```bash
kin setup-antigravity-mcp
kin setup-antigravity-hooks
kin setup-antigravity-md --install
```

`setup-antigravity-mcp` writes the standalone MCP config shape used by
Antigravity's editor/shared config and CLI config. `setup-antigravity-hooks`
installs PreInvocation priming/prompt checks, PreToolUse advisory attention and
permission gating for Kindex config writes, and Stop-time reinforcement enqueue.

Or hand-edit `~/.gemini/config/mcp_config.json` and
`~/.gemini/antigravity-cli/mcp_config.json`:
```json
{ "mcpServers": { "kindex": { "command": "kin-mcp", "args": [] } } }
```

### Muse

```bash
kin setup-muse-mcp
```

Muse reads `~/.config/muse/settings.json` (camelCase `mcpServers`; never add a
legacy `mcp_servers` key, which makes Muse drop every MCP server). Muse already
loads Claude Code and Codex personal rules, so `kin setup-agents-md --install --global`
covers its directives. Muse does not run Claude or Codex hooks, and Kindex does
not yet install Muse-native hooks. Or hand-edit:
```json
{ "mcpServers": { "kindex": { "type": "stdio", "command": "/opt/homebrew/bin/kin-mcp", "args": [], "mode": "optional" } } }
```

### OpenCode

```bash
kin setup-opencode-mcp
kin setup-opencode-hooks
kin setup-agents-md --install --global
```

Or hand-edit `~/.config/opencode/opencode.json`:
```json
{
  "$schema": "https://opencode.ai/config.json",
  "mcp": {
    "kindex": { "type": "local", "command": ["kin-mcp"], "enabled": true }
  }
}
```

OpenCode reads `AGENTS.md` natively, so install the MCP server and the shared `AGENTS.md` instructions together.
The OpenCode plugin supplies periodic supervisor advice on the primary user message. See [supervision and independent health](docs/supervisor-health.md) for configuration and notification setup.

### Cursor

```bash
kin setup-cursor-mcp
kin setup-cursor-hooks
kin setup-cursor-rules --install   # writes ~/.cursor/rules/kindex.mdc
```

Or hand-edit `~/.cursor/mcp.json`:
```json
{ "mcpServers": { "kindex": { "type": "stdio", "command": "kin-mcp" } } }
```

Cursor integration includes MCP, always-applied rules, and native supervisor hooks. The adapter has automated boundary coverage; authenticated Cursor model delivery and IDE activity discovery remain unverified. No Cursor account is needed to use Kindex with the other supported agents. See [supervision and independent health](docs/supervisor-health.md).

### Grok Build

```bash
kin setup-grok-mcp
kin setup-grok-hooks               # writes ~/.grok/hooks/kindex.json
kin setup-grok-rules --install     # writes ~/.grok/rules/kindex.md
```

Or hand-edit `~/.grok/config.toml`:
```toml
[mcp_servers.kindex]
command = "kin-mcp"
```

Checked against grok 1.0.122 in real headless runs. What to expect from it:

- Grok Build discards what a hook prints when a session starts or a prompt is
  sent, so the graph context arrives with the session's first tool call. A
  session that calls no tool gets the rules file and nothing else from Kindex.
- Grok Build also runs the hooks and loads the MCP servers it finds in the Claude
  and Cursor settings. Once `setup-grok-hooks` has run, Kindex's hooks for those
  clients stay silent inside Grok Build, so nothing is recorded or shown twice.
- A hook that fails or times out never blocks Grok Build.
- The hooks run `kin` directly and never load your shell profile. They get the
  environment Grok Build was started with, so an API key that Kindex needs has to
  be set there.

### Remote agents (HTTPS behind Cloudflare Access)

`kindex-remote` (extra `kindex[remote]`) serves your graph over streamable HTTP
to agents on other machines. It listens on loopback only; a Cloudflare Tunnel
publishes it and a Cloudflare Access application authenticates every caller:
Managed OAuth for interactive agents (Claude Code, Codex, claude.ai connectors)
and a service token for headless ones. The server also verifies the Access JWT
(`Cf-Access-Jwt-Assertion`: signature, audience, issuer) on every request.

```bash
kindex-remote --access-team-domain <team>.cloudflareaccess.com \
  --access-aud <application AUD tag> --public-host app.example.com --port 8767
```

Only graph tools are served (search, context, add/edit/learn/link, tasks, tags,
coordination, watches, ask). Tools that run commands, read host paths or ingest
from the host (reminders, ingest, modes, maintenance, Kinbase, `task_execute`)
are not, nor is `graph_stats`. `add` accepts only URL referents, task tools
refuse `project_path`, and `show` does not resolve saved sources. Tool calls run
one at a time on a worker thread, off the request loop.

The Access application needs Managed OAuth with dynamic client registration
enabled (and the client's callback URLs allowed) for interactive agents. Connect
one with `claude mcp add --transport http kindex https://app.example.com/mcp`
(OAuth opens a browser once); a headless client sends `CF-Access-Client-Id` and
`CF-Access-Client-Secret` headers instead.

## Why Kindex

### Context-aware by design
Five context tiers auto-select based on available tokens. When other plugins dump everything into context, Kindex gives you 200 tokens of executive summary or 4000 tokens of deep context — whatever fits. **Your plugin doesn't eat the context window.**

| Tier | Budget | Use Case |
|------|--------|----------|
| full | ~4000 tokens | Session start, deep work |
| abridged | ~1500 tokens | Mid-session reference |
| summarized | ~750 tokens | Quick orientation |
| executive | ~200 tokens | Post-compaction re-injection |
| index | ~100 tokens | Existence check only |

### Knowledge graph, not log file
Nodes have types, weights, domains, and audiences. Edges carry provenance and decay over time. The graph understands what matters — not just what was said.

### Operational guardrails
Constraints block deploys. Directives encode preferences. Watches flag attention items. Checkpoints run pre-flight. No other memory plugin has this.

### Answers from dated evidence
`kin ask` answers in one model call from dated evidence: the matching nodes in chronological order with today's date and your standing directives, trimmed to the messages that bear on the question, within a small budget for a single fact and a wider one for counts, lists, orderings, summaries and advice. Conversation facts and per-person profiles written by `kin digest` let it answer from a few thousand tokens, and relative dates in the evidence arrive already resolved. With `conversations.claims: true` in your config, `kin digest` records turn-level claims instead of per-conversation facts, each tied to the message it came from (its place in the conversation and its words); `kin digest --claims` converts conversations digested earlier. In a terminal the answer streams as it is written. The answer rules cover updated values, counts across conversations, date arithmetic and missing details. The defaults suit an agent asking about its own graph: today's date is the clock's (or `--as-of`), reasoning effort is `ask.effort` (medium), and a question that gets a version, name or date wrong is told what the record says. `ask.preset: benchmark` restores the configuration the published LoCoMo, LongMemEval-S and BEAM scores were measured with (`docs/benchmarks/`); pass each question's date with `--as-of` to reproduce them. A directive `kin digest` reads from an imported chat applies once you confirm it (`kin set-state <id> confirmed true`), and `conversations.profiles: true` also writes per-person profiles. `kin ingest conversations --directory DIR` stores chat transcripts without loss for it to search. The MCP `ask` tool returns the same dated evidence to the agent that called it (and drafts the answer itself with `answer=true`); `context(level="evidence")` returns it for a topic.

Claim revisions include source expiry, so changing or removing an expiry refreshes derived claims on the next requested claims backfill. Retraction also clears that conversation's claim revision, allowing an identical re-import to regenerate claims. Older revision keys refresh once on the next explicit `kin digest --claims`, including conversations without expiry; this can use the configured model budget. Claims remain off by default, and upgrading does not start a backfill.

### Team and org ready
`.kin` inheritance chains let a service repo inherit from a platform context, which inherits from an org voice. Private/team/org/public scoping with PII stripping on export. Enterprise-ready from day one.

## In Practice

A 162-file fantasy novel vault — characters, locations, magic systems, plot outlines — ingested in one pass. Cross-referenced by content mentions. Searched in milliseconds.

```
$ kin status
Nodes:     192
Edges:     11,802
Orphans:   3

$ time kin search "the Baker"
# Kindex: 10 results for "the Baker"

## [document] The Baker - Hessa's Profile and Message Broker System (w=0.70)
  → Thieves Guild, Five Marks, Thieves Guild Operations

## [person] Mia and The Baker (Hessa) -- Relationship (w=0.70)
  → Sebastian and Mia, Mia -- Motivations and Goals

0.142 total

$ kin graph stats
Nodes:      192
Edges:      11,802
Density:    0.3218
Components: 5
Avg degree: 122.94
```

192 nodes. 11,802 edges. 5 context tiers. Hybrid FTS5 + graph traversal in 142ms.

## Getting Agents to Actually Use It

Installing the MCP plugin gives the agent the tools. But agents won't use them proactively unless you tell them to. Kindex ships with recommended instruction blocks that turn passive tools into active habits. For the full agent playbook, see [docs/mcp-agent-guide.md](docs/mcp-agent-guide.md).

```bash
# Claude Code
kin setup-claude-md --install

# Codex (and OpenCode — both honor AGENTS.md)
kin setup-agents-md --install --global

# Gemini CLI
kin setup-gemini-md --install

# Google Antigravity
kin setup-antigravity-md --install

# Cursor — writes ~/.cursor/rules/kindex.mdc with alwaysApply: true
kin setup-cursor-rules --install

# Grok Build — writes ~/.grok/rules/kindex.md
kin setup-grok-rules --install
```

This adds session lifecycle rules (start/orient/during/segment/end), explicit capture triggers (discoveries, decisions, tasks, key files, notable outputs), and search-before-add discipline. The difference between "the agent has a knowledge graph" and "the agent actively maintains a knowledge graph" is this block.

For durable work, agents should use Kindex's persistent task and knowledge
surfaces rather than host-session-only task state. Use `task_add`, `task_list`,
and `task_done` for work that must survive the current conversation; search
before adding knowledge; prefer `edit` or `supersede` over duplicate nodes; and
treat tracked `.kin` files as shipped project state, not local cache.
If the host also exposes session-local task tools, use those only for temporary
planning; durable work belongs in Kindex.

For MCP clients in a repository, retain either project- or global-qualified
references when reads supply them, and pass them unchanged to follow-up tools.
In dual-graph sessions, use those qualified evidence IDs in `source_refs` when
a new node or task derives from existing knowledge. Ordinary single-store and
profile responses keep legacy raw IDs; `source_refs` does not accept those raw
IDs. Search again after restarting the MCP server because qualified reference
tokens are bound to its store selection. See [Profiles](#profiles) for read
scopes and write routing.

The Claude SessionStart hook (`kin setup-hooks`) and Codex hooks (`kin setup-codex-hooks`) reinforce these directives at the start of supported sessions with a "Session directives" block that reminds the agent to use kindex MCP tools throughout the session.

### What gets captured

With the directives active, the agent will:
- **Search** the graph before starting work and before adding nodes
- **Add** discoveries, decisions, key files, notable outputs, and new terms as they emerge
- **Link** related concepts when connections are found
- **Learn** from long files and outputs via bulk extraction
- **Tag** sessions to track work context across conversations
- **Remind** with actions for deferred tasks (shell commands or headless agent wakeups)

### Actionable Reminders

Reminders can carry shell commands, natural-language instructions, or a headless
agent wakeup. Codex, Claude, Antigravity, Cursor, OpenCode, Muse and Grok Build
can start or resume a turn using their documented CLI surfaces. Explicit session IDs and the
creation-time working directory are preserved. Codex can queue to the same
session after a recognized active-writer conflict; queue acceptance is not
execution confirmation. Other clients offer headless resume, not live injection.

Notifications default to an `output` channel writing to `/dev/null`, independently
of wakes. Set `reminders.output_destination` or `--destination` to an absolute
file/device path, `fd:N`, or an HTTP(S) POST endpoint. Output failures never trigger
terminal/system fallback. Existing explicit channel configurations remain valid.
See [notification routing](docs/notification-routing.md) for supported transports,
configuration, failure states, and migration guidance.

`remind_create` stores the reminder. A later `kin remind check`, `kin remind exec`,
`kin cron`, or installed `kin setup-cron` schedule must run it. No UI automation or
permission bypass is used. `last` is pinned when the reminder is created, never
resolved at firing time.

Hook-time reminder injection uses a scoped reminder board. When a client supplies a chat/session id (`conversation_id`, `chat_id`, `session_id`, `CLAUDE_SESSION_ID`, `CODEX_SESSION_ID`, `OPENCODE_SESSION_ID`, `CURSOR_SESSION_ID`, etc.), Kindex injects only reminders scoped to that id plus reminders explicitly marked `--scope global`. Legacy unscoped reminders still work for manual `kin prompt-check`, daemon checks, and notifications, but they are not injected into an identified chat by default.

```bash
# Kill a cloud instance in 1 hour (but download results first)
kin remind create "Kill vast.ai instance" --at "in 1 hour" \
  --action "vastai destroy instance 12345" \
  --instructions "Download results from /workspace/ before killing"

# Wake a headless Codex or OpenCode turn when due
kin remind create "Continue rollout check" --at "in 10 minutes" \
  --wake codex --session last --cwd "$PWD" \
  --instructions "Check the rollout and fix any new failures."
kin remind create "Continue OpenCode build" --at "in 10 minutes" \
  --wake opencode --session last --cwd "$PWD" --wake-agent build \
  --instructions "Continue the build triage."

# Chat-scoped or intentionally global hook-visible reminders
kin remind create "Deploy checklist" --at "tomorrow 9am" \
  --conversation-id "$CLAUDE_SESSION_ID" --attention-trigger deploy
kin remind create "Monthly billing review" --at "next Monday 9am" --scope global

# Manual trigger
kin remind exec --reminder-id <id>
```

### Dream — Knowledge Consolidation

Kindex can run fuzzy deduplication, auto-apply high-confidence pending suggestions, and stage bounded domain-link proposals for review. Resolved fuzzy matches are not recreated. The pending domain-review queue is capped per graph (`reminders.dream_max_domain_link_suggestions`, 50 by default), proposals are round-robin across domains, and rejected pairs stay rejected. The setting lives under `reminders` because scheduled and Stop-hook Dream runs use the reminder/maintenance configuration. Shared domains are never materialized directly as semantic edges. Like memory consolidation during sleep — replay important paths and prune noise without turning tags into topology.

```bash
# See exact merge and domain-link proposals (no changes)
kin dream --dry-run

# Run full consolidation
kin dream

# Fast path: dedup + suggestions only
kin dream --lightweight

# Include LLM-powered cluster summarisation
kin dream --deep

# Fork and return immediately; repeated detached starts are throttled
kin dream --detach --lightweight
```

Default triggers are manual CLI, periodic cron (step 11 of `kin cron`), and a throttled detached Stop hook. File locking prevents concurrent cycles, and `reminders.dream_min_interval` prevents hooks or cron from relaunching dream repeatedly after a recent start. Set `reminders.dream_on_stop_enabled: false` to disable Stop-time detached dream while leaving manual and cron dream available.

### Conversation Modes

Modes are reusable conversation-priming artifacts that induce a processing mode in an AI session. Based on research showing that induced understanding outperforms direct instruction by 5.4x, and that 15 tokens of mode-setting capture 98.8% of achievable priming benefit.

Five built-in modes: `collaborate`, `code`, `create`, `research`, `chat`. Create custom modes from any session and export them for team sharing (PII-free).

```bash
# Seed default modes
kin mode seed

# Activate a mode — outputs the priming artifact
kin mode activate collaborate

# Create a custom mode
kin mode create debug-session \
  --primer "We're hunting a bug. Precision over speed..." \
  --boundary "Show your reasoning chain. Name assumptions." \
  --permissions "Speculate about root causes freely."

# Export for team sharing (PII-stripped)
kin mode export collaborate > collaborate.json

# Import a teammate's mode
kin mode import their-mode.json
```

Modes are not instructions — they're state inductions. A primer establishes *how to think*, a boundary defines *what quality means*, and permissions state *what's allowed*. The AI shifts processing mode rather than following a checklist.

## Quick Start

```bash
# Add knowledge (with optional tags)
kin add "Stigmergy is coordination through environmental traces" --tags biology,coordination

# Search with hybrid FTS5 + graph traversal
kin search stigmergy
kin search coordination --tags biology   # filter results by tag

# Ask questions (with automatic classification)
kin ask "How does weight decay work?"

# Get context for AI injection
kin context --topic stigmergy --level full

# List and filter by tags
kin list --tags python,ml              # nodes tagged with both
kin list --type concept --tags ai      # combine type and tag filters

# Track operational rules
kin add "Never break the API contract" --type constraint --trigger pre-deploy --action block

# Check status before deploy
kin status --trigger pre-deploy

# Ingest from all sources
kin ingest all

# Session tags — named work context handles
kin tag start auth-refactor --focus "OAuth2 flow" --remaining "tokens,tests"
kin tag segment auth-refactor --focus "Token storage" --summary "Flow design done"
kin tag pause auth-refactor --summary "Waiting for review"
kin tag resume auth-refactor   # reactivate and render admission-controlled context
kin tag end auth-refactor --summary "All done"

# After 60 days, `kin cron` step 8 (or `kin archive run`) moves completed,
# unlinked session tags from the fast graph (the live database) into the slow
# archive (separate SQLite files searched explicitly). Active, paused, and
# artifact-linked sessions stay in the fast graph.
kin archive run
kin archive list  # warns if an interrupted move left an ID in both stores
kin archive search auth-refactor
kin archive restore <session-node-id>

# Reminders — never forget, never nag
kin remind create "standup" --at "every weekday at 9am" --priority high
kin remind create "reply to Kevin" --at "in 30 minutes" --priority urgent
kin remind list
kin remind snooze --reminder-id <id> --duration 1h
kin remind done --reminder-id <id>
```

## Trust, Capture Review, and Bounded Resume

Kindex keeps automatic extraction separate from durable knowledge. The
pre-compact hook stages review candidates; it does not create graph nodes or
edges. Inspect and resolve candidates explicitly:

```bash
kin candidate list --status pending
kin candidate show <candidate-id>                 # exact untrusted payload + freshness token
kin candidate accept <candidate-id> \
  --review-token <token> --by "reviewer" --method "manual-review"
kin candidate reject <candidate-id> --by "reviewer" --code not_relevant
kin candidate prune                               # expire candidates whose TTL elapsed
kin candidate erase <candidate-id>                # remove any candidate or receipt
```

The review token detects changes between show and accept. It is not
authentication, authorization, or proof of reviewer identity. Candidate source
text is retained only as a SHA-256 digest, and accepted, rejected, or expired
candidates are reduced to minimal receipts. Human candidate output is visibly
delimited because its content is untrusted.

Use [`kin candidate replay` or full MCP `candidate_replay`](docs/human-guide.md#replay-a-proposed-correction-without-promoting-it)
to compare a pending proposal with one exact target and selected evidence.
Replay records no use. Its receipt cannot approve the proposal.

Verification is also explicit and records asserted local audit text:

```bash
kin verify <node-id> --by "reviewer" --method "source-check" \
  --valid-at 2026-08-18T12:00:00Z
kin invalidate <node-id> --by "reviewer" --code superseded \
  --at 2026-09-01T00:00:00Z

# Ordinary search/context remain legacy-compatible recall.
kin search deployment
kin search deployment --trusted-only
kin context --topic deployment --trusted-only
```

Trusted-only search/context and `kin tag resume` admit only active, explicitly
verified, currently valid, non-contradicted knowledge. Resume output includes an
authority warning and machine-reason omission counts. Its legacy `--tokens`
option is an exact UTF-8 byte budget by default; direct library callers can pass
a provider's exact token counter when they require a provider-token guarantee.
Non-positive resume budgets return no output.

### Referent Binding and Verifiable Staleness

A node can bind the external thing its claim describes — a file, URL, or repo
state — with a content digest and two clocks: `asserted_at` (when the claim was
made) and `true_of` (when the referent was observed in the digested state).
Staleness then stops being a heuristic and becomes a measurement:

```bash
# Bind at capture time (file paths are hashed now; binding implies direct
# creation, so the exact claim text is what gets bound)
kin add "The parser in src/parse.py handles escapes" --referent src/parse.py

# Re-hash every bound claim; a moved or missing referent demotes the node
# from trusted recall and lists it as a re-verification candidate
kin stale

# After confirming a claim still holds for the new state, rebind it
# (true_of moves to now; the claim is never re-dated)
kin stale --rebind <node-id>
```

Detection never deletes or rewrites content: a stale claim stays recallable,
visibly marked `[stale-referent]` in search and context output, and drops out
of `--trusted-only` projections until re-verified. URL and repo-scope bindings
are recorded with explicit digests (`--referent-digest`) and surfaced but never
auto-fetched.

Kindex also snapshots the SQLite store (rotating, ten per database) before any
automated destructive merge, so a false `graph_merge` or dream-cycle merge is
recoverable — see the human guide's restore section.

Automatic candidates expire after seven days by default. Configure a positive
retention period in global or project config:

```yaml
capture:
  candidate_ttl_days: 7
```

### Grounded Retrieval — When the Graph Knows Nothing

Vector search returns the nearest neighbours for *any* query, however
unrelated. Without a floor a near-null question still pulls real nodes into an
agent's context, and the graph can never say "I don't know."

Kindex calibrates a similarity floor against your own corpus and reports a
verdict with every result set:

```bash
# Measure the null-query similarity distribution and record the floor
kin embed calibrate

# Inspect the current record without recalibrating
kin embed calibrate --show
```

The floor is never a config value. It is an immutable, versioned record keyed
by `provider:model` that carries the corpus it was measured against — node
count, embedding count, sample size, timestamp — so a floor calibrated when 2%
of your graph was embedded is *detected* as stale rather than silently trusted.
Config holds only the policy:

```yaml
grounding:
  enabled: true
  enforce: false          # shadow mode: report the verdict, drop nothing
  floor_percentile: 95.0
  weak_margin: 1.15
  recalibrate_coverage_delta: 0.25
```

Verdicts are `grounded`, `weak`, `ungrounded`, and `uncalibrated` — the last
kept deliberately distinct, because "we have no yardstick" is a different fact
from "we measured and found nothing."

**Shadow mode is the default on purpose.** Enforcing turns a visible,
self-correcting problem (irrelevant results in context) into a silent one (an
agent proceeding without knowledge that was actually there). Run it in shadow
first, see what it *would* have dropped, then set `enforce: true`.

### Multi-Hop Reach

Graph expansion honours `--hops`, with per-hop score decay and a mandatory
beam. The beam's ordering is total and stable, so traversal is reproducible:
adding an edge elsewhere in a hub's neighbourhood cannot silently change what a
query returns.

```yaml
ranking:
  hop_decay: 0.5      # a 2-hop neighbour cannot outrank a 1-hop one
  graph_beam: 200     # required — real graphs have 800+ fan-out hubs
```

### Extraction Engines

Extraction is an **input**, never an authority. Engine output lands in the
`capture_candidates` quarantine and never writes nodes or edges directly.

```bash
# Which engines are available here
kin extract engines

# Score them against your own corpus
kin extract eval --engines keyword,llm --limit 200
```

The gate is two-part: grounding precision is a floor (don't invent), title
recall is the discriminator (actually find what a curator would record). Either
alone is gameable — an engine that only copies verbatim scores perfect
grounding while finding nothing.

An optional LLM-free deterministic engine is available behind an extra:

```bash
pip install 'kindex[talon]'   # ~2.5 GB — never a core dependency
```

It is excluded from `kindex[all]` by design, and degrades to keyword extraction
with a warning when absent. Measure it with `kin extract eval` before enabling
it; an engine that cannot beat regexes on your corpus has not earned the
install size.

## Editing & Superseding

Knowledge changes. Kindex edits are policy-aware: each node type has a mutability class that says how its content may change, so facts stay correctable while history-bearing records stay append-only.

| Class | Node types | What's allowed |
|-------|-----------|----------------|
| `editable` | concept, document, artifact, skill, person, project, question | Full in-place edit: title, content, append, tags, intent, expires |
| `additive` | decision, constraint, directive, checkpoint, watch | History matters — append and expires only; use `supersede` to replace |
| `managed` | task, session, coordination | Refused — use the dedicated `task`/`tag`/`coord` commands |

```bash
# In-place edit (editable types) — accepts node id or exact title
kin edit oauth-flow --title "OAuth2 + OIDC flow" --add-tags auth,oidc

# Additive types only grow: append a dated addendum
kin edit deploy-constraint --append "Clarified: applies to staging too"

# Give any node an expiry — expired nodes stop surfacing and get archived
kin edit conference-notes --expires 2026-09-01

# Replace with history: new node + supersedes edge, old node marked superseded
kin supersede old-decision "We now use OIDC trusted publishing" --reason "tokens deprecated"
```

Every edit logs per-field value diffs to the activity log, and `kin changelog` renders them:

```
## Edited (1 nodes)
  2026-06-11  [concept] OAuth2 + OIDC flow
      title: OAuth2 flow -> OAuth2 + OIDC flow
```

Edits re-embed the node for vector search, protect reserved operational state (locks, claims, coordination messages), and refuse to modify a node another agent has locked unless you pass `--force`. The per-type class can be overridden in config with `edit_policy: {document: additive}` if your team wants stricter history.

## Canonical projects and work in progress

Ordinary primary Git checkouts keep their existing indexing behavior. Linked Git
worktrees (including subdirectories) are always WIP and cannot be established.
Factory's independent task clones use a root `.kindex-no-index` presence
marker; they and all descendants are also always WIP. Factory creates it at run
and author roots before the first Kindex use, retains it through archive/restore,
and excludes it from accepted snapshots. Any present marker blocks indexing,
regardless of content. Both lexical and resolved ancestry are checked, so
symlink aliases cannot escape a marked tree or import one indirectly. Do not
merge the marker into the canonical checkout.

WIP preserves local tasks, queries, writes and generated `.kin` artifacts. Automatic
project/session discovery does not promote that workspace into another graph;
paid background embedding, attention and reinforcement queues stay pending. Merge
accepted artifacts into the canonical checkout before indexing them there. Merely
opening a store or recording it in the discovery registry is not a promotion.

Inspect or explicitly pause an ordinary checkout; explicitly establish non-Git
projects or bind a canonical project to a particular graph directory:

```bash
kin project status --project-path /path/to/canonical-checkout
kin project wip --project-path /path/to/canonical-checkout
kin project establish --project-path /path/to/canonical-checkout
kin project establish --project-path /path/to/project --data-dir /path/to/graph
```

These commands only record a decision; they do not ingest, import, embed, open a
DB or change the scheduler. Explicit decisions live in
`$XDG_STATE_HOME/kindex/project-knowledge.json` (default
`~/.local/state/kindex/project-knowledge.json`) and apply to an exact resolved root.
Explicit establishment binds paid maintenance to the selected graph directory.
It cannot override a linked worktree or transient marker. Paths without Git
identity or an explicit decision default to WIP. Copied `.kin/config`, names,
profile roots and historical discovery entries do not establish such projects.

Migration is non-destructive: no nodes, vectors, queues, files or registrations
are deleted. Ordinary main checkouts continue indexing without new approval.
Existing linked worktrees are excluded immediately; **existing independent Factory
clones need their transient marker backfilled from Factory's run records**. Kindex
cannot distinguish an unmarked independent clone from a canonical checkout by Git
structure alone. Do not classify them by folder-name guesses. Local graph access,
reminders and housekeeping remain available; missing registered directories are
not serviced. This change does not reclaim disk space.

Automatic transcript discovery requires a known canonical/established working
directory. A recorded cwd is authoritative; it never falls back around an
exclusion. Without cwd, Claude's encoded directory is resolved against existing
paths under configured project/profile roots; only one verified eligible match
can be ingested. Ambiguous encodings, unclassified non-Git directories, entirely
deleted/moved checkouts without surviving classification, and otherwise unknown
origins are **deferred**, not treated as canonical. A missing child under a
surviving canonical checkout still inherits its classification. These are
intentional compatibility restrictions needed to avoid assuming that deleted
worktrees were canonical; historical provenance cannot always be reconstructed.

Transcripts are never modified or deleted by deferral. `kin status --json` lists
local source paths, recorded cwd/encoded directory, and reasons; ordinary status,
ingest CLI and cron results show the outstanding count. Restore a verified
canonical path or explicitly establish an ordinary project, then rescan the
unchanged transcripts (`kin ingest sessions --limit N`, using a large enough
limit to include older files; watch's modification-time filter still applies);
unknown records are re-evaluated and clear when
eligible. Previously verified canonical attribution is retained for the exact
observed transcript digest if its checkout later disappears; changed bytes need
fresh provenance. Deferring a changed version preserves the last verified
evidence, so restoring those exact bytes can recover eligibility. Current
source/workspace exclusions always take precedence. Refusing a configured
source/discovery alias is a recoverable scope deferral; it does not relabel the
canonical transcript itself as transient. A transcript observed in a transient workspace remains
excluded even after that workspace disappears. Accepted task artifacts must be
merged into the canonical project, not reclassified as canonical session history.
Attribution records live only in the selected local graph; moving a transcript
or losing that graph can lose the recorded evidence. They contain no transcript
body. Revocation takes effect at the
next eligibility check, not during an already-running provider call. Re-establishing
a canonical checkout allows its existing queue to resume, so inspect it first.
Existing profile/global content and queues are not retroactively reclassified or
deleted. Explicit `kin embed` indexing/enqueue/drain/reindex commands and ingest
adapters also refuse transient source or target workspaces. Scans of canonical
directories skip transient descendants without retiring their existing records.
Query embeddings, search, local capture, and artifact generation (`kin index`,
code-map export) remain available. Existing review/import workflows decide which
merged artifacts become knowledge; this change does not infer acceptance or
publish task-local knowledge.

For content embedding implementations, the shared guard is
`kindex.project_store.content_indexing_refusal(config, source_paths=())`. It returns
a refusal message or `None`, checking the graph's `data_path`, the selected
`_project_path` (including graphs stored elsewhere), and optional explicit input
paths. Call it before content embedding or index persistence. Do not apply it to
query embedding or local capture/export paths. Document embedding, direct vector
upserts, reindexing and queue drains use this guard too; a cached result cannot
bypass it. A workspace excluded during a running request may incur that request's
cost, but its result is not published and later groups are not requested. Local
queue entries and checkpoints remain intact for explicit review; no completion
or establishment action promotes a worktree.

## Profiles

One machine, multiple sequestered graphs. Profiles map names to separate data directories so work and personal knowledge never mix — different DBs, different embeddings, different everything.

```yaml
# ~/.config/kindex/kin.yaml
profiles:
  work:
    data_dir: ~/.kindex-work
    roots: [~/Work]
  personal:
    data_dir: ~/.kindex
    roots: [~/src, ~/notes]
default_profile: personal
```

Resolution order (first match wins):

1. `--profile <name>` flag
2. `KIN_PROFILE` environment variable
3. `profile:` key from the project's `.kin/config` chain
4. Longest-prefix match of the current directory against profile `roots`
5. `default_profile`
6. Legacy single graph — no profiles configured means nothing changes

Hooks and the MCP server open no graph by rule 6 when a profile has one too, until
you save a default (see
[Upgrading from 0.57.0 and earlier](#upgrading-from-0570-and-earlier)). If the
only graph there is belongs to a profile without `roots`, they use that one.

```bash
kin profile list                 # configured profiles + file-level stats
kin profile which                # which profile this invocation resolves to
# Two-step adoption: first register your existing graph as the default...
kin profile create personal --data-dir ~/.kindex --roots ~/src,~/notes --default
# ...then add the sequestered one
kin profile create work --data-dir ~/.kindex-work --roots ~/Work
kin status                       # shows: Profile: work (via roots)
```

Register the existing legacy graph (usually `~/.kindex`) as the default profile *before* creating others: once a default profile exists, sessions outside all roots route to it, and an unregistered legacy graph stops receiving cron maintenance (`kin profile create` warns when this would happen).

**Stamp guard.** Each profile's database is stamped with its profile name on first open. Opening a stamped database under a different profile raises an error instead of silently mixing graphs — a wrong `--data-dir` can't cross-contaminate.

**MCP note.** The MCP server binds its profile once at process start and keeps it for the process lifetime. To switch profiles for an agent, restart its MCP server (or run a second server with `KIN_PROFILE` set in its environment).

Without an active profile or explicit store selection, a present repository-local
`.kin/local` store becomes the selected graph. Auto reads include that selected
graph and the configured user graph. `search`, `task_list`,
`context`, `ask`, `prime`, `list_nodes`, `status`, `suggest`, `graph_stats`,
`graph_heal`, `changelog`, `watch_list`, and `orient` accept
`graph="auto"|"project"|"global"`. Auto consults both allowed stores; project
reads only the selected store, including when the user graph is unavailable;
global reads only the configured user store. The fixed `kindex://status`,
`kindex://recent`, and `kindex://orphans` resources use auto scope. An explicit
profile remains a single-store boundary and refuses global scope.

Dual-graph results carry `project:<session>:<id>` or
`global:<session>:<id>` references. Ordinary single-store/profile reads retain
raw IDs for legacy compatibility.
Keep the full reference for `show`, edits, links, task mutations, and watch
resolution. The session token binds it to one MCP store selection; stale
references fail after a restart or graph change. Each graph's hybrid search
keeps its own ranking, and results from both are interleaved by reciprocal
rank. A merged rank is not a calibrated relevance score across databases.
Diagnostics show separate graph sections because edges and components do not
cross stores.

Source-free `add`, `learn`, `task_add`, and `watch_add` write to the selected
store (the project graph when presence selects it). Set `graph="global"` for
an explicit outer write in a dual-graph session, or pass current
graph-qualified evidence IDs in `source_refs` to route a derived
write: any global source routes mixed project/global evidence to the user
graph. `source_refs` never accepts bare IDs. `link_to` may accept a bare title
or ID only when it resolves unambiguously; mixed-store links are refused
before creation, and Kindex never creates cross-store edges. A contextual
`task_add` routed to the user graph inherits the bound selected project path
when `project_path` is omitted, so default `task_list` can find it. An explicit
project path wins; `scope="global"` remains globally visible without inferred
project association. Coordination, modes, session tags, and other selected-only
operational tools do not gain a global mutation mode. Repository and branch
names are relevance context, not authority to write another worktree's graph.

Repository `edit_policy` applies only when the selected store is that
repository's own canonical `.kin/local` or declared local store. Explicit
profiles and user/global stores keep the user's edit policy, even when their
data directory happens to be inside the repository tree.

These references are deliberately session scoped, not durable graph identifiers. Broader graph discovery would need a persistent database identity and a binding to its configured global location or live worktree. A repository identity can group related worktrees for retrieval, while the branch and checkout path describe relevance. A removed worktree does not authorize another checkout to write to its graph; rebuilding tracked files with `git archive` does not recover its untracked `.kin/local` database.

`kin cron` runs one maintenance pass per profile and routes session ingestion by roots — sessions whose cwd falls under a profile's roots land in that profile's graph; the default profile takes the unmatched remainder. With no `default_profile`, a final legacy-remainder pass ingests the unmatched sessions into the legacy graph and keeps its maintenance (reminders, decay, dream) running. `kin cron --profile X` pins a single pass and keeps routing active — it only ingests the sessions X owns; a bare `--data-dir` with no resolved profile runs a legacy take-everything pass on exactly that directory. Routing also applies to `kin ingest sessions|codex-sessions`, the MCP `ingest` tool, and `kin watch`. An explicit `--data-dir` that overrides a profile's data_dir never stamps an unstamped database with the active profile.

## Collab

Multiple agents working the same graph can coordinate through conversations with members, read cursors, shared resources, advisory locks, and standing inject messages.

```bash
# Join a conversation as a member — members get unread tracking
kin coord join payments-refactor

# Attach a shared resource so members see who holds what
kin coord attach payments-refactor invoice-schema

# Advisory locks: signal "I'm working on this" — edits refuse foreign locks
kin lock invoice-schema --ttl 60 --note "migrating columns"
kin unlock invoice-schema

# Targeted message — only alice sees it as unread-for-her
kin coord post payments-refactor "schema branch is yours" --to alice@mbp

# Standing inject message — pushed into members' context until cleared or expired
kin coord inject payments-refactor set "Don't touch the invoice schema until migration lands"
kin coord inject payments-refactor clear

# Only the creator or a member may end it; --force acts as the operator
kin coord end payments-refactor --summary "migration landed"
```

Standing messages expire with the conversation's TTL, and no TTL exceeds 7 days. A member clears only their own standing messages; the creator may clear any.

**Agent identity** resolves as `KIN_AGENT_ID` env > `agent_id` in config > `user@shorthost`. `kin whoami` shows both the user and the resolved agent id. Locks, claims, cursors, and message targeting all key off this identity.

Members see their collabs in the session-start prime block:

```
### Active collabs
- **payments-refactor** — 2 unread (focus: Extract billing service)
  COLLAB MSG: Don't touch the invoice schema until migration lands (from alice@mbp)
  Locked: invoice-schema (held by alice@mbp)
  Check the collab: coord_read payments-refactor
```

New targeted/broadcast messages and standing injects also surface mid-session through the prompt hook (with a cooldown so they don't nag). Display is configurable:

```yaml
agent_id: jeremy-laptop        # optional; default user@shorthost
collab:
  enabled: true
  display: full                # full | minimal (one line per collab) | quiet (no prime block)
  prompt_cooldown_minutes: 10  # mid-session injection cooldown
```

Locks are advisory and expire — an expired lock never blocks anyone, and the cron pass sweeps stale locks, conversations, and task claims.

## .kin/ Directory & Inheritance

Projects use `.kin/` directories that encode their communication style, engineering standards, and values. Teams inherit from orgs. Repos inherit from teams. The knowledge graph carries the voice forward.

```
~/.kindex/voices/acme.kin             # Org voice (downloadable, public)
    ^
    |  inherits
~/src/platform/.kin/config           # Platform team context
    ^
    |  inherits
~/src/payments-service/.kin/config   # Service-specific context
```

```yaml
# payments-service/.kin/config
name: payments-service
audience: team
domains: [payments, python]
inherits:
  - ../platform/.kin/config
work_policy:
  require_active_tag: true
  linear:
    enabled: true        # opt-in; personal repos leave this false/absent
    require_issue: true
    team: ENG
  git:
    block_commit_without_tag: true
    block_commit_without_linear: true
```

The `.kin/` directory is the standard location for all kindex project artifacts:
- `.kin/config` — project metadata (voice, domains, audience, inheritance)
- `.kin/index.json` — graph snapshot for git tracking
- `.kin/code-map.json` — repo-relative code map generated by `kin export code-map`
- `.kin/.gitignore` — ignores local-only runtime state under `.kin/local`, `.kin/cache`, `.kin/tmp`, and `.kin/private`

These files are meant to ship with the code. Do not ignore the whole `.kin/`
directory in project `.gitignore`; ignore only local/private subdirectories.
Kindex resolves project config from `--project-path`, then `KIN_PROJECT_PATH`,
then `KIN_PROJECT`, the git worktree root, then the current directory. User
config still lives in `~/.config/kindex/kin.yaml` and deep-merges below project
config, so user preferences remain local while the repo's work contract travels
with the repo.
Store selection is ordered: an explicit `--project-path`, `KIN_PROJECT_PATH`,
or `KIN_PROJECT`; then a present `.kin/local` store; then configured
`data_dir`; then `~/.kindex`. A tracked or symlinked selected local store is
refused explicitly rather than silently falling back to another store.
Generated `.kin/` snapshots use canonical, id-keyed ordering and omit volatile
timestamps so repeated exports of unchanged source do not churn Git diffs.
Concurrent branches merge them without manual conflicts via a structured merge
driver that `kin index` registers automatically on first run (or `kin setup-merge`
to (re)install it in a fresh clone). `.kin/index.json` is then unioned by node id
(newer `updated_at` wins) and `.kin/code-map.json` by node/edge/layer — lossless
across machines (regenerating from one machine's local DB would drop the other
branch's nodes), with output byte-identical to a fresh `kin index`. `kin merge-kin`
is the driver git invokes; repos without it registered fall back to git's default
merge. Never hand-resolve a generated `.kin` snapshot.
Tracked `.kin` artifacts must be self-contained and machine-portable: code-map
paths are repo-relative POSIX paths, and task/report metadata must not point at
`$HOME`, `/Users/...`, `/tmp/...`, or another developer-local filesystem
location. If a scanner report is needed as evidence for future work, ship a
repo-local subset or a durable shared artifact rather than a local pointer.

`kin export code-map` is different from the normal graph export: it projects
current code structure into a small dashboard- and agent-friendly graph of
files, classes, functions, layers, and code dependencies. Use it when a tool
needs the repo's code shape, not the full Kindex knowledge graph.

| Export | Contains | Use case |
| --- | --- | --- |
| `kin export` | Audience-scoped Kindex nodes, edges, provenance, and graph metadata | Backup, exchange, or graph-level tooling |
| `kin export code-map` | Current repo code structure, code dependencies, layers, and repo-relative file paths | Dashboards, code navigation, and agent tooling |

For code-map output, `src/file.py` is portable; `/Users/alice/repo/src/file.py`
and `C:\repo\src\file.py` are not.

Code-map path requirements:
- Output always uses repo-relative POSIX paths, even when the source machine is
  Windows.
- Absolute provenance is normalized only when it resolves inside the requested
  repo root.
- Outside-root, malformed, or unresolved paths are omitted with a safe warning
  rather than leaked into the artifact.
- Archived nodes are excluded by default because the tracked artifact describes
  current code; API callers can opt into `include_archived=True` for historical
  analysis.

The payments service gets Acme's voice principles, the platform's engineering standards, AND its own domain context. Local values override ancestors. Lists merge with dedup. Parent directories auto-walk when no explicit `inherits` is set.

Old-style `.kin` files (plain YAML) are auto-upgraded to `.kin/config` on first access.

See [examples/kin-voices/](examples/kin-voices/) for ready-to-use voice templates.

## Architecture

```
SQLite + FTS5          <- primary store and full-text search
  nodes: id, title, content, type, weight, audience, domains, extra
  edges: from_id, to_id, type, weight, provenance
  fts5:  content synced via triggers

Retrieval pipeline:
  FTS5 BM25 --+
  Graph BFS --+-- RRF merge -- tier formatter -- context block
  (vectors) --+                   |
      |                   full | abridged | summarized | executive | index
      |
  Embedding providers (configurable):
      voyage-context-4 (contextual chunks) | openai | gemini | local

kin ask (answer.py), configured under `ask:`:
  classify   the question's kind, from its wording          (ask.plan: an LLM planner instead)
  retrieve   hybrid_search, one per named part, rank fusion (ask.top_k = 60)
  assemble   dated, oldest first, excerpted + directives    (ask.context_tokens = 5000,
                                                              ask.wide_context_tokens = 8000, ask.excerpt)
  answer     one call, the rules for that kind              (ask.effort = medium, ask.rules, ask.samples)
  preset     agent (default) | benchmark                     (ask.preset: the published scores' configuration)

Reminders:
  reminders table (SQLite)    <- separate from knowledge graph
  Time parsing:  dateparser (NL) + dateutil.rrule (recurrence) + cronsim (cron)
  Channels:      system (macOS) | slack | email | claude (hook) | terminal
  Daemon:        launchd/cron adaptive interval -> check due -> notify -> auto-snooze
  Scheduling:    adaptive tiers (>7d=daily, >1d=hourly, >1h=10min, <1h=5min, none=disabled)
  Actions:       shell commands | claude -p | codex exec | opencode run
  Stop guard:    blocks session exit when actionable reminders pending

Dream (kin dream):
  Modes:         lightweight (<5s) | full (non-LLM) | deep (claude -p clusters)
  Triggers:      CLI | cron step 11 | throttled Stop-time detach
  Dedup:         difflib.SequenceMatcher, 4-char title bucketing, 0.95 merge / 0.85 suggest
  Consolidation: suggestion auto-apply, bounded domain proposals, cluster summarisation
  Safety:        no tag-derived edges, overlap dedup, fcntl.flock, protected types

Three integration paths:
  MCP plugin --> Claude calls tools natively (search, add, learn, remind, ...)
  CLI hooks  --> SessionStart / PreCompact / Stop lifecycle events
  Adapters   --> Entry-point discovery for custom ingestion sources
  Code       --> ctags + cscope + tree-sitter structural analysis
```

### Node Types

**Knowledge**: concept, document, session, person, project, decision, question, artifact, skill

### Code Intelligence

Ingest repository structure with `kin ingest code --directory .`:

- **Module nodes** (artifact) — one per source file with structural summary: classes, public functions, signatures, imports
- **Symbol nodes** (concept) — one per class/interface/type with method signatures
- **Edges** — imports (`depends_on`), inheritance (`implements`), containment (`context_of`), call graph (`relates_to`)
- **Three extraction tiers** — ctags (100+ languages), cscope (C/C++ cross-refs), tree-sitter (AST call graphs)
- **Resilient fallback** — unsupported or untagged files still become module nodes; available tree-sitter parsers can still enrich those modules, with fallback provenance retained in metadata
- **Incremental** — file hashing skips unchanged files on re-ingest
- **Unity projects (opt-in)** — `--unity` (or `code_ingest: {unity: true}` in `.kin/config`) indexes serialized assets (`.unity`, `.prefab`, `.asset`, `.mat`, `.controller`, `.anim`), sniffs text-vs-binary serialization, and attaches each asset's `.meta` GUID so models can resolve GUID-based references; `code_ingest.include_extensions` maps further extensions (e.g. `.shader: Unity Shader`)
- **Project excludes** — `code_ingest.exclude` in `.kin/config` lists fnmatch globs to leave out, on top of the built-in excludes (`tests/*`, `vendor/*`, `node_modules/*`, Unity's `Library/*`, and the rest). Patterns match each file's path relative to the git repository root, so `client/Assets/Licensed/*` names the same files whether you ingest the root or `client/`; outside a repository they are relative to the ingested directory. `*` crosses `/`, so `*.mat` matches at any depth. The next full ingest retires the nodes of files a new pattern covers, the same way it retires deleted files, and leaves anything you archived by hand alone:

  ```yaml
  code_ingest:
    unity: true
    exclude:
      - "client/Assets/Licensed/*"
      - "*.mat"
      - "*.prefab"
  ```

Code structure lives in the same graph as your decisions, watches, and constraints. Search finds both what calls a function and what broke last time someone changed it.

**Operational**: constraint (invariants), directive (soft rules), checkpoint (pre-flight), watch (attention flags)

## CLI Reference (80+ commands)

### Core
| Command | Description |
|---------|-------------|
| `kin search <query>` | Hybrid FTS5 + graph search with RRF merging (--tags, --mine, --trusted-only) |
| `kin context` | Formatted context block for AI injection (--level, --tokens, --trusted-only) |
| `kin add <text>` | Quick capture with auto-extraction and linking (--tags, --type) |
| `kin show <id>` | Full node details with edges, provenance, and state |
| `kin list` | List nodes (--type, --status, --tags, --audience, --mine, --limit) |
| `kin ask <question>` | Planned searches + an answer from dated evidence (`--as-of` sets today's date); search results without an LLM |

### Knowledge Management
| Command | Description |
|---------|-------------|
| `kin learn` | Extract knowledge from sessions and inbox |
| `kin link <a> <b>` | Create weighted edge between nodes |
| `kin edit <id>` | Policy-aware in-place edit (--title, --content, --append, --add-tags, --expires) |
| `kin supersede <id> <text>` | Replace a node with a new one, preserving history (--reason) |
| `kin alias <id> [add\|remove\|list]` | Manage AKA/synonyms for a node |
| `kin register <id> <path>` | Associate a file path with a node |
| `kin orphans` | Semantic nodes with no semantic connections (sessions excluded) |
| `kin trail <id>` | Temporal history and provenance chain |
| `kin decay` | Apply weight decay to stale nodes/edges |
| `kin recent` | Recently active nodes |
| `kin tag [action]` | Session tags: start, update, segment, pause, end, resume, list, show |
| `kin archive [action]` | Search, restore, or run the reversible slow-graph archive |
| `kin candidate [action]` | Quarantined capture review: list, show, accept, reject, prune, erase |
| `kin verify <node>` | Assert verification and optional RFC 3339 valid interval |
| `kin invalidate <node>` | Record asserted invalidation actor, code, and exclusive end time |
| `kin stale` | Re-hash referent-bound nodes; demote stale ones from trusted recall (--rebind) |
| `kin remind [action]` | Reminders: create, list, show, snooze, done, cancel, check, exec |
| `kin mode [action]` | Conversation modes: activate, list, show, create, export, import, seed |

### Graph Analytics
| Command | Description |
|---------|-------------|
| `kin graph [mode]` | Dashboard: stats, centrality, communities, bridges, trailheads |
| `kin suggest` | Bridge opportunity suggestions (--accept, --reject) |
| `kin skills [person]` | Skill profile and expertise for a person |
| `kin embed` | Index nodes for vector similarity search |
| `kin embed plan/enqueue/reindex/drain/status` | Scoped embedding maintenance for full or gradual reindexing |
| `kin embed rebuild` | Explicitly confirmed, backed-up replacement of all derived vectors |

`embedding.provider: voyage` uses `voyage-context-4` by default. When the
configured model supports contextual chunk embeddings, Kindex stores stable
overlapping chunk vectors and aggregates chunk hits back to the parent node. Use
`kin embed plan --stale --kin ./path/.kin` to estimate a targeted update,
`kin embed enqueue --stale --tags mea` to trickle selected work through cron, or
`kin embed reindex --target ./repo --limit 100` for a bounded foreground pass.
Unsupported providers/models keep the single-vector strategy unless they later
gain explicit contextual support.

Embedding drains retry transient provider failures. Deterministic input-size
rejections are instead recorded in a local quarantine (`embed.quarantine.v1`),
so `kin embed status` can distinguish a drained queue from incomplete vector
coverage without silently discarding the operator diagnostic.

Queue drains skip archived/superseded nodes and complete fresh vectors. Identity
uses redacted document content plus provider, model, dimensions and contextual
chunk settings; provenance is not required. Legacy vectors without that identity
are conservatively stale. Identical complete inputs can reuse vectors within the
same graph, including across node IDs; nothing is shared across graphs.

Completed contextual requests are checkpointed locally in SQLite before the next
request. Reuse requires the whole document generation and exact ordered group,
so changed neighboring chunks cannot reuse obsolete contextual vectors. Partial
checkpoints never appear in search. The previous complete generation stays until
its replacement is validated and atomically published. Existing indexes are never
automatically erased or rebuilt when embedding settings change, even if the new
provider is explicitly configured. Missing legacy identity also cannot authorize
replacement. Indexing and queue drains fail without provider calls or prompts,
preserving vectors, metadata and pending work. Semantic search in the selected
graph fails with an actionable fingerprint mismatch rather than silently falling
back to keyword-only recall. A mismatched read-only secondary graph is skipped
with a warning so compatible graph results remain available. Nonsemantic graph
inspection remains available.

Restore the matching provider/model/dimensions/strategy and chunk settings to
reuse the existing index. Ordinary `kin embed reindex`, `enqueue` and `drain`
never authorize erasure or migrate an incompatible index. For deliberate derived-vector
replacement, review [explicit embedding index replacement](#explicit-embedding-index-replacement)
and use `kin embed rebuild` with its backup and confirmation safeguards.

`kin embed drain --time-budget 120` checks the budget between groups as well as
nodes. One in-flight request can overrun by its existing HTTP timeout; hashing,
chunking and local publication also consume time. `--time-budget 0` explicitly
removes this bound. Authentication failures (HTTP 401/403) stop the pass after the
first rejection; queued work remains for a later run after credentials/access
are fixed. Failure results contain safe error kinds, HTTP statuses and counts;
CLI failures exit nonzero, and cron records the failed drain. `deferred` means a
budget or competing writer stopped progress, not completed coverage.

Rollout: stop older embedding workers before starting the new version. Paid
writers use a per-graph OS file lock (POSIX `flock`, failing closed if unavailable)
without holding a database write transaction over HTTP. Older workers do not
honor this lock or checkpoints. The checkpoint table is additive and stores only
input/config hashes and vectors, not document bodies or credentials. It is local
state, not an export or backup; retain it with its database. Finish or roll back
caller transactions before draining. Legacy direct `upsert_embedding` still
honors its caller's transaction; its checkpoints are durable only after commit.

Inspect `kin embed plan --stale` before a broad rollout, then start with a bounded
`kin embed drain --max-jobs 1 --time-budget 30 --json`. No automatic global
fingerprint bump is introduced. Changed model/chunk settings or unknown legacy
identity are refused until compatibility is restored or an explicit, backed-up
`kin embed rebuild` is approved. Exactly-once charging is not guaranteed:
a provider may charge before a timeout, or a process/storage failure can occur
after the response but before its checkpoint commits. Durable successful groups
and complete generations prevent replay outside those windows. These defects
and mitigations do not establish the cause of any particular provider bill.

`kin doctor` and `kin embed status --json` report eligible, fresh, missing and
stale/incomplete embedding coverage independently of queue length. Freshness
requires current redacted text, matching configuration, complete contiguous
chunks and retained vector rows. Metadata-only edits and an old timestamp alone
do not make embeddings stale. The latest retained embedding update describes
current vector rows, not provider attempt history or a guarantee of progress;
missing, invalid or unreadable metadata is reported as unknown or unavailable.
Doctor reports incomplete coverage, fingerprint mismatches and quarantine as
issues. Its embedding diagnostics never reindex, including with `--fix`.

### Explicit embedding index replacement

Ordinary indexing refuses a different provider/model/dimensions/strategy and
preserves the existing index. To deliberately replace derived vectors, first set
the desired embedding identity in your own Kindex configuration, then run:

```bash
kin embed rebuild --data-dir /path/to/selected/graph
# Automation must approve the same destructive operation explicitly:
kin embed rebuild --data-dir /path/to/selected/graph --yes --json
```

The command shows the selected database, stored and configured target identities,
eligible node count, and estimated tokens/cost (including a small readiness probe;
cost is unknown for unpriced models). Confirmation defaults to **no**; unattended
runs require `--yes`. Credentials and the vector backend must be available. Only
after confirmation does a provider probe validate the target response, before any
vectors are removed. No provider defaults or user configuration are changed.
Every client of a shared graph must resolve the same embedding identity after a rebuild.

Pause other Kindex clients/daemons that write to the selected graph while
confirming and preflighting the rebuild. Reads that record access metadata also
count as writes. Any concurrent write in this window refuses the rebuild and
asks for a fresh preview; no vectors are replaced. Pure read-only clients may
remain open. The embedding-writer lock separately excludes competing indexers.

A SQLite-consistent, integrity-checked backup is required before reset. The printed
backup path lives in the per-database `embedding-rebuilds` snapshot pool under
`$XDG_STATE_HOME/kindex/snapshots` (default `~/.local/state/kindex/snapshots`) and is
not rotated by ordinary dream snapshots. Each rebuild retains a full-database copy
until the operator deletes it manually; there is no automatic pruning of these backups.
Only derived vectors, their identity, chunk/checkpoint metadata, and the embedding
queue are replaced. Quarantine records matching the target identity and current
text are preserved; obsolete records cannot block a changed identity or input.
The target model's active grounding calibration is invalidated; calibration history,
other models' calibrations, nodes, edges, FTS and graph history are preserved.
Same-identity rebuilds also recompute fresh vectors. Run `kin embed calibrate`
after rebuilding to measure a new floor. Semantic search is interrupted during
rebuilding; this is **not** an atomic index switchover.

A completed rebuild with only quarantined inputs left has status
`completed_with_quarantine` and exits **0**: the index was replaced, the queue is
empty, and those rejected inputs were not embedded. This applies to both existing
quarantine and terminal input rejections discovered during this pass. Inspect
`kin embed status`; **do not re-run rebuild** for quarantined inputs. Correct the
input or deliberately choose a compatible embedding identity before retrying.

The rebuild JSON contract retains `quarantined`, `coverage_complete`, `queue_pending`,
and attempt counts. For example, `{"status":"completed_with_quarantine",
"quarantined":1,"coverage_complete":false,"queue_pending":0}` describes completed
replacement with incomplete coverage. `failed` counts failed provider attempts,
so it can be nonzero even for this completed-with-quarantine result.

| Rebuild status | Exit | Meaning |
|---|---|---|
| `ok` | 0 | Selected rebuild work completed |
| `completed_with_quarantine` | 0 | Replacement completed; only quarantined inputs remain unembedded |
| `failed`, `persistence_error`, `unavailable`, `refused`, `cancelled` | 1 | Work failed, was deferred, remains pending, is unknown, or was not authorized |

A later transient/provider/storage failure returns nonzero and reports the backup
path. Successful vectors/checkpoints remain; retryable work stays queued. The
result covers the selected set: nodes added by another client during the pass can
remain queued with a resume hint without failing an otherwise completed pass.

Resume with the same graph/configuration and the printed command, which sets
`--max-jobs` to the pending queue count and `--time-budget inf` so one invocation
can visit the whole recorded backlog rather than stopping at the default
200 jobs / 120 seconds. For a queue of 12 (including already-fresh entries):

```bash
kin embed drain --max-jobs 12 --time-budget inf --data-dir /path/to/selected/graph
```

When the count is unknown, inspect `kin embed status` first; the recovery command
uses a deliberately large job bound (`sys.maxsize`, normally 9223372036854775807)
instead of the bounded default. New arrivals after a drain's queue snapshot may
still require another pass. Do not repeat rebuild unless you intend another reset.

An interrupt after reset committed prints the backup, pending count when readable,
and full-backlog resume command to stderr, then re-raises the interrupt. No resume
advice is printed if reset did not commit. `--verbose` reports visited-entry and
embedded counts on stderr during rebuilding; `--json` stdout remains one document
when the command returns normally.

`kin embed reindex --stale` does not honor quarantine and cannot finish inputs the
provider continues to reject. To restore the original backup, stop every
Kindex daemon/MCP/CLI writer, move the live database's `-wal` and `-shm` sidecars
aside, copy the backup over the selected database, and restore the original
embedding configuration before reopening. Restoring the full database also
reverts graph edits made after that backup. There is no automatic rollback or
restore command.

### Operational
| Command | Description |
|---------|-------------|
| `kin status` | Graph health + operational summary (--trigger, --owner, --mine) |
| `kin set-audience <id> <scope>` | Set privacy scope (private/team/org/public) |
| `kin set-state <id> <key> <value>` | Set mutable state on directives/watches |
| `kin export` | Audience-aware graph export with PII stripping |
| `kin mask scan` | Count stored known-secret values per key name (`--apply` masks them) |
| `kin export code-map` | Repo-relative code map for dashboards, code navigation, and agent tooling |
| `kin import <file>` | Import nodes/edges from JSON/JSONL (--mode merge/replace) |
| `kin sync-links` | Update node content with connection references |

### Collab & Multi-Agent
| Command | Description |
|---------|-------------|
| `kin coord [action]` | Agent coordination: start, post, read, list, end, join, attach, inject |
| `kin lock <id>` | Acquire an advisory lock on a node (--ttl, --note, --force) |
| `kin unlock <id>` | Release an advisory lock (--force for foreign locks) |
| `kin profile [action]` | Named graph profiles: list, which, create |

### Ingestion & External Sources
| Command | Description |
|---------|-------------|
| `kin ingest <source>` | Ingest from: projects, sessions, codex-sessions, files, commits, github, linear, code, all |
| `kin cron` | One-shot maintenance cycle (for crontab/launchd) |
| `kin dream` | Knowledge consolidation: dedup and reviewable link proposals (--deep, --detach) |
| `kin watch` | Watch for new sessions and ingest them (--interval) |
| `kin analytics` | Archive session analytics and activity heatmap |
| `kin index` | Write .kin/index.json for git tracking |
| `kin merge-kin` | Git merge driver: structured union merge of `.kin` artifacts (invoked by git) |

### Infrastructure
| Command | Description |
|---------|-------------|
| `kin init` | Initialize data directory |
| `kin config [show\|get\|set]` | View or edit configuration |
| `kin agent-config [show\|set]` | View or tune per-client/per-instance agent behavior overrides |
| `kin policy [show\|check]` | Show or enforce project work policy from `.kin/config` |
| `kin setup-merge` | Register the `.kin` structured merge driver in the current git repo |
| `kin setup-hooks` | Install lifecycle hooks into Claude Code |
| `kin setup-codex-hooks` | Install prompt-time attention hook into Codex |
| `kin setup-codex-mcp` | Install kindex MCP server into Codex |
| `kin setup-gemini-mcp` | Install kindex MCP server into Gemini CLI |
| `kin setup-antigravity-mcp` | Install kindex MCP server into Google Antigravity |
| `kin setup-antigravity-hooks` | Install lifecycle hooks into Google Antigravity |
| `kin setup-opencode-mcp` | Install kindex MCP server into OpenCode |
| `kin setup-cursor-mcp` | Install kindex MCP server into Cursor |
| `kin setup-muse-mcp` | Install kindex MCP server into Muse |
| `kin setup-grok-mcp` | Install kindex MCP server into Grok Build |
| `kin setup-grok-hooks` | Install context, supervisor and session hooks into Grok Build |
| `kin setup-cron` | Install periodic maintenance + dedicated reminder-check job (launchd/crontab) |
| `kin setup-claude-md` | Output/install recommended CLAUDE.md kindex directives |
| `kin setup-agents-md` | Output/install recommended AGENTS.md kindex directives (Codex, OpenCode) |
| `kin setup-gemini-md` | Output/install recommended GEMINI.md kindex directives |
| `kin setup-antigravity-md` | Output/install Antigravity/GEMINI.md kindex directives |
| `kin setup-cursor-rules` | Output/install recommended Cursor rule (.mdc) for kindex |
| `kin setup-grok-rules` | Output/install recommended Grok Build rule for kindex |
| `kin stop-guard` | Stop hook guard for actionable reminders |
| `kin doctor` | Health check with graph enforcement (`--fix`; `--fix-task-owners` audits and repairs eligible stale Claude task owners in the current project store) |
| `kin migrate` | Import markdown topics into SQLite |
| `kin budget` | LLM spend tracking |
| `kin attention` | Toggle/check/estimate conversation-attention reminder injection |
| `kin attention-hook` | Advisory attention hook for prompt/tool events |
| `kin whoami` | Show current user identity |
| `kin changelog` | What changed (--since, --days, --actor) |
| `kin log` | Recent activity log |
| `kin git-hook [install\|uninstall]` | Manage git hooks in a repository |
| `kin prime` | Generate context for SessionStart hook (--codebook) |
| `kin compact-hook` | Pre-compact knowledge capture |

## Configuration

Config is layered like git — global defaults, then global config, then local config. Each layer deep-merges over the previous, so you only set what you want to override.

| Layer | Path | Purpose |
|-------|------|---------|
| Global | `~/.config/kindex/kin.yaml` | User-wide defaults |
| Local | `.kin/config` or `kin.yaml` at project root | Project-specific overrides shipped with code |

Use `kin config --global set llm.enabled true` for global settings, or `kin config set llm.model claude-sonnet-4-6` for project-local. Use `--project-path /path/to/repo`, `KIN_PROJECT_PATH=/path/to/repo`, or `KIN_PROJECT=/path/to/repo` when running from outside the repo.

Agent-facing behavior can be tuned at three levels:

```bash
# Global/project default for every client
kin config set attention.tick_interval 3

# Client default, e.g. every Claude session
kin agent-config set attention.tick_interval 2 --client claude

# One instance/conversation
kin agent-config set hooks.prime_tokens 1200 --client claude --scope instance --instance session-a
```

`agent-config` writes only approved behavior keys such as `attention.*`,
`sim.*`, `collab.prompt_cooldown_minutes`, and `hooks.prime_tokens`; it cannot
change storage paths or arbitrary config. Agents should propose these changes
through their normal tool/command permission flow. Antigravity hooks force a user
permission prompt before `kin config set` or `kin agent-config set` runs.

```yaml
agents:
  clients:
    claude:
      attention:
        tick_interval: 2
        display: quiet
  instances:
    claude:session-a:
      client: claude
      attention:
        tick_interval: 1
      hooks:
        prime_tokens: 1200
```

```yaml
data_dir: ~/.kindex

llm:
  enabled: false
  provider: anthropic             # anthropic or openai
  model: claude-haiku-4-5-20251001
  api_key_env: ANTHROPIC_API_KEY   # comma-separated fallback allowed
  cache_control: true              # Prompt caching (90% savings on repeated prefixes)
  codebook_min_weight: 0.5         # Min node weight for codebook inclusion
  tier2_max_tokens: 4000           # Token budget for query-relevant context
  timeout: 6.0                     # Compact-hook extraction timeout in seconds (kindex installs its hook at llm.timeout + 4s)

embedding:
  provider: voyage                 # voyage, openai, gemini, or local
  # model: ""                      # empty = provider default (voyage-context-4 for Voyage)
  # api_key_env: ""                # empty = provider default (VOYAGE_API_KEY / OPENAI_API_KEY / GEMINI_API_KEY)
  # dimensions: 0                  # 0 = provider default (1024 / 1536 / 3072 / 384)
  # strategy: ""                   # empty/auto; contextual only when the model supports it
  # chunk_chars: 6000              # stable local chunks for contextual embedding models
  # chunk_overlap_chars: 600
  # max_group_chunks: 20
  # reindex_max_jobs: 200          # cron drain cap for queued embedding work
  # reindex_max_queue: 100000

budget:
  daily: 0.50
  weekly: 2.00
  monthly: 5.00

capture:
  candidate_ttl_days: 7          # positive TTL for quarantined automatic captures

attention:
  enabled: false                  # default; runtime override with `kin attention on/off`
  tick_interval: 3                # run every N prompt-check ticks
  max_candidates: 6               # deterministic prefilter size before LLM judge
  max_check_cost: 0.01            # estimated per-check cap
  max_conversation_cost: 0.25     # best-effort cap when the client provides a stable session id
  cooldown_seconds: 1800          # suppress repeat injections

project_dirs:
  - ~/src
  - ~/notes

defaults:
  hops: 2
  min_weight: 0.1
  mode: bfs

reminders:
  enabled: true
  check_interval: 300            # 5 min base interval
  adaptive_scheduling: true      # adjust interval based on nearest reminder
  min_interval: 300              # floor for adaptive scheduling
  default_channels: [output]     # explicit legacy channels remain supported
  output_destination: /dev/null # absolute path, fd:N, or HTTP(S) POST URL
  output_timeout: 10            # HTTP timeout in seconds
  snooze_duration: 900           # 15 min default snooze
  auto_snooze_timeout: 300       # auto-snooze after 5 min inaction
  auto_snooze_max: 86400         # repeated auto-snoozes double up to this cap
  max_action_overdue: 86400      # stale actions notify only; 0 disables guard
  idle_suppress_after: 600       # suppress if idle > 10 min
  stop_guard_enabled: false      # opt-in; blocking Stop hooks are noisy in Claude
  dream_on_stop_enabled: true    # launch throttled detached dream from Claude Stop hook
  dream_min_interval: 3600       # seconds between scheduled/hook dream starts
  dream_max_domain_link_suggestions: 50 # pending domain-review cap per graph
  channels:
    slack:
      enabled: false
      webhook_url: ""
    email:
      enabled: false
      smtp_host: ""
      to_addr: ""
```

Automatic snoozes retry notifications without extending an action's freshness
window. A deliberate `kin remind snooze` defers that window to the snooze expiry;
`kin remind exec` runs an action deliberately. Older snoozes without provenance
retain their previous deferral semantics, since automatic and manual snoozes
were historically stored identically. This change does not classify or repair
an existing reminder backlog.

Use `kin attention estimate --messages 1000` to estimate cost over a fixed prompt window. Conversation accounting is retained when a client provides a stable session id. Hook-driven attention does not fall back to cwd as a fake conversation id, because that would cross-pollute two chats open in the same repo.

### Masking Known Secrets

Point Kindex at the env files that hold your secrets, such as `~/.profile`, and
it replaces any of their values with the key name before it stores or shows
text: `sk-...` becomes `$OPENAI_API_KEY`. This covers every write (add, learn,
edit, supersede, ingestion, MCP tools, hooks, so FTS and embeddings never see
the value) and every output (prime, context, search, show, MCP responses), so
rows written before you turned it on also come out masked.

```yaml
# ~/.config/kindex/kin.yaml only; a project's .kin/config cannot set or weaken it
secret_mask:
  files: [~/.profile]
  # keys: [OPENAI_API_KEY, github, "AWS_*_KEY"]  # optional, see below
  # min_length: 8
```

Kindex reads `[export ]NAME=VALUE` lines, strips matching quotes and an
unquoted value's trailing ` #comment`, and skips values containing `$` or a
backtick and values shorter than `min_length`. A `keys` entry matches any name
containing it, ignoring case, and `*` matches any run of characters, so a full
name selects itself. Without `keys`, names containing any of `KEY`, `TOKEN`,
`SECRET`, `PASSWORD`, `PASSWD`, `PASS`, `PW`, `CREDENTIAL`, `AUTH`, `PRIVATE`,
`SID`, `DSN`, `WEBHOOK`, `COOKIE`, `CLIENT_ID`, `ACCOUNT_ID` or `API` are
selected. Longer values are replaced first; when several names share a value,
the first in file order wins. Files are re-read when they change; a missing or
unreadable file masks nothing and logs one warning.

Stored rows keep their bytes until you clean them:

```bash
kin mask scan          # occurrences per key name and table.column, never values
kin mask scan --apply  # snapshot, rewrite as $NAME, rebuild FTS, requeue embeddings
```

`--apply` also cleans node archives. It snapshots each database first, like
automated merges; the snapshot still holds the old values, so delete it once
you have checked the result. Identifiers (primary and foreign keys) are
reported, not rewritten.

## Development

```bash
make dev          # install with dev + LLM dependencies
make test         # run the full test suite
make check        # lint + test combined
make clean        # remove build artifacts
```

## License

[Business Source License 1.1](LICENSE). Copyright (c) 2026 Wander. Kindex is a Wander project.

You may use Kindex in production, including at work, but not offer it to others as a hosted or managed service. Each version becomes available under the Apache License 2.0 four years after its release. Releases up to and including 0.51.0 were published under the MIT license and remain available under it; [LICENSE-MIT](LICENSE-MIT) keeps that notice for them and for code contributed under it.

<!-- mcp-name: io.github.wandercom/kindex -->

### Kinbase compatibility

Read signed Kinbase facts and unresolved questions with `kin kinbase sync --repo PATH`.
Kindex preserves provenance-clamped standing, distinguishes raw evidence from reduced
snapshots, and never writes Kinbase events. See [the reader guide](docs/kinbase.md).
